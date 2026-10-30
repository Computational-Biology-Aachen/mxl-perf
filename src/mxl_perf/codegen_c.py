"""Lowered model -> C, using the WASM ABI (`void fcn(int, double, y*, dydt*, pars*)`)."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import sympy

if TYPE_CHECKING:
    from pathlib import Path

    from mxl_perf.lower import Lowered


def to_c(low: Lowered, *, inline_pars: bool = False) -> str:
    lines = [
        "#include <math.h>",
        "void fcn(int n, double t, const double *y, double *dydt, const double *pars) {",
        "    (void)n; (void)t;",
    ]
    lines += [f"    const double y{i} = y[{i}];" for i in range(low.n)]
    for i, value in enumerate(low.pars):
        rhs = f"{float(value)!r}" if inline_pars else f"pars[{i}]"
        rhs = rhs.replace("inf", "INFINITY").replace("nan", "NAN")
        lines.append(f"    const double p{i} = {rhs};")
    lines += [f"    const double {a} = {sympy.ccode(e)};" for a, e in low.assignments]
    lines += [f"    dydt[{i}] = {sympy.ccode(e)};" for i, e in enumerate(low.dydt)]
    lines.append("}")
    return "\n".join(lines) + "\n"


def to_julia(low: Lowered) -> str:
    """The C expressions, which are valid Julia, so both languages run the same maths.

    `julia/prelude.jl` gives `log`, `sqrt` and `pow` C semantics (NaN instead of throwing).
    """
    lines = ["function rhs!(dydt, y, pars, t)", "    @inbounds begin"]
    lines += [f"    y{i} = y[{i + 1}]" for i in range(low.n)]
    lines += [f"    p{i} = pars[{i + 1}]" for i in range(len(low.pars))]
    lines += [f"    {a} = {sympy.ccode(e)}" for a, e in low.assignments]
    lines += [f"    dydt[{i + 1}] = {sympy.ccode(e)}" for i, e in enumerate(low.dydt)]
    lines += ["    end", "    return nothing", "end"]
    return "\n".join(lines) + "\n"


def jacobian_terms(
    low: Lowered,
) -> tuple[list[tuple[str, sympy.Expr]], dict[tuple[int, int], sympy.Expr]]:
    """Forward-mode chain rule through the assignments, keeping them shared.

    Returns temporaries in evaluation order, and (row, column) -> expression.
    """
    ys = {sympy.Symbol(f"y{i}"): i for i in range(low.n)}
    temps: list[tuple[str, sympy.Expr]] = []
    grads: dict[sympy.Symbol, dict[int, sympy.Expr]] = {
        y: {i: sympy.Integer(1)} for y, i in ys.items()
    }

    def grad_of(expr: sympy.Expr) -> dict[int, sympy.Expr]:
        out: dict[int, sympy.Expr] = {}
        for sym in sorted(expr.free_symbols, key=str):
            inner = grads.get(sym)
            if not inner:
                continue
            outer = sympy.diff(expr, sym)
            if outer == 0:
                continue
            for j, g in inner.items():
                term = outer if g == 1 else outer * g
                out[j] = out[j] + term if j in out else term
        return out

    for name, expr in low.assignments:
        grad = {}
        for j, e in grad_of(expr).items():
            temp = f"d{name}_{j}"
            temps.append((temp, e))
            grad[j] = sympy.Symbol(temp)
        if grad:
            grads[sympy.Symbol(name)] = grad
    entries = {(i, j): e for i, f in enumerate(low.dydt) for j, e in grad_of(f).items()}
    return temps, entries


def jac_c(low: Lowered) -> str:
    """`void jac(n, t, y, dfy, ld, pars)` filling a column-major matrix, Fortran style."""
    temps, entries = jacobian_terms(low)
    lines = [
        "void jac(int n, double t, const double *y, double *dfy, int ld, const double *pars) {",
        "    (void)t;",
    ]
    lines += [f"    const double y{i} = y[{i}];" for i in range(low.n)]
    lines += [f"    const double p{i} = pars[{i}];" for i in range(len(low.pars))]
    lines += ["    for (int k = 0; k < ld * n; k++) dfy[k] = 0.0;"]
    lines += [f"    const double {a} = {sympy.ccode(e)};" for a, e in low.assignments]
    lines += [f"    const double {a} = {sympy.ccode(e)};" for a, e in temps]
    # Temporaries and assignments interleave only by dependency, so order them together.
    lines = _ordered(lines, low, temps)
    lines += [
        f"    dfy[{j} * ld + {i}] = {sympy.ccode(e)};" for (i, j), e in entries.items()
    ]
    lines.append("}")
    return "\n".join(lines) + "\n"


def _ordered(
    lines: list[str], low: Lowered, temps: list[tuple[str, sympy.Expr]]
) -> list[str]:
    head = [
        ln
        for ln in lines
        if not any(
            ln.startswith(f"    const double {a} =")
            for a, _ in (*low.assignments, *temps)
        )
    ]
    by_owner: dict[str, list[tuple[str, sympy.Expr]]] = {}
    for t, e in temps:
        by_owner.setdefault(t.rsplit("_", 1)[0][1:], []).append((t, e))
    body = []
    for a, e in low.assignments:
        body.append(f"    const double {a} = {sympy.ccode(e)};")
        body += [
            f"    const double {t} = {sympy.ccode(te)};"
            for t, te in by_owner.get(a, [])
        ]
    return head + body


def jac_julia(low: Lowered) -> str:
    """The same Jacobian for Julia's `ODEFunction(jac = ...)`."""
    temps, entries = jacobian_terms(low)
    by_owner: dict[str, list[tuple[str, sympy.Expr]]] = {}
    for t, e in temps:
        by_owner.setdefault(t.rsplit("_", 1)[0][1:], []).append((t, e))
    lines = ["function jac!(J, y, pars, t)", "    @inbounds begin"]
    lines += [f"    y{i} = y[{i + 1}]" for i in range(low.n)]
    lines += [f"    p{i} = pars[{i + 1}]" for i in range(len(low.pars))]
    lines += ["    fill!(J, 0.0)"]
    for a, e in low.assignments:
        lines.append(f"    {a} = {sympy.ccode(e)}")
        lines += [f"    {t} = {sympy.ccode(te)}" for t, te in by_owner.get(a, [])]
    lines += [
        f"    J[{i + 1}, {j + 1}] = {sympy.ccode(e)}" for (i, j), e in entries.items()
    ]
    lines += ["    end", "    return nothing", "end"]
    return "\n".join(lines) + "\n"


def compile_shared(src: Path, out: Path, opt: tuple[str, ...] = ("-O2",)) -> None:
    subprocess.run(
        [
            "gcc",
            "-std=gnu17",
            "-fPIC",
            "-shared",
            "-w",
            *opt,
            str(src),
            "-o",
            str(out),
            "-lm",
        ],
        check=True,
    )
