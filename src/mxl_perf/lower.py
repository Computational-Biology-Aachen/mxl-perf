"""Flatten a model into one symbolic form that every backend emits from.

All symbols are renamed to safe positional ids (`y0`, `p0`, `a0`), so no model
name can collide with a C keyword, a libm function or a backend's own argument.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import sympy
from mxlpy.meta._via_sym_repr import _normalized_symbolic_model

if TYPE_CHECKING:
    from mxlpy import Model


@dataclass(frozen=True)
class Lowered:
    n: int
    var_names: list[str]
    par_names: list[str]
    y0: np.ndarray
    pars: np.ndarray
    assignments: list[tuple[str, sympy.Expr]]
    dydt: list[sympy.Expr]


def _needed(
    assignments: list[tuple[str, sympy.Expr]],
    outputs: list[sympy.Expr],
) -> list[tuple[str, sympy.Expr]]:
    needed = {s.name for e in outputs for s in e.free_symbols}
    kept = []
    for name, expr in reversed(assignments):
        if name in needed:
            kept.append((name, expr))
            needed |= {s.name for s in expr.free_symbols}
    return kept[::-1]


def lower(model: Model) -> Lowered:
    inits = model.get_initial_conditions()
    var_names = list(inits)
    par_names = list(model.get_parameter_names())
    par_values = model.get_parameter_values()
    nsm = _normalized_symbolic_model(model, par_names, None, {})

    body = _needed(nsm.body, [nsm.diff_eqs[v] for v in var_names])
    rename: dict[sympy.Symbol, sympy.Symbol] = {sympy.Symbol("time"): sympy.Symbol("t")}
    rename |= {sympy.Symbol(v): sympy.Symbol(f"y{i}") for i, v in enumerate(var_names)}
    rename |= {sympy.Symbol(p): sympy.Symbol(f"p{i}") for i, p in enumerate(par_names)}
    rename |= {sympy.Symbol(a): sympy.Symbol(f"a{i}") for i, (a, _) in enumerate(body)}

    assignments = [(rename[sympy.Symbol(a)].name, e.xreplace(rename)) for a, e in body]
    dydt = [sympy.sympify(nsm.diff_eqs[v]).xreplace(rename) for v in var_names]
    return Lowered(
        n=len(var_names),
        var_names=var_names,
        par_names=par_names,
        y0=np.array([float(inits[v]) for v in var_names]),
        pars=np.array([float(par_values[p]) for p in par_names]),
        assignments=assignments,
        dydt=dydt,
    )
