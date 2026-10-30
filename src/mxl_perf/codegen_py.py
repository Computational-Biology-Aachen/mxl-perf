"""Lowered model -> Python source using plain `math`, for Numba."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sympy.printing.pycode import pycode

if TYPE_CHECKING:
    from mxl_perf.lower import Lowered


def _body(low: Lowered) -> list[str]:
    lines = [f"    y{i} = y[{i}]" for i in range(low.n)]
    lines += [f"    p{i} = pars[{i}]" for i in range(len(low.pars))]
    lines += [f"    {a} = {pycode(e)}" for a, e in low.assignments]
    lines += [f"    dydt[{i}] = {pycode(e)}" for i, e in enumerate(low.dydt)]
    return lines


def to_numba_array_fn(low: Lowered) -> str:
    return "\n".join(
        [
            "def rhs(t, y, pars):",
            f"    dydt = np.empty({low.n})",
            *_body(low),
            "    return dydt",
        ]
    )


def to_numba_cfunc(low: Lowered) -> str:
    return "\n".join(["def fcn(n, t, y, dydt, pars):", *_body(low)])
