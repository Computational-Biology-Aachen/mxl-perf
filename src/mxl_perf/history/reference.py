"""Tight reference end states for the history chain, independent of MxlPy.

A vectorised numpy RHS of `worker.chain(n)` solved with SciPy Radau at 1e-12,
cached as `build/history-ref-<n>.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from mxl_perf.history.worker import T_END, Chain, chain, chain_parameters

BUILD = Path(__file__).resolve().parents[3] / "build"


def rhs_fn(c: Chain):  # noqa: ANN201
    pars = chain_parameters(c)
    ma = np.array([k == "ma" for k in c.kind])
    idx = np.arange(1, c.n)
    kf = np.array([pars.get(f"kf{i}", 0.0) for i in idx])
    kr = np.array([pars.get(f"kr{i}", 0.0) for i in idx])
    vmax = np.array([pars.get(f"vmax{i}", 0.0) for i in idx])
    km = np.array([pars.get(f"km{i}", 1.0) for i in idx])

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        s, p = y[:-1], y[1:]
        v = np.where(ma, kf * s - kr * p, vmax * s / (km + s))
        dy = np.zeros_like(y)
        dy[0] += c.k_in
        dy[:-1] -= v
        dy[1:] += v
        dy[-1] -= c.k_out * y[-1]
        return dy

    return rhs


def reference(n: int) -> Path:
    path = BUILD / f"history-ref-{n}.json"
    if path.exists():
        return path
    c = chain(n)
    sol = solve_ivp(
        rhs_fn(c), (0.0, T_END), c.y0, method="Radau", rtol=1e-12, atol=1e-12
    )
    if not sol.success:
        msg = f"reference failed for n={n}: {sol.message}"
        raise RuntimeError(msg)
    BUILD.mkdir(exist_ok=True)
    path.write_text(json.dumps(sol.y[:, -1].tolist()))
    return path


if __name__ == "__main__":
    for n in (10, 100, 1000):
        print(reference(n))
