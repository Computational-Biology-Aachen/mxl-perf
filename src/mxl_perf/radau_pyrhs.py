"""Hairer's RADAU5 against scipy's Radau, both calling the same Python RHS, on classic stiff problems.

`python -m mxl_perf.radau_pyrhs OUT.json`. RADAU5 runs with Hairer's default settings, not the
tuned `run_radau5`. Sweeps rtol and records time, final-state error and solver counters, with a
finite-difference and an analytic Jacobian. Run with single-threaded BLAS on one pinned core.
"""

from __future__ import annotations

import ctypes as ct
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.integrate import solve_ivp

from mxl_perf import hairer

if TYPE_CHECKING:
    from collections.abc import Callable

    Rhs = Callable[[float, np.ndarray], np.ndarray]

LIB = hairer.load()
IP = ct.POINTER(ct.c_int)
DP = ct.POINTER(ct.c_double)
# fcn(n, x, y, f, rpar, ipar) and jac(n, x, y, dfy, ldfy, rpar, ipar), arrays as raw addresses.
FCN = ct.CFUNCTYPE(
    ct.c_int, ct.c_void_p, DP, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p
)
JAC = ct.CFUNCTYPE(
    ct.c_int, ct.c_void_p, DP, ct.c_void_p, ct.c_void_p, IP, ct.c_void_p, ct.c_void_p
)
DUMMY = ct.CFUNCTYPE(ct.c_int)(lambda: 0)
NO_JAC = JAC(lambda *_: 0)
LIB.radau5_.restype = ct.c_int
ct.c_double.in_dll(LIB, "radau5_jac_growth").value = 0.0  # Hairer's default: no limit
TOLS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)

Stats = dict[str, int]


def radau5(
    fun: Rhs, t: tuple[float, float], y0: np.ndarray, rtol: float, atol: float,
    jac: Rhs | None = None,
) -> tuple[np.ndarray, Stats]:  # fmt: skip
    """RADAU5 with a Python RHS. Caching a numpy view per pointer keeps each call cheap."""
    n = len(y0)
    views: dict[int, np.ndarray] = {}

    def view(addr: int, size: int) -> np.ndarray:
        v = views.get(addr)
        if v is None:
            v = views[addr] = np.ctypeslib.as_array(
                (ct.c_double * size).from_address(addr)
            )
        return v

    def fcn(_n: int, x: Any, y: int, f: int, _rp: int, _ip: int) -> int:
        view(f, n)[:] = fun(x[0], view(y, n))
        return 0

    def jacf(_n: int, x: Any, y: int, dfy: int, ldfy: Any, _rp: int, _ip: int) -> int:
        # Fortran order: column j of the n x n Jacobian starts at dfy + j * ldfy.
        view(dfy, n * ldfy[0]).reshape(n, ldfy[0])[:, :n] = jac(x[0], view(y, n)).T  # type: ignore[misc]
        return 0

    c_fcn, c_jac = FCN(fcn), JAC(jacf) if jac is not None else NO_JAC
    y = np.array(y0, dtype=float)
    x, xend, h = ct.c_double(t[0]), ct.c_double(t[1]), ct.c_double(0.0)
    rt, at, rpar = ct.c_double(rtol), ct.c_double(atol), ct.c_double(0)
    ints = (n, 0, int(jac is not None), n, n, 0, 0, 0, 0)
    nn, itol, ijac, ml, mu, imas, iout, idid, ipar = (ct.c_int(v) for v in ints)
    lwork, liwork = ct.c_int(4 * n * n + 12 * n + 20), ct.c_int(3 * n + 20)
    work = np.zeros(lwork.value)
    iwork = np.zeros(liwork.value, dtype=np.int32)
    iwork[1] = 10_000_000  # NMAX
    r = ct.byref
    LIB.radau5_(
        r(nn), c_fcn, r(x), y.ctypes.data_as(DP), r(xend), r(h), r(rt), r(at), r(itol),
        c_jac, r(ijac), r(ml), r(mu), DUMMY, r(imas), r(ml), r(mu), DUMMY, r(iout),
        work.ctypes.data_as(DP), r(lwork), iwork.ctypes.data_as(IP), r(liwork),
        r(rpar), r(ipar), r(idid),
    )  # fmt: skip
    if idid.value < 0:
        msg = f"RADAU5 idid={idid.value}"
        raise RuntimeError(msg)
    # IWORK(14..17, 19): NFCN (without Jacobian columns), NJAC, NSTEP, NACCPT, NDEC.
    return y, {
        "nfev": int(iwork[13]),
        "njev": int(iwork[14]),
        "nstep": int(iwork[15]),
        "nlu": int(iwork[18]),
    }


def scipy_radau(
    fun: Rhs, t: tuple[float, float], y0: np.ndarray, rtol: float, atol: float,
    jac: Rhs | None = None,
) -> tuple[np.ndarray, Stats]:  # fmt: skip
    r = solve_ivp(fun, t, y0, method="Radau", rtol=rtol, atol=atol, jac=jac)
    if not r.success:
        raise RuntimeError(r.message)
    # nfev, like RADAU5's, leaves out finite-difference Jacobian columns.
    return r.y[:, -1], {
        "nfev": r.nfev,
        "njev": r.njev,
        "nstep": len(r.t) - 1,
        "nlu": r.nlu,
    }


@dataclass
class Problem:
    name: str
    f: Rhs
    jac: Rhs
    y0: np.ndarray
    t: tuple[float, float]
    atol_scale: float


def robertson() -> Problem:
    def f(_t: float, y: np.ndarray) -> np.ndarray:
        a, b, c = y
        return np.array(
            [-0.04 * a + 1e4 * b * c, 0.04 * a - 1e4 * b * c - 3e7 * b * b, 3e7 * b * b]
        )

    def jac(_t: float, y: np.ndarray) -> np.ndarray:
        _, b, c = y
        return np.array(
            [
                [-0.04, 1e4 * c, 1e4 * b],
                [0.04, -1e4 * c - 6e7 * b, -1e4 * b],
                [0, 6e7 * b, 0],
            ]
        )

    return Problem(
        "Robertson (n=3)", f, jac, np.array([1.0, 0.0, 0.0]), (0.0, 1e5), 1e-6
    )


def van_der_pol(mu: float = 1e3) -> Problem:
    def f(_t: float, y: np.ndarray) -> np.ndarray:
        return np.array([y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]])

    def jac(_t: float, y: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-2 * mu * y[0] * y[1] - 1, mu * (1 - y[0] ** 2)]])

    return Problem(
        "Van der Pol mu=1e3 (n=2)", f, jac, np.array([2.0, 0.0]), (0.0, 3000.0), 1.0
    )


def hires() -> Problem:
    def f(_t: float, y: np.ndarray) -> np.ndarray:
        y1, y2, y3, y4, y5, y6, y7, y8 = y
        r = 280 * y6 * y8
        return np.array(
            [
                -1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
                1.71 * y1 - 8.75 * y2,
                -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
                8.32 * y2 + 1.71 * y3 - 1.12 * y4,
                -1.745 * y5 + 0.43 * y6 + 0.43 * y7,
                -r + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
                r - 1.81 * y7,
                -r,
            ]
        )

    def jac(_t: float, y: np.ndarray) -> np.ndarray:
        m = np.zeros((8, 8))
        m[0, :3] = [-1.71, 0.43, 8.32]
        m[1, :2] = [1.71, -8.75]
        m[2, 2:5] = [-10.03, 0.43, 0.035]
        m[3, 1:4] = [8.32, 1.71, -1.12]
        m[4, 4:7] = [-1.745, 0.43, 0.43]
        m[5, 3:8] = [0.69, 1.71, -0.43 - 280 * y[7], 0.69, -280 * y[5]]
        m[6, 5:8] = [280 * y[7], -1.81, 280 * y[5]]
        m[7, 5:8] = [-280 * y[7], 0, -280 * y[5]]
        return m

    y0 = np.array([1.0, 0, 0, 0, 0, 0, 0, 0.0057])
    return Problem("HIRES (n=8)", f, jac, y0, (0.0, 321.8122), 1e-4)


def brusselator(cells: int = 50) -> Problem:
    """1D Brusselator (Hairer & Wanner II, IV.1), states ordered u then v."""
    k = cells
    c = (k + 1) ** 2 / 50
    x = np.arange(1, k + 1) / (k + 1)

    def f(_t: float, y: np.ndarray) -> np.ndarray:
        u, v = y[:k], y[k:]
        up = np.concatenate(([1.0], u, [1.0]))
        vp = np.concatenate(([3.0], v, [3.0]))
        u2v = u * u * v
        du = 1 + u2v - 4 * u + c * (up[:-2] - 2 * u + up[2:])
        dv = 3 * u - u2v + c * (vp[:-2] - 2 * v + vp[2:])
        return np.concatenate((du, dv))

    lap = c * (
        np.diag(-2 * np.ones(k))
        + np.diag(np.ones(k - 1), 1)
        + np.diag(np.ones(k - 1), -1)
    )

    def jac(_t: float, y: np.ndarray) -> np.ndarray:
        u, v = y[:k], y[k:]
        m = np.zeros((2 * k, 2 * k))
        m[:k, :k] = lap + np.diag(2 * u * v - 4)
        m[:k, k:] = np.diag(u * u)
        m[k:, :k] = np.diag(3 - 2 * u * v)
        m[k:, k:] = lap - np.diag(u * u)
        return m

    y0 = np.concatenate((1 + np.sin(2 * np.pi * x), 3 * np.ones(k)))
    return Problem(f"Brusselator 1D (n={2 * k})", f, jac, y0, (0.0, 10.0), 1.0)


def best_time(
    fn: Callable[[], tuple[np.ndarray, Stats]], budget: float = 1.0, max_reps: int = 5
) -> tuple[float, tuple[np.ndarray, Stats]]:
    """Fastest of up to `max_reps` runs, stopping early once `budget` seconds are spent."""
    best, total, reps = np.inf, 0.0, 0
    while reps < max_reps and (reps == 0 or total < budget):
        start = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - start
        best, total, reps = min(best, dt), total + dt, reps + 1
    return best, out


def main() -> None:
    probs = [robertson(), van_der_pol(), hires(), brusselator()]
    rows: list[dict[str, Any]] = []
    for p in probs:
        ref, _ = radau5(p.f, p.t, p.y0, 1e-13, 1e-13 * p.atol_scale, jac=p.jac)
        ref2, _ = scipy_radau(p.f, p.t, p.y0, 1e-12, 1e-12 * p.atol_scale, jac=p.jac)
        mask = np.abs(ref) > 1e-14

        def relerr(
            y: np.ndarray, ref: np.ndarray = ref, mask: np.ndarray = mask
        ) -> float:
            return float(np.max(np.abs(y[mask] - ref[mask]) / np.abs(ref[mask])))

        cross = relerr(ref2)
        print(
            f"\n== {p.name}: reference RADAU5 1e-13 vs scipy 1e-12 {cross:.1e}",
            flush=True,
        )
        for mode in ("fd", "analytic"):
            jac = p.jac if mode == "analytic" else None
            for rtol in TOLS:
                atol = rtol * p.atol_scale
                rec: dict[str, Any] = {
                    "problem": p.name, "jac": mode, "rtol": rtol, "ref_check": cross,
                }  # fmt: skip
                for solver, run in (("hairer", radau5), ("scipy", scipy_radau)):
                    try:
                        dt, (y, st) = best_time(
                            lambda run=run: run(p.f, p.t, p.y0, rtol, atol, jac=jac)
                        )
                        rec[solver] = {"time": dt, "err": relerr(y), **st}
                    except RuntimeError as e:
                        rec[solver] = {"error": str(e)}
                rows.append(rec)
                print(mode, f"{rtol:.0e}", rec["hairer"], rec["scipy"], flush=True)
    rhs_us = {}
    for p in probs:
        start = time.perf_counter()
        for _ in range(20000):
            p.f(0.0, p.y0)
        rhs_us[p.name] = (time.perf_counter() - start) / 20000 * 1e6
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "radau_pyrhs.json")
    out.write_text(json.dumps({"rows": rows, "rhs_us": rhs_us}, indent=1))


if __name__ == "__main__":
    main()
