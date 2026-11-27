"""Why doesn't Native's analytic Jacobian make solves faster? `python -m mxl_perf.jac_native OUT.json [--cpu N]`.

For each model, the same RADAU5 / LSODA / CVODE solves with the solver's finite-difference
Jacobian (FD) and with a compiled analytic one, in two builds:

- Native: MxlPy's lowering, Jacobian by sympy forward-mode tangents
  (`integrators/_native/differentiate.py`), compiled by LLVM
- C codegen: mxl-perf's chain-rule Jacobian (`codegen_c.jac_c`), compiled by gcc -O2, in the
  `radau_lab` harness (mxlweb-core's RADAU5 sources), which reports RADAU5's own counters

Per model it records the cost of one RHS and one Jacobian evaluation in both builds (timed in
C, see `c/fn_timer.c`), the calls each solve makes (counted by shims in front of the compiled
functions) and the solve times. Jacobian share = Jacobian evaluations x their cost / solve
time, an upper bound on what any cheaper Jacobian can save.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import statistics
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from mxl_perf import codegen_c
from mxl_perf.bench import _driver_input
from mxl_perf.hairer import BUILD, ROOT
from mxl_perf.lower import lower as perf_lower
from mxl_perf.models import BENCHES, Bench
from mxl_perf.radau_lab import SOURCES, SRC_C

DP = ct.POINTER(ct.c_double)
TOLS = (1e-6, 1e-8)
# Native's Radau settings: default (Hessenberg only) and `reuse_jacobian=True`.
RADAU_SETTINGS = {
    "default": ["hess=1"],
    "reuse": ["hess=1", "thet=0.05", "nit=10", "quot2=1.5", "growth=8"],
}


def benches() -> list[Bench]:
    import mxlmodels

    extra = [
        Bench("pfennig2024", mxlmodels.get_pfennig2024_synechocystis, 100.0, "extra", False),
        Bench("li2021", mxlmodels.get_li_2021, 100.0, "extra", False),
        Bench("nguyen2026", mxlmodels.get_nguyen2026_tomato, 100.0, "extra", False),
    ]  # fmt: skip
    return [
        BENCHES[k] for k in ("poolman2000", "matuszynska2019", "ebeling2026")
    ] + extra


def timer_lib() -> ct.CDLL:
    so = BUILD / "fn_timer.so"
    codegen_c.compile_shared(ROOT / "c/fn_timer.c", so)
    lib = ct.CDLL(str(so))
    for name in ("time_model", "time_jac_ld"):
        fn = getattr(lib, name)
        fn.restype = ct.c_double
        fn.argtypes = [ct.c_void_p, ct.c_int, DP, DP, DP, ct.c_long]
    lib.shim_set.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.shim_nf.restype = lib.shim_nj.restype = ct.c_long
    return lib


def per_call(
    timer: Any, name: str, fn: int, n: int, y: np.ndarray, pars: np.ndarray, n_out: int
) -> float:
    """Median seconds per call over 5 batches of ~20 ms."""
    out = np.zeros(max(n_out, 1))
    f = getattr(timer, name)
    args = (
        fn,
        n,
        y.ctypes.data_as(DP),
        out.ctypes.data_as(DP),
        pars.ctypes.data_as(DP),
    )
    single = f(*args, 50)
    reps = max(int(0.02 / max(single, 1e-9)), 10)
    return statistics.median(f(*args, reps) for _ in range(5))


###############################################################################
# Native
###############################################################################


def native_solve(lib: Any, model: int, jac: int, y0: np.ndarray, pars: np.ndarray, t_end: float,
                 tol: float, method: str, *, reuse: bool) -> tuple[int, np.ndarray]:  # fmt: skip
    """Native's solve (llvm_backend._Compiled.solve), with any model / Jacobian address."""
    y = np.array(y0, dtype=float)
    t_out = np.array([0.0, t_end])
    out = np.empty((2, len(y)))
    head = (
        len(y),
        y.ctypes.data_as(DP),
        pars.ctypes.data_as(DP),
        jac or None,
        tol,
        tol,
        2_000_000,
    )
    tail = (2, t_out.ctypes.data_as(DP), out.ctypes.data_as(DP))  # fmt: skip
    lib.mxn_set_model(model)
    if method == "LSODA":
        idid = lib.mxn_lsoda(*head, *tail)
    elif method == "CVODE_BDF":
        idid = lib.mxn_cvode(*head, 0, *tail)
    else:
        idid = lib.mxn_radau(*head, int(reuse), *tail)
    return int(idid), out[-1]


def timed_solve(fn: Any, budget: float = 1.5) -> float:
    fn()
    ts: list[float] = []
    start = time.perf_counter()
    while len(ts) < 5 or (len(ts) < 200 and time.perf_counter() - start < budget):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def native_case(bench: Bench, timer: Any) -> dict:
    from mxlpy.integrators._native import differentiate
    from mxlpy.integrators._native.llvm_backend import compile_model
    from mxlpy.integrators._native.lower import lower
    from mxlpy.integrators.int_native import _compile, _compile_jacobian, _parameters

    model = bench.factory()
    names = model.get_variable_names()
    ic = model.get_initial_conditions()
    y0 = np.array([ic[k] for k in names], dtype=float) * bench.y0_scale
    t0 = time.perf_counter()
    entry = _compile(model, "llvm", 0.0, y0)
    row: dict[str, Any] = {"n": len(y0), "compile_rhs": time.perf_counter() - t0}
    t0 = time.perf_counter()
    low = differentiate.jacobian(lower(model))
    row["jac_sympy"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    jac_compiled = compile_model(low)
    row["jac_llvm"] = time.perf_counter() - t0
    checked = _compile_jacobian(model, "llvm", 0.0, y0, entry)
    row["jac_checked"] = checked is not None
    pars = _parameters(model, entry.par_names)
    n = len(y0)
    row["native_f"] = per_call(
        timer, "time_model", entry.compiled.address, n, y0, pars, n
    )
    row["native_j"] = per_call(
        timer, "time_model", jac_compiled.address, n, y0, pars, n * n
    )

    lib = entry.compiled._lib
    f_addr = entry.compiled.address
    j_addr = jac_compiled.address
    shim_f = ct.cast(timer.shim_f, ct.c_void_p).value
    shim_j = ct.cast(timer.shim_j, ct.c_void_p).value
    solves = []
    for method, reuse in (("Radau", False), ("Radau", True), ("LSODA", False), ("CVODE_BDF", False)):  # fmt: skip
        for tol in TOLS:
            res: dict[str, Any] = {"method": method, "reuse": reuse, "tol": tol}
            ends = {}
            for jac_kind, jac in (("fd", 0), ("analytic", j_addr)):
                timer.shim_set(f_addr, j_addr)
                idid, y_end = native_solve(lib, shim_f, shim_j if jac else 0, y0, pars,
                                           bench.t_end, tol, method, reuse=reuse)  # fmt: skip
                res[f"{jac_kind}_idid"] = idid
                res[f"{jac_kind}_nf"] = int(timer.shim_nf())
                res[f"{jac_kind}_nj"] = int(timer.shim_nj())
                res[f"{jac_kind}_s"] = timed_solve(
                    lambda jac=jac: native_solve(
                        lib,
                        f_addr,
                        jac,
                        y0,
                        pars,
                        bench.t_end,
                        tol,
                        method,
                        reuse=reuse,
                    )
                )
                ends[jac_kind] = y_end
            res["end_diff"] = float(
                np.max(
                    np.abs(ends["fd"] - ends["analytic"]) / (np.abs(ends["fd"]) + 1e-6)
                )
            )
            solves.append(res)
    row["solves"] = solves
    return row


###############################################################################
# C codegen (radau_lab)
###############################################################################


def c_case(bench: Bench, timer: Any, cpu: int) -> dict:
    low = perf_lower(bench.factory())
    src, so = BUILD / f"jacn-{bench.name}.c", BUILD / f"jacn-{bench.name}.so"
    src.write_text(
        "#include <stdbool.h>\n" + codegen_c.to_c(low) + codegen_c.jac_c(low)
    )
    codegen_c.compile_shared(src, so)
    lib = ct.CDLL(str(so))
    y0 = np.asarray(low.y0, dtype=float) * bench.y0_scale
    pars = np.asarray(low.pars, dtype=float)
    f_addr = ct.cast(lib.fcn, ct.c_void_p).value
    j_addr = ct.cast(lib.jac, ct.c_void_p).value
    row: dict[str, Any] = {
        "c_f": per_call(timer, "time_model", f_addr, low.n, y0, pars, low.n),
        "c_j": per_call(timer, "time_jac_ld", j_addr, low.n, y0, pars, low.n * low.n),
    }
    binary, inp = BUILD / f"jacn-lab-{bench.name}", BUILD / f"jacn-lab-{bench.name}.txt"
    inp.write_text(_driver_input(low, bench))
    subprocess.run(
        ["gcc", "-std=gnu17", "-O2", "-w", "-DANALYTIC_JAC", f"-I{SRC_C}", str(ROOT / "c/radau_lab.c"), str(src),
         *[str(SRC_C / s) for s in SOURCES], "-o", str(binary), "-lm"],
        check=True,
    )  # fmt: skip
    runs = []
    for setting, params in RADAU_SETTINGS.items():
        for tol in TOLS:
            r: dict[str, Any] = {"setting": setting, "tol": tol}
            for jac_kind, extra in (("fd", []), ("analytic", ["anjac=1"])):
                out = json.loads(
                    subprocess.run(
                        ["taskset", "-c", str(cpu), str(binary), str(inp), str(bench.t_end),
                         str(tol), str(tol), "20", "2", *params, *extra],
                        check=True, capture_output=True, text=True, timeout=300,
                    ).stdout
                )  # fmt: skip
                out.pop("y_end")
                r[jac_kind] = out
            runs.append(r)
    row["radau_lab"] = runs
    return row


def simulator_case(bench: Bench) -> list[dict]:
    """The user-facing path: `Simulator(...).simulate(t_end)` (100 output steps), warm."""
    from functools import partial

    from mxlpy import Simulator
    from mxlpy.integrators import Native

    model = bench.factory()
    y0 = {k: v * bench.y0_scale for k, v in model.get_initial_conditions().items()}
    rows = []
    for method in ("Radau", "LSODA", "CVODE_BDF"):
        for tol in TOLS:
            r: dict[str, Any] = {"method": method, "tol": tol}
            for jac_kind in ("finite_difference", "analytic"):
                integ = partial(Native, rtol=tol, atol=tol, method=method,
                                backend="llvm", jacobian_method=jac_kind)  # fmt: skip

                def run(integ: Any = integ) -> bool:
                    sim = Simulator(model, y0=y0, integrator=integ, test_run=False)
                    sim.simulate(bench.t_end)
                    value = sim.get_result().value
                    return value is not None and not isinstance(value, Exception)

                t0 = time.perf_counter()
                ok = run()
                r[f"{jac_kind}_first"] = time.perf_counter() - t0
                r[f"{jac_kind}_ok"] = ok
                r[f"{jac_kind}_s"] = timed_solve(run)
            rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--cpu", type=int, default=4)
    ap.add_argument("--models", default="")
    ap.add_argument(
        "--simulator", action="store_true", help="only add Simulator timings"
    )
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    timer = timer_lib()
    rows = json.loads(args.out.read_text()) if args.out.exists() else {}
    if args.simulator:
        for bench in benches():
            if bench.name in rows and "simulator" not in rows[bench.name]:
                rows[bench.name]["simulator"] = simulator_case(bench)
                args.out.write_text(json.dumps(rows, indent=1))
                print(bench.name, "simulator done", flush=True)
        return
    for bench in benches():
        if bench.name in rows or (
            args.models and bench.name not in args.models.split(",")
        ):
            continue
        row = native_case(bench, timer)
        try:
            row |= c_case(bench, timer, args.cpu)
        except Exception as e:  # noqa: BLE001
            row["c_error"] = f"{type(e).__name__}: {e}"[:300]
        rows[bench.name] = row
        args.out.write_text(json.dumps(rows, indent=1))
        s = row["solves"][0]
        print(
            f"{bench.name:16s} n={row['n']:3d} f {row['native_f'] * 1e9:7.0f} ns  J {row['native_j'] * 1e9:8.0f} ns"
            f" (C: f {row.get('c_f', float('nan')) * 1e9:7.0f}  J {row.get('c_j', float('nan')) * 1e9:8.0f})"
            f"  Radau 1e-6 fd {s['fd_s'] * 1e3:.2f} ms an {s['analytic_s'] * 1e3:.2f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
