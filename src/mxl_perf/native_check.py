"""Run MxlPy's Native integrator through `Simulator` on every mxl-models model.

Uses MxlPy's own env: `pkg-py/MxlPy/.venv/bin/python native_check.py OUT.json`.
"""

from __future__ import annotations

import inspect
import json
import signal
import sys
import time
import warnings
from functools import partial
from typing import Any

sys.path.insert(0, str(__file__).rsplit("/misc/", 1)[0] + "/pkg-py/mxl-models/src")

import mxlmodels
import numpy as np
from mxlpy import Native, Scipy, Simulator
from mxlpy.integrators.int_native import NativeLoweringError

T_END = 500.0
CASE_LIMIT_S = 30
CONFIGS = {
    "llvm": partial(Native, backend="llvm"),
    "llvm_reuse": partial(Native, backend="llvm", reuse_jacobian=True),
    "wasm": partial(Native, backend="wasm"),
    "llvm_lsoda": partial(Native, backend="llvm", method="LSODA"),
    "scipy_lsoda": partial(Scipy, method="LSODA"),
    "scipy_radau": partial(Scipy, method="Radau"),
}


class _TimeoutError(Exception):
    pass


def _alarm(*_: object) -> None:
    raise _TimeoutError


def _final(fn: Any, integrator: Any) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    sim = Simulator(fn(), integrator=integrator)
    build = time.perf_counter() - t0
    best = float("inf")
    for _ in range(3):
        sim.clear_results()
        t0 = time.perf_counter()
        sim.simulate(T_END)
        best = min(best, time.perf_counter() - t0)
    res = sim.get_result().unwrap_or_err().variables
    return res.iloc[-1].to_numpy(dtype=float), build, best


def _outputs(fn: Any) -> dict[str, Any]:
    """Compiled against Python results on one model, reading every column."""
    from mxlpy.integrators import int_native

    sim = Simulator(fn(), integrator=partial(Native, backend="llvm")).simulate(T_END)
    res = sim.get_result().unwrap_or_err()
    t0 = time.perf_counter()
    res._compute_args()
    first = time.perf_counter() - t0
    res.raw_args.clear()
    t0 = time.perf_counter()
    compiled = res._compute_args()[0]
    again = time.perf_counter() - t0
    t0 = time.perf_counter()
    python = res._python_args(res.raw_variables[0])
    python_s = time.perf_counter() - t0
    key = ("outputs", "llvm", int_native.fingerprint(res.model))
    a, b = compiled[python.columns].to_numpy(dtype=float), python.to_numpy(dtype=float)
    mask = np.isfinite(b) & (np.abs(b) > 1e-10)
    return {
        "compiled": int_native._CACHE.get(key) is not None,
        "first_s": first,
        "again_s": again,
        "python_s": python_s,
        "columns": b.shape[1],
        "max_rel_diff": float((np.abs(a - b)[mask] / np.abs(b)[mask]).max())
        if mask.any()
        else 0.0,
    }


def main() -> None:
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGALRM, _alarm)
    rows = []
    for name, fn in inspect.getmembers(mxlmodels, inspect.isfunction):
        if not name.startswith("get_") or any(
            p.default is p.empty for p in inspect.signature(fn).parameters.values()
        ):
            continue
        row: dict[str, Any] = {"model": name.removeprefix("get_")}
        rows.append(row)
        signal.alarm(CASE_LIMIT_S)
        try:
            ref, *_ = _final(fn, partial(Scipy, method="Radau", rtol=1e-11, atol=1e-11))
        except Exception as e:  # noqa: BLE001
            row["reference"] = type(e).__name__
            ref = None
        finally:
            signal.alarm(0)
        for label, integrator in CONFIGS.items():
            signal.alarm(CASE_LIMIT_S)
            try:
                y, build, sim = _final(fn, integrator)
                err = (
                    None
                    if ref is None
                    else float(np.max(np.abs(y - ref) / (np.abs(ref) + 1e-6)))
                )
                row[label] = {"build_s": build, "sim_s": sim, "err": err}
            except NativeLoweringError as e:
                row[label] = {"status": "not lowerable", "message": str(e)[:200]}
            except BaseException as e:  # noqa: BLE001
                row[label] = {"status": type(e).__name__, "message": str(e)[:200]}
            finally:
                signal.alarm(0)
        signal.alarm(CASE_LIMIT_S)
        try:
            row["outputs"] = _outputs(fn)
        except BaseException as e:  # noqa: BLE001
            row["outputs"] = {"status": type(e).__name__, "message": str(e)[:200]}
        finally:
            signal.alarm(0)
        print(
            row["model"],
            {
                k: (v if isinstance(v, str) else v.get("status", "ok"))
                for k, v in row.items()
                if k != "model"
            },
            flush=True,
        )
        with open(sys.argv[1], "w") as f:  # noqa: PTH123
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
