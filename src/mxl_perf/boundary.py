"""Microbenchmarks of the Python <-> C boundary, in ns per call (no solver or model)."""

from __future__ import annotations

import ctypes as ct
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cffi
import numba
import numpy as np

from mxl_perf.hairer import BUILD

NOOP = """
void noop(void) {}
void rhs_like(int n, double t, const double *y, double *dydt, const double *pars) { (void)t; (void)pars; for (int i = 0; i < n; i++) dydt[i] = y[i]; }
"""


def ns_per_call(fn: Any, seconds: float = 0.5) -> float:
    calls, elapsed = 0, 0.0
    while elapsed < seconds:
        t0 = time.perf_counter()
        for _ in range(1000):
            fn()
        elapsed += time.perf_counter() - t0
        calls += 1000
    return elapsed / calls * 1e9


def main() -> None:
    BUILD.mkdir(exist_ok=True)
    src, so = BUILD / "noop.c", BUILD / "noop.so"
    src.write_text(NOOP)
    subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", str(src), "-o", str(so)], check=True
    )
    lib = ct.CDLL(str(so))
    lib.noop.restype = None
    lib.rhs_like.restype = None
    lib.rhs_like.argtypes = [
        ct.c_int,
        ct.c_double,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
    ]
    ffi = cffi.FFI()
    ffi.cdef(
        "void noop(void); void rhs_like(int, double, const double *, double *, const double *);"
    )
    cf = ffi.dlopen(str(so))

    def python_noop() -> None:
        return

    results: dict[str, Any] = {"loop_python_function_noop": ns_per_call(python_noop)}
    results["ctypes_noop"] = ns_per_call(lib.noop)
    results["cffi_noop"] = ns_per_call(cf.noop)

    for n in (2, 5, 16, 24, 41, 200):
        y = np.ones(n)
        pars = np.ones(4)
        ydata, pdata = y.ctypes.data, pars.ctypes.data
        cy, cp = ffi.from_buffer("double[]", y), ffi.from_buffer("double[]", pars)
        row: dict[str, float] = {}
        row["np_empty"] = ns_per_call(lambda n=n: np.empty(n))
        row["np_copy"] = ns_per_call(y.copy)
        row["y_ctypes_data_attr"] = ns_per_call(lambda y=y: y.ctypes.data)
        row["ffi_from_buffer"] = ns_per_call(lambda y=y: ffi.from_buffer("double[]", y))
        row["tuple_to_array"] = ns_per_call(
            lambda t=tuple(y.tolist()): np.asarray(t, dtype=float)
        )
        row["iterate_array_to_floats"] = ns_per_call(lambda y=y: list(y))
        row["dict_zip_values"] = ns_per_call(
            lambda y=y, ks=[str(i) for i in range(n)]: dict(zip(ks, y, strict=True))
        )

        dydt = np.empty(n)
        ddata = dydt.ctypes.data
        row["ctypes_rhs_call_prepared_ptrs"] = ns_per_call(
            lambda: lib.rhs_like(n, 0.0, ydata, ddata, pdata)
        )
        cd = ffi.from_buffer("double[]", dydt)
        row["cffi_rhs_call_prepared_ptrs"] = ns_per_call(
            lambda: cf.rhs_like(n, 0.0, cy, cd, cp)
        )

        def ctypes_full(y: np.ndarray = y) -> np.ndarray:
            out = np.empty(n)
            lib.rhs_like(n, 0.0, y.ctypes.data, out.ctypes.data, pdata)
            return out

        def cffi_full(y: np.ndarray = y) -> np.ndarray:
            out = np.empty(n)
            cf.rhs_like(
                n,
                0.0,
                ffi.from_buffer("double[]", y),
                ffi.from_buffer("double[]", out),
                cp,
            )
            return out

        @numba.njit
        def nb(y: np.ndarray) -> np.ndarray:
            return y.copy()

        nb(y)
        row["ctypes_full_crossing"] = ns_per_call(ctypes_full)
        row["cffi_full_crossing"] = ns_per_call(cffi_full)
        row["numba_full_crossing"] = ns_per_call(lambda y=y: nb(y))
        results[f"n={n}"] = row

    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
