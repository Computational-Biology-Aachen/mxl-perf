"""ctypes binding for the native build of mxlweb-core's Hairer solvers."""

from __future__ import annotations

import ctypes as ct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"

MODEL_FN = ct.CFUNCTYPE(
    None,
    ct.c_int,
    ct.c_double,
    ct.POINTER(ct.c_double),
    ct.POINTER(ct.c_double),
    ct.POINTER(ct.c_double),
)
DP = ct.POINTER(ct.c_double)
SOLVERS = ("radau5", "dop853", "dopri5")


@dataclass
class HairerResult:
    idid: int
    n_steps: int
    t: np.ndarray
    y: np.ndarray


def load(tag: str = "O2", opt: str = "-O2") -> ct.CDLL:
    subprocess.run(
        ["make", "-s", "-C", str(ROOT / "c"), f"TAG={tag}", f"OPT={opt}"],
        check=True,
    )
    lib = ct.CDLL(str(BUILD / f"libhairer-{tag}.so"))
    lib.set_model_fn_ptr.argtypes = [ct.c_void_p]
    lib.set_model_fn_ptr.restype = None
    lib.init_output.argtypes = [ct.c_int, ct.c_int]
    lib.init_output.restype = None
    lib.free_output.restype = None
    lib.get_out_n.restype = ct.c_int
    lib.get_out_t.restype = DP
    lib.get_out_y.restype = DP
    for s in SOLVERS:
        fn = getattr(lib, f"run_{s}")
        fn.restype = ct.c_int
        fn.argtypes = [
            ct.c_int, ct.c_double, ct.c_double, DP, DP,
            ct.c_double, ct.c_double, ct.c_double, ct.c_int,
        ]  # fmt: skip
    lib.run_lsoda.restype = ct.c_int
    lib.run_lsoda.argtypes = lib.run_radau5.argtypes
    lib.lsoda_set_model.argtypes = [ct.c_void_p]
    lib.lsoda_set_model.restype = None
    lib.lsoda_n_steps.restype = ct.c_int
    return lib


def integrate(
    lib: ct.CDLL,
    fn_ptr: int,
    solver: str,
    y0: np.ndarray,
    pars: np.ndarray,
    t_end: float,
    rtol: float,
    atol: float,
    *,
    nmax: int = 5_000_000,
    record: bool = True,
) -> HairerResult:
    n = len(y0)
    y = y0.copy()
    p = pars.copy() if len(pars) else np.zeros(1)
    if solver == "lsoda":
        lib.lsoda_set_model(fn_ptr)
        idid = lib.run_lsoda(
            n, 0.0, t_end, y.ctypes.data_as(DP), p.ctypes.data_as(DP),
            rtol, atol, 0.0, nmax,
        )  # fmt: skip
        return HairerResult(idid, lib.lsoda_n_steps(), np.empty(0), y[None])
    lib.set_model_fn_ptr(fn_ptr)
    lib.init_output(1000 if record else 0, n)
    idid = getattr(lib, f"run_{solver}")(
        n, 0.0, t_end, y.ctypes.data_as(DP), p.ctypes.data_as(DP),
        rtol, atol, 0.0, nmax,
    )  # fmt: skip
    n_steps = lib.get_out_n()
    if record:
        ts = np.ctypeslib.as_array(lib.get_out_t(), (n_steps,)).copy()
        ys = np.ctypeslib.as_array(lib.get_out_y(), (n_steps, n)).copy()
    else:
        ts, ys = np.empty(0), np.empty((0, n))
    lib.free_output()
    return HairerResult(idid, n_steps, ts, np.vstack([ys, y]) if record else y[None])
