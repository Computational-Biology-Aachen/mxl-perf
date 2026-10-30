"""Does the Jacobian route explain Julia's remaining lead? Same analytic Jacobian in C and Julia.

`python -m mxl_perf.jac_study OUT.json`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from mxl_perf import codegen_c
from mxl_perf.bench import _driver_input, reference, traj_error
from mxl_perf.hairer import BUILD, ROOT
from mxl_perf.lower import Lowered, lower
from mxl_perf.models import BENCHES
from mxl_perf.radau_lab import SOURCES, SRC_C, STIFF

TOLS = (1e-4, 1e-6, 1e-8, 1e-10)
TUNED = ["hess=1", "thet=0.05", "nit=10", "quot2=1.5", "growth=8"]
C_CASES = {
    "fd": TUNED,
    "analytic": [*TUNED, "anjac=1"],
    "analytic_thet_default": ["hess=1", "nit=10", "quot2=1.5", "anjac=1"],
}
JULIA = BUILD / "julia/julia-1.13.3/bin/julia"


def check_jacobian(low: Lowered, so: str) -> float:
    """Worst relative difference against central differences of the C RHS at random states."""
    import ctypes as ct

    lib = ct.CDLL(so)
    dp = ct.POINTER(ct.c_double)
    rng = np.random.default_rng(0)
    scale = np.where(low.y0 > 0, low.y0, 1.0)
    pars = low.pars.astype(float).copy()
    worst = 0.0
    for _ in range(50):
        y = scale * rng.uniform(0.5, 1.5, low.n)
        got = np.zeros(low.n * low.n)
        lib.jac(
            low.n,
            ct.c_double(0.0),
            y.ctypes.data_as(dp),
            got.ctypes.data_as(dp),
            low.n,
            pars.ctypes.data_as(dp),
        )
        for j in range(low.n):
            h = 1e-6 * max(abs(y[j]), 1e-6)
            up, dn, f = y.copy(), y.copy(), np.zeros(low.n)
            up[j] += h
            dn[j] -= h
            lib.fcn(
                low.n,
                ct.c_double(0.0),
                up.ctypes.data_as(dp),
                f.ctypes.data_as(dp),
                pars.ctypes.data_as(dp),
            )
            a = f.copy()
            lib.fcn(
                low.n,
                ct.c_double(0.0),
                dn.ctypes.data_as(dp),
                f.ctypes.data_as(dp),
                pars.ctypes.data_as(dp),
            )
            fd = (a - f) / (2 * h)
            col = got[j * low.n :: 1][: low.n]
            big = np.abs(fd) > 1e-4 * max(np.abs(got).max(), 1.0) * 1e-3
            if big.any():
                worst = max(
                    worst,
                    float((np.abs(col - fd)[big] / (np.abs(fd[big]) + 1e-12)).max()),
                )
    return worst


def main() -> None:
    rows: dict = {}
    for name in STIFF:
        bench = BENCHES[name]
        low = lower(bench.factory())
        ref = reference(bench, low)
        src, binary, inp, so = (
            BUILD / f"js-{name}.c",
            BUILD / f"js-{name}",
            BUILD / f"js-{name}.txt",
            BUILD / f"js-{name}.so",
        )
        src.write_text(
            "#include <stdbool.h>\n" + codegen_c.to_c(low) + codegen_c.jac_c(low)
        )
        inp.write_text(_driver_input(low, bench))
        subprocess.run(
            ["gcc", "-std=gnu17", "-w", "-O2", "-DANALYTIC_JAC", f"-I{SRC_C}", str(ROOT / "c/radau_lab.c"), str(src),
             *[str(SRC_C / s) for s in SOURCES], "-o", str(binary), "-lm"],
            check=True,
        )  # fmt: skip
        subprocess.run(
            [
                "gcc",
                "-std=gnu17",
                "-w",
                "-O2",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(so),
                "-lm",
            ],
            check=True,
        )
        out = {"jac_check": check_jacobian(low, str(so)), "c": [], "julia": []}
        print(
            name,
            "jacobian check, worst relative difference",
            out["jac_check"],
            flush=True,
        )
        for label, params in C_CASES.items():
            for tol in TOLS:
                res = subprocess.run(
                    ["taskset", "-c", "4", str(binary), str(inp), str(bench.t_end), str(tol), str(tol), "20", "2", *params],
                    check=True, capture_output=True, text=True, timeout=60,
                )  # fmt: skip
                r = json.loads(res.stdout)
                r["err"] = traj_error(np.array(r.pop("y_end")), ref)
                out["c"].append({"jac": label, "tol": tol, **r})
        model, jac = BUILD / f"js-{name}.jl", BUILD / f"js-{name}-jac.jl"
        model.write_text(codegen_c.to_julia(low))
        jac.write_text(codegen_c.jac_julia(low))
        res = subprocess.run(
            ["taskset", "-c", "4", str(JULIA), f"--project={ROOT / 'julia'}", "--startup-file=no", "--threads=1",
             str(ROOT / "julia/jac_study.jl"), str(model), str(jac), str(inp), str(bench.t_end)],
            capture_output=True, text=True, check=False, timeout=280,
            env=os.environ | {"JULIA_DEPOT_PATH": str(BUILD / "julia-depot"), "OPENBLAS_NUM_THREADS": "1"},
        )  # fmt: skip
        if res.returncode != 0:
            print(res.stderr[:1500], flush=True)
            continue
        for line in res.stdout.strip().splitlines():
            r = json.loads(line)
            if "jac_ns" in r:
                out["julia_jac_ns"] = r["jac_ns"]
                continue
            r["err"] = traj_error(np.array(r.pop("y_end")), ref)
            out["julia"].append(r)
        rows[name] = out
        (ROOT / sys.argv[1]).write_text(json.dumps(rows, indent=1))
        for r in out["c"]:
            print(
                f"C {r['jac']:22} {r['tol']:g} {r['median_s'] * 1e3:8.3f} ms err {r['err']:.1e} nfcn {r['nfcn']} njac {r['njac']} ndec {r['ndec']} nsol {r['nsol']} acc {r['naccpt']} rej {r['nrejct']}",
                flush=True,
            )
        for r in out["julia"]:
            print(
                f"J {r['jac']:22} {r['tol']:g} {r['median_s'] * 1e3:8.3f} ms err {r['err']:.1e} nf {r['nf']} njac {r['njac']} nw {r['nw']} nsol {r['nsolve']} newton {r['newton']} acc {r['accept']} rej {r['reject']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
