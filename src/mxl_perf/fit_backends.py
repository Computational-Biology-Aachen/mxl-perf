"""mxlweb-core's parameter Jacobian: lmdif over finite differences vs lmder over codegen
forward sensitivities. `python -m mxl_perf.fit_backends OUT.jsonl [--cpu N]`.

The model is the tanh chain of `mxl_perf.gradients`, exported to mxlweb-core with
`generate_model_code_mxlweb`. Data: all variables at 20 time points from the true parameters
(Native, rtol 1e-10). Start: every fitted parameter scaled by U(0.7, 1.3), fixed seed. Each
backend runs in its own node process (`node/fit-backends.ts`), time and memory limited.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np

from mxl_perf.gradients import chain
from mxl_perf.hairer import ROOT

PROBLEMS = (3, 5, 10)
RTOL = 1e-8


def prepare(n: int) -> Path:
    from mxlpy import Simulator
    from mxlpy.integrators import Native
    from mxlpy.meta import generate_model_code_mxlweb

    model = chain(n)
    out = ROOT / "node/.wat" / f"fitchain{n}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.ts").write_text(generate_model_code_mxlweb(model))
    times = np.linspace(0.5, 10, 20)
    res = (
        Simulator(model, integrator=partial(Native, rtol=1e-10, atol=1e-12))
        .simulate_time_course(times)
        .get_result()
        .unwrap_or_err()
    )
    data = res.get_variables(
        include_derived_variables=False,
        include_surrogate_variables=False,
        include_readouts=False,
    ).loc[times]
    names = model.get_parameter_names()
    true = model.get_parameter_values()
    rng = np.random.default_rng(1)
    p0 = {k: v * float(rng.uniform(0.7, 1.3)) for k, v in true.items()}
    ic = model.get_initial_conditions()
    cfg = {
        "dir": str(out),
        "theta": names,
        "dataT": times.tolist(),
        "dataY": data.to_numpy().T.ravel().tolist(),
        "y0": [ic[k] for k in model.get_variable_names()],
        "p0": [p0[k] for k in names],
        "true": [true[k] for k in names],
        "rtol": RTOL,
        "atol": RTOL * 1e-2,
        "maxfev": 200,
        "fitBudget": 600,
        "repeats": 3,
    }
    path = out / "config.json"
    path.write_text(json.dumps(cfg))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--cpu", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1200)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    done = set()
    if args.out.exists():
        done = {
            (r["n"], r["backend"])
            for r in map(json.loads, args.out.read_text().splitlines())
        }
    for n in PROBLEMS:
        cfg_path = prepare(n)
        cfg = json.loads(cfg_path.read_text())
        for backend in ("lm", "lm-jacobian"):
            if (n, backend) in done:
                continue
            cmd = [
                "systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G",
                "-p", "MemorySwapMax=0", "-p", f"RuntimeMaxSec={args.timeout}",
                "taskset", "-c", str(args.cpu), "bash", "-c",
                # wat-compiler spreads the whole module into one call: the augmented
                # n = 10 module (1210 outputs) overflows node's default stack.
                (
                    "ulimit -s 1000000; exec node --stack-size=500000 --conditions=svelte"
                    f" --import tsx fit-backends.ts {cfg_path} {backend}"
                ),
            ]  # fmt: skip
            proc = subprocess.run(
                cmd, cwd=ROOT / "node", capture_output=True, text=True, check=False
            )
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
            if lines:
                row = json.loads(lines[-1]) | {"status": "ok"}
                par = np.array(row.pop("params"))
                true = np.array(cfg["true"])
                row["max_rel_par_error"] = float(
                    np.max(np.abs(par - true) / np.abs(true))
                )
            else:
                row = {"backend": backend, "status": "timeout/oom" if proc.returncode else "failed",
                       "error": (proc.stderr or proc.stdout).strip()[-300:]}  # fmt: skip
            row |= {"n": n, "n_par": len(cfg["theta"])}
            with args.out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                json.dumps({k: v for k, v in row.items() if k != "error"}),
                row.get("error", ""),
                flush=True,
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
