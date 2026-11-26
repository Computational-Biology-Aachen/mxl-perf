"""Run the full timing matrix, one fresh pinned and memory-capped process per case.

`python -m mxl_perf.matrix OUT_DIR [--cpu N] [--samples N] [--budget S] [--only-model M]`
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from mxl_perf.hairer import ROOT
from mxl_perf.models import BENCHES

SCIPY = ("P0", "P1", "P2", "P3ctypes", "P3cffi")
HAIRER = ("C1", "N1", "N2", "N3", "W1", "W1b", "W2")
C1_VARIANTS = ("C1inline", "C1O3")
DEFAULT_TOL = (1e-8, 1e-8)
WASM_TOL = (1e-6, 1e-8)
SWEEP = ((1e-4, 1e-4), (1e-6, 1e-6), (1e-10, 1e-10))
SWEEP_STRATEGIES = ("P0", "P3cffi", "C1", "N3")


def cases() -> list[tuple[str, str, str, float, float]]:
    out = []
    for name, b in BENCHES.items():
        rtol, atol = DEFAULT_TOL
        solvers = ("radau", "dop853", "dopri5") if not b.stiff else ("radau",)
        strategies = (*SCIPY, *HAIRER, *C1_VARIANTS, "J1")
        if b.handwritten:
            strategies = ("C0", *strategies)
        for solver in solvers:
            out += [(s, name, solver, rtol, atol) for s in strategies]
        out += [(s, name, "lsoda", rtol, atol) for s in SCIPY]
        out += [("P0sim", name, s, rtol, atol) for s in ("radau", "lsoda")]
        out += [(s, name, "radau", *WASM_TOL) for s in ("C1", "N3", "W2", "P0")]
        out += [(s, name, "radau", *t) for s in SWEEP_STRATEGIES for t in SWEEP]
    return out


POLICY_SCIPY = ("P0sim", "P0", "P1", "P2", "P3ctypes", "P3cffi")
POLICY_NATIVE = ("C1", "N3")
# Same method as the rest of the row: LSODA, or Radau IIA order 5.
JULIA_SAME = {"lsoda": ("JLlsoda",), "radau": ("JLRadauIIA5", "JLRadauIIA5fd")}
# What the Julia suite would pick itself; measured at equal error, not equal tolerance.
JULIA_SUITE = {"lsoda": ("JLTsit5", "JLVern7"), "radau": ("JLRodas5P", "JLFBDF")}
POLICY_SWEEP = (1e-4, 1e-6, 1e-8, 1e-10)
POLICY_SWEPT = ("P0", "P3cffi", "C1", "N3")


def policy_cases() -> list[tuple[str, str, str, float, float]]:
    """LSODA for non-stiff models and Radau for stiff ones, as MxlPy users would choose."""
    out = []
    for name, b in BENCHES.items():
        solver = "radau" if b.stiff else "lsoda"
        rows = [*POLICY_SCIPY, *POLICY_NATIVE]
        if b.handwritten:
            rows.insert(len(POLICY_SCIPY), "C0")
        if solver == "radau":
            rows.append("W2")
        rows += [*JULIA_SAME[solver], *JULIA_SUITE[solver]]
        out += [(s, name, solver, *DEFAULT_TOL) for s in rows]
        swept = (*POLICY_SWEPT, *JULIA_SAME[solver], *JULIA_SUITE[solver])
        out += [
            (s, name, solver, t, t)
            for s in swept
            for t in POLICY_SWEEP
            if t != DEFAULT_TOL[0]
        ]
    return out


def tuned_cases() -> list[tuple[str, str, str, float, float]]:
    """Radau rows on the stiff models, re-measured after tuning `radau5_wrapper.c`."""
    out = []
    for name, b in BENCHES.items():
        if not b.stiff:
            continue
        out += [(s, name, "radau", *DEFAULT_TOL) for s in ("W2", "JLRadauIIA5fd")]
        out += [("C0", name, "radau", *DEFAULT_TOL)] if b.handwritten else []
        out += [
            (s, name, "radau", t, t)
            for s in ("C1", "C1O3", "N3", "JLRadauIIA5")
            for t in POLICY_SWEEP
        ]
    return out


def native_cases() -> list[tuple[str, str, str, float, float]]:
    """MxlPy's Native integrator through `Simulator`, with `Simulator` alongside.

    Non-stiff models also run LSODA, on both sides.
    """
    out = []
    for name in BENCHES:
        b = BENCHES[name]
        out += [
            (s, name, "radau", *DEFAULT_TOL)
            for s in ("P0sim", "P0simraw", "MNraw", "MNreuseraw", "MNwasmraw")
        ]
        if not b.stiff:
            out += [
                (s, name, "lsoda", *DEFAULT_TOL)
                for s in (
                    "P0sim", "P0simraw", "MNlsoda", "MNlsodaraw", "MNwasmlsoda",
                    "MNwasmlsodaraw",
                )  # fmt: skip
            ]
        out += [
            (s, name, "radau", t, t)
            for s in ("MN", "MNreuse", "MNwasm")
            for t in POLICY_SWEEP
        ]
    return out


PYRHS = ("P0", "P3cffi", "N0", "N3")


def pyrhs_cases() -> list[tuple[str, str, str, float, float]]:
    """Radau on every model: scipy or native loop, each with a Python or compiled model."""
    return [
        (s, name, "radau", t, t)
        for name in BENCHES
        for s in PYRHS
        for t in POLICY_SWEEP
    ]


def run_case(
    case: tuple[str, str, str, float, float], args: argparse.Namespace
) -> dict[str, Any]:
    strategy, model, solver, rtol, atol = case
    cmd = [
        "systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0",
        "timeout", str(args.timeout), "taskset", "-c", str(args.cpu), sys.executable,
        "-m", "mxl_perf.bench", strategy, model, solver, str(rtol), str(atol),
        "--samples", str(args.samples), "--budget", str(args.budget),
    ]  # fmt: skip
    env = os.environ | {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    res = subprocess.run(
        cmd, capture_output=True, text=True, env=env, cwd=ROOT, check=False
    )
    base = {
        "strategy": strategy,
        "model": model,
        "solver": solver,
        "rtol": rtol,
        "atol": atol,
    }
    if res.returncode == 124:
        return base | {"status": "timeout", "timeout_s": args.timeout}
    if res.returncode != 0:
        return base | {"status": "error", "message": (res.stderr + res.stdout)[-1500:]}
    return json.loads(res.stdout.strip().splitlines()[-1])


def machine() -> dict[str, Any]:
    def git(path: str) -> str:
        return subprocess.run(
            ["git", "-C", str(ROOT / path), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip

    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    cpu = next(
        line.split(":")[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return {
        "cpu": cpu,
        "kernel": platform.release(),
        "python": platform.python_version(),
        "governor": gov.read_text().strip() if gov.exists() else None,
        "shas": {
            p: git(p)
            for p in (
                "../../pkg-py/MxlPy",
                "../../pkg-py/mxl-models",
                "../../pkg-js/mxlweb-core",
            )
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cpu", type=int, default=4)
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--budget", type=float, default=60.0)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--policy", action="store_true", help="LSODA non-stiff, Radau stiff")
    p.add_argument("--tuned", action="store_true", help="stiff Radau rows after tuning")
    p.add_argument("--native", action="store_true", help="MxlPy's Native integrator")
    p.add_argument("--pyrhs", action="store_true", help="Radau loop x model language")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "machine.json").write_text(json.dumps(machine(), indent=2))
    path = args.out / "runs.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["status"] == "error":
                continue
            done.add((r["strategy"], r["model"], r["solver"], r["rtol"], r["atol"]))
    chosen = (
        pyrhs_cases()
        if args.pyrhs
        else native_cases()
        if args.native
        else tuned_cases()
        if args.tuned
        else policy_cases()
        if args.policy
        else cases()
    )
    todo = [c for c in chosen if c not in done]
    print(f"{len(todo)} cases to run", flush=True)
    with path.open("a") as f:
        for i, case in enumerate(todo, 1):
            r = run_case(case, args)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {case} -> {r.get('status')}", flush=True)


if __name__ == "__main__":
    main()
