"""Run the history perf suite: (version x backend x size) cases, each a fresh pinned,
memory- and time-capped worker process inside that version's env.

`python -m mxl_perf.history.run [--versions default|new|0.40.0,HEAD,...]
    [--backends ...] [--sizes ...] [--steps ...] [--cpu N]`

Rows go to results/history/perf.jsonl. Re-running skips cases that already have a
row other than error/timeout for the same (sha, backend, n, step) on this host.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any

from mxl_perf.history import envs
from mxl_perf.history.reference import reference
from mxl_perf.history.worker import BACKENDS, MODEL, SIZES, STEPS

WORKER = Path(__file__).with_name("worker.py")
OUT = envs.ROOT / "results/history/perf.jsonl"
RETRY = {"error", "timeout"}


def host() -> dict[str, Any]:
    cpu = next(
        (
            line.split(":")[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return {
        "host": socket.gethostname(),
        "cpu": cpu,
        "kernel": platform.release(),
        "governor": gov.read_text().strip() if gov.exists() else None,
    }


def load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def pick_versions(spec: str, rows: list[dict[str, Any]], hostname: str) -> list[str]:
    if spec == "default":
        return envs.default_versions()
    if spec == "new":
        # releases newer than the newest measured one, plus HEAD if its sha moved
        seen = {r["version"] for r in rows if r["host"] == hostname}
        measured = [v for v in envs.released() if v in seen]
        newest = envs.released().index(measured[-1]) if measured else -1
        out = envs.released()[newest + 1 :]
        head = envs.resolve("HEAD")
        if not any(r["sha"] == head.sha for r in rows if r["host"] == hostname):
            out.append("HEAD")
        return out
    return spec.split(",")


def run_case(
    py: Path, backend: str, n: int, steps: list[str], args: argparse.Namespace
) -> list[dict[str, Any]]:
    cmd = [
        "systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={args.memory}",
        "-p", "MemorySwapMax=0", "timeout", str(args.timeout), "taskset", "-c",
        str(args.cpu), str(py), "-I", str(WORKER), "--backend", backend, "--n", str(n),
        "--steps", ",".join(steps), "--samples", str(args.samples),
        "--budget", str(args.budget), "--ref", str(reference(n)),
    ]  # fmt: skip
    env = os.environ | {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
        "JAX_PLATFORMS": "cpu",
    }
    res = subprocess.run(
        cmd, capture_output=True, text=True, env=env, cwd=envs.BUILD, check=False
    )
    base = {"backend": backend, "n": n}
    rows = [
        json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")
    ]
    got = {r["step"] for r in rows}
    if res.returncode == 124:
        extra = {"status": "timeout", "timeout_s": args.timeout}
    elif res.returncode != 0:
        extra = {"status": "error", "message": (res.stderr + res.stdout)[-1500:]}
    else:
        extra = {"status": "error", "message": "worker printed no row for this step"}
    return rows + [base | {"step": s} | extra for s in steps if s not in got]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--versions", default="default", help="default | new | v1,v2,HEAD")
    p.add_argument("--backends", default=",".join(BACKENDS))
    p.add_argument("--sizes", default=",".join(map(str, SIZES)))
    p.add_argument("--steps", default=",".join(STEPS))
    p.add_argument("--cpu", type=int, default=4)
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--budget", type=float, default=20.0)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--memory", default="8G")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    meta = host()
    rows = load(args.out)
    done = {
        (r["sha"], r["backend"], r["n"], r["step"])
        for r in rows
        if r["host"] == meta["host"] and r["status"] not in RETRY
    }
    steps = args.steps.split(",")
    sizes = sorted(int(n) for n in args.sizes.split(","))
    versions = pick_versions(args.versions, rows, meta["host"])
    print(f"versions: {versions}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # build is backend-independent: measured once, as the MODEL pseudo-backend
    plan = {b: [s for s in steps if s != "build"] for b in args.backends.split(",")}
    if "build" in steps:
        plan = {MODEL: ["build"]} | plan
    resolved = [envs.resolve(label) for label in versions]
    # Size-major: every version at N=10 first, so a slow N=1000 case on an old
    # version doesn't hold back the rest of the history.
    todo = [
        (v, b, n, want)
        for n in sizes
        for v in resolved
        for b, b_steps in plan.items()
        if (want := [s for s in b_steps if (v.sha, b, n, s) not in done])
    ]
    print(f"{len(todo)} cases to run", flush=True)
    blocked: dict[tuple[str, str], str] = {}  # (sha, backend) -> why larger N skip
    with args.out.open("a") as f:
        for i, (v, b, n, want) in enumerate(todo, 1):
            try:
                py = envs.make_env(v)
            except subprocess.CalledProcessError as e:
                for s in want:
                    f.write(json.dumps({"version": v.label, "sha": v.sha, "date": v.date,
                        "backend": b, "n": n, "step": s, "status": "error",
                        "message": f"env build failed: {e}"} | meta) + "\n")  # fmt: skip
                print(f"[{i}/{len(todo)}] {v.label}: env build failed", flush=True)
                continue
            tag = {"version": v.label, "sha": v.sha, "date": v.date, "pypi": v.pypi,
                   "repairs": envs.repairs(v)} | meta  # fmt: skip
            if why := blocked.get((v.sha, b)):
                out = [{"backend": b, "n": n, "step": s, "status": why} for s in want]
            else:
                out = run_case(py, b, n, want, args)
            for r in out:
                f.write(json.dumps(tag | r) + "\n")
            f.flush()
            status = {r["status"] for r in out}
            if status <= {"unavailable"}:
                blocked[v.sha, b] = "unavailable"
            elif "timeout" in status:
                blocked[v.sha, b] = "skipped"  # a smaller N already timed out
            print(
                f"[{i}/{len(todo)}] {v.label} {b} n={n}: {sorted(status)}", flush=True
            )


if __name__ == "__main__":
    main()
