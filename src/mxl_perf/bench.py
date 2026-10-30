"""Run one strategy x model x solver x tolerance case and print a JSON result.

`python -m mxl_perf.bench STRATEGY MODEL SOLVER RTOL ATOL [--samples N] [--budget S]`
Each case is a fresh process, so setup costs and peak RSS don't leak between cases.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from mxl_perf import codegen_c, hairer
from mxl_perf.hairer import BUILD, ROOT
from mxl_perf.lower import lower
from mxl_perf.models import BENCHES, Bench
from mxl_perf.strategies import HAIRER_SOLVER, NMAX, REGISTRY, Strategy

RHS_GATE_TOL = 1e-10
TRAJ_GATE_TOL = 1e-3
ERR_FLOOR = 1e-6
GATE_STATES = 1000
JULIA = BUILD / "julia/julia-1.13.3/bin/julia"


def reference(bench: Bench, low: Any) -> np.ndarray:
    path = BUILD / f"ref-{bench.name}.json"
    if path.exists():
        return np.array(json.loads(path.read_text()))
    src, so = BUILD / f"ref-{bench.name}.c", BUILD / f"ref-{bench.name}.so"
    src.write_text(codegen_c.to_c(low))
    codegen_c.compile_shared(src, so)
    import ctypes as ct

    ptr = ct.cast(ct.CDLL(str(so)).fcn, ct.c_void_p).value
    r = hairer.integrate(
        hairer.load(), ptr, "radau5", low.y0 * bench.y0_scale, low.pars,
        bench.t_end, 1e-13, 1e-13, nmax=NMAX,
    )  # fmt: skip
    if r.idid <= 0:
        msg = f"reference run failed for {bench.name}: idid={r.idid}"
        raise RuntimeError(msg)
    path.write_text(json.dumps(r.y[-1].tolist()))
    return r.y[-1]


def traj_error(y_end: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(y_end - ref) / (np.abs(ref) + ERR_FLOOR)))


def rhs_gate(st: Strategy, n_states: int = 1000) -> float | None:
    if st.rhs_once(0.0, st.y0) is None:
        return None
    rng = np.random.default_rng(0)
    worst = 0.0
    scale = np.where(st.y0 > 0, st.y0, 1.0)
    for _ in range(n_states):
        y = scale * rng.uniform(0.5, 1.5, st.low.n)
        t = float(rng.uniform(0, st.bench.t_end))
        got = st.rhs_once(t, y)
        ref = np.asarray(st.model(t, y), dtype=float)
        mask = np.isfinite(ref)
        rel = np.abs(got[mask] - ref[mask]) / (np.abs(ref[mask]) + 1e-12)
        worst = max(worst, float(rel.max()) if rel.size else 0.0)
    return worst


def time_samples(st: Strategy, samples: int, budget: float) -> tuple[list[float], int]:
    st.run()
    t0 = time.perf_counter()
    st.run()
    single = time.perf_counter() - t0
    batch = max(1, int(0.005 / max(single, 1e-7)))
    out: list[float] = []
    started = time.perf_counter()
    for i in range(samples):
        if i >= 3 and time.perf_counter() - started > budget:
            break
        t0 = time.perf_counter()
        for _ in range(batch):
            st.run()
        out.append((time.perf_counter() - t0) / batch)
    return out, batch


def time_rhs(st: Strategy, calls_budget: float = 0.3) -> float | None:
    fun = getattr(st, "fun", None)
    if fun is None:
        return None
    y = st.y0.copy()
    calls, elapsed = 0, 0.0
    while elapsed < calls_budget:
        t0 = time.perf_counter()
        for _ in range(200):
            fun(0.0, y)
        elapsed += time.perf_counter() - t0
        calls += 200
    return elapsed / calls * 1e9


def _run_python(args: argparse.Namespace, bench: Bench, base: dict[str, Any]) -> None:
    model = bench.factory()
    base["rss_after_import_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    low = lower(model)
    lower_s = time.perf_counter() - t0
    st = REGISTRY[args.strategy](bench, model, low, args.solver, args.rtol, args.atol)
    st.setup["lower_s"] = lower_s
    st.prepare()
    ref = reference(bench, low)
    outcome = st.run()
    base |= {"family": st.family, "setup": st.setup, "rhs_gate": rhs_gate(st)}
    if not outcome.ok:
        base |= {"status": "solver_failed", "message": outcome.message,
                 "n_steps": outcome.n_steps, "nfev": outcome.nfev}  # fmt: skip
        return
    samples, batch = time_samples(st, args.samples, args.budget)
    outcome = st.run()
    nfev = st.count_nfev() if hasattr(st, "count_nfev") else outcome.nfev
    base |= {
        "status": "ok",
        "samples_s": samples,
        "batch": batch,
        "n_steps": outcome.n_steps,
        "nfev": nfev,
        "njev": outcome.njev,
        "err": traj_error(outcome.y_end, ref),
        "rhs_ns": time_rhs(st),
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def build_driver(
    bench: Bench, strategy: str, opt: str
) -> tuple[Path, dict[str, float], Any]:
    model = bench.factory()
    t0 = time.perf_counter()
    low = lower(model)
    setup = {"lower_s": time.perf_counter() - t0}
    tag = f"{bench.name}-{strategy}"
    if strategy == "C0":
        src = ROOT / "c/handwritten" / f"{bench.name}.c"
    else:
        src = BUILD / f"{tag}-model.c"
        t0 = time.perf_counter()
        src.write_text(codegen_c.to_c(low, inline_pars=strategy == "C1inline"))
        setup["codegen_s"] = time.perf_counter() - t0
    binary = BUILD / f"driver-{tag}"
    t0 = time.perf_counter()
    subprocess.run(
        [
            "make",
            "-s",
            "-C",
            str(ROOT / "c"),
            "driver",
            f"MODEL={src}",
            f"OUT={binary}",
            f"OPT={opt}",
        ],
        check=True,
    )
    setup["compile_s_including_solvers"] = time.perf_counter() - t0
    return binary, setup, low


def _driver_input(low: Any, bench: Bench) -> str:
    values = [f"{low.n} {len(low.pars)}"]
    values += [repr(float(v)) for v in low.y0 * bench.y0_scale]
    values += [repr(float(v)) for v in low.pars]
    return "\n".join(values)


def _run_driver(args: argparse.Namespace, bench: Bench, base: dict[str, Any]) -> None:
    opt = "-O3 -march=native" if args.strategy == "C1O3" else "-O2"
    binary, setup, low = build_driver(bench, args.strategy, opt)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=BUILD, delete=False) as f:
        f.write(_driver_input(low, bench))
    res = subprocess.run(
        [str(binary), HAIRER_SOLVER[args.solver], f.name, str(bench.t_end), str(args.rtol),
         str(args.atol), str(args.samples), str(args.budget), str(NMAX)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    Path(f.name).unlink()
    data = json.loads(res.stdout)
    ok = data["idid"] > 0
    base |= {"family": "c", "setup": setup, "status": "ok" if ok else "solver_failed",
             "message": f"idid={data['idid']}"}  # fmt: skip
    base |= {
        k: data[k]
        for k in ("samples_s", "batch", "n_steps", "nfev", "rhs_ns", "peak_rss_kb")
    }
    if ok:
        base["err"] = traj_error(np.array(data["y_end"]), reference(bench, low))


def _run_node(args: argparse.Namespace, bench: Bench, base: dict[str, Any]) -> None:
    from mxl_perf.strategies import export_wat

    model = bench.factory()
    low = lower(model)
    st = Strategy(bench, model, low, args.solver, args.rtol, args.atol)
    data = export_wat(st)
    cfg = {
        "wat": data["wat"], "y0": data["y0"], "pars": data["pars"],
        "solver": HAIRER_SOLVER[args.solver], "t_end": bench.t_end, "rtol": args.rtol,
        "atol": args.atol, "nmax": NMAX, "samples": args.samples, "budget_s": args.budget,
    }  # fmt: skip
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=BUILD, delete=False) as f:
        json.dump(cfg, f)
    res = subprocess.run(
        ["node", str(ROOT / "node/run-wasm.mjs"), f.name],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    Path(f.name).unlink()
    out = json.loads(res.stdout)
    ok = out["idid"] > 0
    order = data["order"]
    base |= {
        "family": "wasm", "setup": st.setup | out["setup"],
        "status": "ok" if ok else "solver_failed", "message": f"idid={out['idid']}",
        "samples_s": out["samples_s"], "batch": out["batch"], "n_steps": out["n_steps"],
        "rhs_ns": out["rhs_js_call_ns"], "peak_rss_kb": out["peak_rss_kb"],
    }  # fmt: skip
    if ok:
        base["err"] = traj_error(np.array(out["y_end"])[order], reference(bench, low))


def _run_julia(args: argparse.Namespace, bench: Bench, base: dict[str, Any]) -> None:
    model = bench.factory()
    t0 = time.perf_counter()
    low = lower(model)
    setup = {"lower_s": time.perf_counter() - t0}
    tag = f"{bench.name}-{args.strategy}-{args.rtol}-{os.getpid()}"
    src, inp = BUILD / f"{tag}.jl", BUILD / f"{tag}.txt"
    t0 = time.perf_counter()
    src.write_text(codegen_c.to_julia(low))
    setup["codegen_s"] = time.perf_counter() - t0
    y0 = low.y0 * bench.y0_scale
    rng = np.random.default_rng(0)
    scale = np.where(y0 > 0, y0, 1.0)
    rows = [_driver_input(low, bench)]
    for _ in range(GATE_STATES):
        y = scale * rng.uniform(0.5, 1.5, low.n)
        t = float(rng.uniform(0, bench.t_end))
        got = np.asarray(model(t, y), dtype=float)
        rows.append(" ".join(repr(float(v)) for v in (t, *y, *got)))
    inp.write_text("\n".join(rows))
    res = subprocess.run(
        [str(JULIA), "--project=" + str(ROOT / "julia"), "--startup-file=no", "--threads=1",
         str(ROOT / "julia/run.jl"), args.strategy.removeprefix("JL"), str(src), str(inp),
         str(bench.t_end), str(args.rtol), str(args.atol), str(args.samples),
         str(args.budget), str(NMAX), str(GATE_STATES)],
        check=False, capture_output=True, text=True,
        env=os.environ | {"JULIA_DEPOT_PATH": str(BUILD / "julia-depot")},
    )  # fmt: skip
    src.unlink()
    inp.unlink()
    if res.returncode != 0:
        base |= {"family": "julia", "status": "error", "message": res.stderr[:1500]}
        return
    out = json.loads(res.stdout.strip().splitlines()[-1])
    ok = out["ok"]
    base |= {"family": "julia", "setup": setup | out["setup"], "rhs_gate": out["rhs_gate"],
             "status": "ok" if ok else "solver_failed", "message": out["retcode"]}  # fmt: skip
    base |= {k: out[k] for k in ("samples_s", "batch", "n_steps", "nfev", "njev", "rhs_ns",
                                 "peak_rss_kb", "alloc_bytes", "gc_share")}  # fmt: skip
    if ok:
        base["err"] = traj_error(np.array(out["y_end"]), reference(bench, low))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("strategy")
    p.add_argument("model")
    p.add_argument("solver")
    p.add_argument("rtol", type=float)
    p.add_argument("atol", type=float)
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--budget", type=float, default=60.0)
    args = p.parse_args()
    bench = BENCHES[args.model]
    base: dict[str, Any] = {
        "strategy": args.strategy, "model": args.model, "solver": args.solver,
        "rtol": args.rtol, "atol": args.atol, "n_vars": None,
    }  # fmt: skip
    BUILD.mkdir(exist_ok=True)
    warnings.simplefilter("ignore")
    if args.strategy in {"C0", "C1", "C1inline", "C1O3"}:
        _run_driver(args, bench, base)
    elif args.strategy == "W2":
        _run_node(args, bench, base)
    elif args.strategy.startswith("JL"):
        _run_julia(args, bench, base)
    else:
        _run_python(args, bench, base)
    if base.get("status") == "ok" and base.get("err", 0) > TRAJ_GATE_TOL:
        base["status"] = "gate_failed_trajectory"
    gate = base.get("rhs_gate")
    if gate is not None and gate > RHS_GATE_TOL:
        base["status"] = "gate_failed_rhs"
    print(json.dumps(base, default=int))


if __name__ == "__main__":
    main()
