"""Gradient methods: time, memory and accuracy of MxlPy's pullbacks.

`python -m mxl_perf.gradients OUT_DIR [--cpu N] [--quick]` runs every case in its own
process (time and memory limited, pinned to one core) and appends one JSON row per case
to `OUT_DIR/runs.jsonl`, resuming from rows already there.

A case is the gradient of `sum(w * y(t))` (random cotangents `w`, fixed seed, at 20 time
points over all variables) w.r.t. every parameter, with one of MxlPy's derivative
methods (`adjoint_sensitivities.time_course_pullback`):

- `discrete_adjoint`, Native: the solver's steps recorded, differentiated backwards in C
- `continuous_adjoint`, Native: adjoint ODE backwards, compiled
- `continuous_adjoint`, Sundials: the same in Python (sympy-generated products)
- `forward`, Sundials: forward sensitivity equations (n(1 + P) states)
- `finite_difference`, Native: central differences of whole simulations (2P + 1)

Times: `first` is the first pullback (code generation included), `forward` the warm
pullback (the solve, plus the tape or the sensitivities), `backward` the warm call of
the pullback with `w`. Memory: memray tracks every heap allocation (C included) of one
warm forward + backward, and reports its peak (`heap_peak`). The capture is aggregated,
as a full one of FD through Sundials on pfennig2024 grew to ~6 GB; it has no
allocation count (its `total_allocations` counts aggregated stacks) or total bytes.
`tape` is the bytes the discrete adjoint recorded. `rss` is the process's peak RSS,
which includes MxlPy, llvmlite and code generation. Errors: max |g - g_ref| / max |g_ref|
against a tight reference (`ref`).
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from mxl_perf.hairer import ROOT

FNS = ROOT / "build" / "gradients"
N_POINTS = 20

# name -> (derivative method, integrator, solver method)
METHODS: dict[str, tuple[str, str, str]] = {
    "discrete Radau": ("discrete_adjoint", "native", "Radau"),
    "discrete LSODA": ("discrete_adjoint", "native", "LSODA"),
    "discrete CVODE_BDF": ("discrete_adjoint", "native", "CVODE_BDF"),
    "continuous Native": ("continuous_adjoint", "native", "Radau"),
    "continuous Python": ("continuous_adjoint", "sundials", ""),
    "forward Sundials": ("forward", "sundials", ""),
    "FD Native": ("finite_difference", "native", "Radau"),
}

# Models from mxl-models: name -> (factory, t_end)
MODELS = {
    "matuszynska2019": ("get_matuszynska2019", 500.0),
    "pfennig2024": ("get_pfennig2024_synechocystis", 100.0),
    "ebeling2026": ("get_ebeling_2026", 500.0),
}


###############################################################################
# Problems
###############################################################################


def chain(n: int) -> Any:
    """n-state chain with a dense tanh layer: P = n + n^2 + n parameters (k, W, b).

    x_i' = sum_j W_ij tanh(x_j) / n + b_i + k_{i-1} x_{i-1} - k_i x_i. The rate
    functions are written to a module, as MxlPy reads their source.
    """
    from mxlpy import Model

    FNS.mkdir(parents=True, exist_ok=True)
    mod = FNS / f"chain_fns_{n}.py"
    if not mod.exists():
        xs = ", ".join(f"x{j}" for j in range(n))
        ws = ", ".join(f"w{j}" for j in range(n))
        body = " + ".join(f"w{j} * np.tanh(x{j})" for j in range(n))
        mod.write_text(
            "import numpy as np\n\n\ndef decay(x, k):\n    return k * x\n\n\n"
            f"def layer({xs}, {ws}, b):\n    return ({body}) / {n} + b\n"
        )
    if str(FNS) not in sys.path:
        sys.path.insert(0, str(FNS))
    fns = importlib.import_module(mod.stem)
    m = Model()
    rng = np.random.default_rng(n)
    m.add_parameters({f"k{i}": float(rng.uniform(0.5, 1.5)) for i in range(n)})
    m.add_parameters({f"b{i}": 0.1 for i in range(n)})
    m.add_parameters(
        {f"w{i}_{j}": float(rng.normal(0, 0.3)) for i in range(n) for j in range(n)}
    )
    m.add_variables({f"x{i}": 1.0 if i == 0 else 0.1 for i in range(n)})
    for i in range(n):
        args = [f"x{j}" for j in range(n)] + [f"w{i}_{j}" for j in range(n)] + [f"b{i}"]
        m.add_reaction(f"h{i}", fns.layer, args=args, stoichiometry={f"x{i}": 1})
        nxt = {f"x{i + 1}": 1} if i + 1 < n else {}
        m.add_reaction(
            f"v{i}",
            fns.decay,
            args=[f"x{i}", f"k{i}"],
            stoichiometry={f"x{i}": -1, **nxt},
        )
    return m


def problem(case: dict) -> tuple[Any, np.ndarray, list[str], Any]:
    """Model, time points, wrt and cotangents of a case."""
    import pandas as pd

    if case["problem"].startswith("chain"):
        model = chain(case["n"])
        t_end = case.get("t_end", 10.0)
    else:
        import mxlmodels

        factory, t_end = MODELS[case["problem"]]
        model = getattr(mxlmodels, factory)()
    times = np.linspace(t_end / N_POINTS, t_end, N_POINTS)
    wrt = model.get_parameter_names()
    cols = model.get_variable_names()
    w = pd.DataFrame(
        np.random.default_rng(0).normal(size=(len(times), len(cols))),
        index=times,
        columns=cols,
    )
    return model, times, wrt, w


def integrator(kind: str, solver: str, rtol: float) -> Any:
    from mxlpy.integrators import Native, Sundials

    if kind == "native":
        return partial(
            Native, rtol=rtol, atol=rtol * 1e-2, method=solver, backend="llvm"
        )
    return partial(Sundials, rtol=rtol, atol=rtol * 1e-2)


###############################################################################
# One case, in its own process
###############################################################################


def _tape_bytes(pullback: Any) -> tuple[float, int] | None:
    """Bytes and steps of a discrete adjoint's tape (held by the pullback's closure)."""
    fn = pullback._backward
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True):
        if name == "tape":
            steps, nbytes = cell.cell_contents._backend.steps(
                cell.cell_contents._handle
            )
            return nbytes, steps
    return None


def _timed(fn: Any, budget: float = 1.0, max_reps: int = 15) -> float:
    ts: list[float] = []
    start = time.perf_counter()
    while len(ts) < 3 or (len(ts) < max_reps and time.perf_counter() - start < budget):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run_case(case: dict, out_dir: Path) -> dict:
    import memray
    from mxlpy import adjoint_sensitivities as adj

    warnings.filterwarnings("ignore")
    model, times, wrt, w = problem(case)
    row: dict[str, Any] = {**case, "n_y": len(w.columns), "n_par": len(wrt)}
    rss0 = _rss_mb()

    if case["method"] == "reference":
        g = reference(model, wrt, w, case)
        np.save(out_dir / f"ref_{key(case, ref=True)}.npy", g)
        return row | {
            "rss": _rss_mb(),
            "status": "ok",
            "ref_method": case["ref_method"],
        }

    deriv, kind, solver = METHODS[case["method"]]
    integ = integrator(kind, solver, case["rtol"])
    cols = list(w.columns)

    def pullback() -> Any:
        return adj.time_course_pullback(
            model, times, wrt, columns=cols, integrator=integ, method=deriv
        ).unwrap_or_err()

    t0 = time.perf_counter()
    pb = pullback()
    g = pb(w).unwrap_or_err().gradient.to_numpy()
    row["first"] = time.perf_counter() - t0
    row["rss_import_codegen"] = _rss_mb() - rss0

    if (tape := _tape_bytes(pb)) is not None:
        row["tape"], row["steps"] = tape
    del pb

    row["forward"] = _timed(pullback)
    warm = pullback()
    row["backward"] = _timed(lambda: warm(w).unwrap_or_err())
    warm = None  # the memray case below records its own tape

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.bin"
        with memray.Tracker(
            path,
            trace_python_allocators=True,
            file_format=memray.FileFormat.AGGREGATED_ALLOCATIONS,
        ):
            pb = pullback()
            pb(w).unwrap_or_err()
            del pb
        row["heap_peak"] = memray.FileReader(path).metadata.peak_memory

    ref_path = out_dir / f"ref_{key(case, ref=True)}.npy"
    if ref_path.exists():
        ref = np.load(ref_path)
        row["err"] = float(np.abs(g - ref).max() / np.abs(ref).max())
    row["rss"] = _rss_mb()
    row["status"] = "ok"
    return row


def reference(model: Any, wrt: list[str], w: Any, case: dict) -> Any:
    """Forward sensitivities at 1e-12 where affordable, else the discrete adjoint at 1e-12.

    Forward sensitivities silently fall back to finite differences when the model
    can't be differentiated symbolically (pfennig2024); that isn't a reference, so
    such models use the discrete adjoint too. The fallback is caught by its log
    message, which aborts the forward run before any finite differences. (Models
    `forward_sensitivities` declines up front, e.g. with events, fall back without a
    log; none of the benchmark models has them.)
    """
    from mxlpy import adjoint_sensitivities as adj
    from mxlpy.integrators import Native, Sundials

    if len(w.columns) * len(wrt) <= 3000:
        log = logging.getLogger("mxlpy.forward_sensitivities._core")
        abort = _AbortOnFallback()
        log.addHandler(abort)
        try:
            res = adj.time_course(
                model,
                w,
                wrt,
                method="forward",
                integrator=partial(Sundials, rtol=1e-12, atol=1e-14),
            )
            case["ref_method"] = "forward"
            return res.unwrap_or_err().gradient.to_numpy()
        except _FellBackError:
            pass
        finally:
            log.removeHandler(abort)
    case["ref_method"] = "discrete_adjoint"
    integ = partial(
        Native, rtol=1e-12, atol=1e-14, backend="llvm", max_tape_bytes=2**33
    )
    res = adj.time_course(model, w, wrt, method="discrete_adjoint", integrator=integ)
    return res.unwrap_or_err().gradient.to_numpy()


class _FellBackError(Exception):
    """Forward sensitivities were about to fall back to finite differences."""


class _AbortOnFallback(logging.Handler):
    """Raises `_FellBackError` when forward sensitivities log their fallback.

    `Logger.callHandlers` doesn't catch exceptions from `emit`, so this aborts the
    run at the log call, before any finite differences.
    """

    def __init__(self) -> None:
        super().__init__(logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        if "finite-difference sensitivities" in record.getMessage():
            raise _FellBackError(record.getMessage())


###############################################################################
# Case list and driver
###############################################################################


def key(case: dict, *, ref: bool = False) -> str:
    fields = ["problem", "n", "t_end"] if ref else sorted(case)
    return "_".join(f"{case.get(f)}" for f in fields if case.get(f) is not None)


def cases(*, quick: bool) -> list[dict]:
    out: list[dict] = []

    def add(base: dict, methods: list[str], rtols: tuple[float, ...]) -> None:
        out.append({**base, "method": "reference"})
        out.extend({**base, "method": m, "rtol": r} for r in rtols for m in methods)

    chain_methods = list(METHODS)
    for n in (3,) if quick else (3, 10, 30):
        methods = [
            m
            for m in chain_methods
            if not (m == "forward Sundials" and n * (2 * n + n * n) > 3000)
        ]
        add({"problem": "chain", "n": n}, methods, (1e-4,) if quick else (1e-4, 1e-8))
    if quick:
        return out
    # Tape growth with the step count: longer horizons, same 20 data points.
    for t_end in (100.0, 1000.0):
        add(
            {"problem": "chain", "n": 10, "t_end": t_end},
            ["discrete Radau", "continuous Native", "FD Native", "forward Sundials"],
            (1e-8,),
        )
    model_methods = [
        "discrete Radau",
        "continuous Native",
        "continuous Python",
        "forward Sundials",
        "FD Native",
    ]
    for name in MODELS:
        add({"problem": name}, model_methods, (1e-6,))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--cpu", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--memory", default="6G")
    ap.add_argument("--case")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.case:
        row = run_case(json.loads(args.case), args.out)
        print("ROW " + json.dumps(row), flush=True)
        return

    runs = args.out / "runs.jsonl"
    done = set()
    if runs.exists():
        done = {key(json.loads(line)["case"]) for line in runs.read_text().splitlines()}
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for case in cases(quick=args.quick):
        if key(case) in done:
            continue
        if (
            case["method"] != "reference"
            and not (args.out / f"ref_{key(case, ref=True)}.npy").exists()
        ):
            print(f"no reference for {case}, error column will be missing", flush=True)
        cmd = [
            "systemd-run", "--user", "--scope", "-q",
            "-p", f"MemoryMax={args.memory}", "-p", "MemorySwapMax=0",
            "-p", f"RuntimeMaxSec={args.timeout}",
            "taskset", "-c", str(args.cpu),
            sys.executable, "-W", "ignore", "-m", "mxl_perf.gradients", str(args.out),
            "--case", json.dumps(case),
        ]  # fmt: skip
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        rows = [ln[4:] for ln in proc.stdout.splitlines() if ln.startswith("ROW ")]
        if rows:
            row = json.loads(rows[-1])
        else:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            status = "timeout/oom" if proc.returncode in (-9, 137, 143) else "failed"
            row = {**case, "status": status, "returncode": proc.returncode,
                   "error": " | ".join(tail), "wall": time.perf_counter() - t0}  # fmt: skip
        with runs.open("a") as f:
            f.write(json.dumps({"case": case, **row}) + "\n")
        print(
            f"{case['problem']:16s} n={case.get('n', '-')!s:3s} "
            f"{case['method']:20s} rtol={case.get('rtol', '-')!s:6s} {row['status']}"
            + (
                f"  fwd {row['forward'] * 1e3:8.2f} ms  bwd {row['backward'] * 1e3:8.2f} ms"
                f"  heap {row['heap_peak'] / 2**20:7.2f} MiB  err {row.get('err', float('nan')):.1e}"
                if "forward" in row
                else ""
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
