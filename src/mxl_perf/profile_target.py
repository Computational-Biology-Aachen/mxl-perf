"""One profiled workload. Setup happens first; only the solve loop is measured.

`python -m mxl_perf.profile_target MODE STRATEGY MODEL SOLVER RTOL ATOL OUT_PREFIX`

Modes: perf (attach `perf stat` and `perf record` to this process around the loop),
memray, tracemalloc, cprofile, rhs_share.
"""

from __future__ import annotations

import cProfile
import json
import os
import pstats
import signal
import subprocess
import sys
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mxl_perf.lower import lower
from mxl_perf.models import BENCHES
from mxl_perf.strategies import REGISTRY

if TYPE_CHECKING:
    from mxl_perf.strategies import Strategy

PERF_LOOP_SECONDS = 4.0
PERF_EVENTS = "cycles:u,instructions:u,cache-misses:u,cache-references:u,branch-misses:u,branches:u"


def _loop(st: Strategy, seconds: float) -> int:
    runs = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        st.run()
        runs += 1
    return runs


def _attach(cmd: list[str]) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE)
    time.sleep(0.4)
    return proc


def mode_perf(st: Strategy, prefix: Path) -> None:
    pid = str(os.getpid())
    stat_file = prefix.with_suffix(".perfstat.csv")
    stat = _attach(
        ["perf", "stat", "-x,", "-o", str(stat_file), "-e", PERF_EVENTS, "-p", pid]
    )
    runs = _loop(st, PERF_LOOP_SECONDS)
    stat.send_signal(signal.SIGINT)
    stat.wait()

    data = prefix.with_suffix(".perf.data")
    rec = _attach(
        ["perf", "record", "-q", "-F", "4000", "-g", "-o", str(data), "-p", pid]
    )
    runs_rec = _loop(st, PERF_LOOP_SECONDS)
    rec.send_signal(signal.SIGINT)
    rec.wait()
    prefix.with_suffix(".perfmeta.json").write_text(
        json.dumps({"runs_stat": runs, "runs_record": runs_rec, "nfev": _nfev(st)})
    )


def _nfev(st: Strategy) -> int | None:
    if hasattr(st, "count_nfev"):
        return st.count_nfev()
    return st.run().nfev


def mode_memray(st: Strategy, prefix: Path) -> None:
    import memray

    out = prefix.with_suffix(".memray.bin")
    out.unlink(missing_ok=True)
    nfev = _nfev(st)
    st.run()
    with memray.Tracker(out, native_traces=True, trace_python_allocators=True):
        st.run()
    prefix.with_suffix(".memmeta.json").write_text(json.dumps({"nfev": nfev}))


def mode_tracemalloc(st: Strategy, prefix: Path) -> None:
    st.run()
    tracemalloc.start(1)
    result = st.run()
    current, peak = tracemalloc.get_traced_memory()
    snap = tracemalloc.take_snapshot()
    tracemalloc.stop()
    top = [
        {"where": str(s.traceback), "kb": s.size / 1024, "count": s.count}
        for s in snap.statistics("lineno")[:25]
    ]
    _ = result
    prefix.with_suffix(".tracemalloc.json").write_text(
        json.dumps(
            {
                "retained_kb": current / 1024,
                "peak_kb": peak / 1024,
                "top_retained": top,
            },
            indent=2,
        )
    )


def mode_cprofile(st: Strategy, prefix: Path) -> None:
    st.run()
    prof = cProfile.Profile()
    prof.enable()
    st.run()
    prof.disable()
    out = prefix.with_suffix(".cprofile.txt")
    with out.open("w") as f:
        stats = pstats.Stats(prof, stream=f)
        stats.strip_dirs().sort_stats("tottime").print_stats(30)


def mode_rhs_share(st: Strategy, prefix: Path) -> None:
    """Directly time the callback, as an independent check on the decomposition."""
    inner = st.fun
    clock = time.perf_counter
    spent = 0.0
    calls = 0

    def timed(t: float, y: Any) -> Any:
        nonlocal spent, calls
        t0 = clock()
        out = inner(t, y)
        spent += clock() - t0
        calls += 1
        return out

    def empty_timed() -> None:
        t0 = clock()
        spent_local = clock() - t0
        _ = spent_local

    t0 = clock()
    for _ in range(100000):
        empty_timed()
    timer_cost = (clock() - t0) / 100000

    st.fun = timed
    runs = 0
    started = clock()
    while clock() - started < 2.0:
        st.run()
        runs += 1
    total = clock() - started
    prefix.with_suffix(".rhsshare.json").write_text(
        json.dumps(
            {
                "total_per_sim_s": total / runs,
                "inside_callback_per_sim_s": spent / runs,
                "nfev_per_sim": calls / runs,
                "timer_cost_s": timer_cost,
            }
        )
    )


MODES = {
    "perf": mode_perf,
    "memray": mode_memray,
    "tracemalloc": mode_tracemalloc,
    "cprofile": mode_cprofile,
    "rhs_share": mode_rhs_share,
}


def main() -> None:
    mode, strategy, model_name, solver, rtol, atol, prefix = sys.argv[1:8]
    warnings.simplefilter("ignore")
    bench = BENCHES[model_name]
    model = bench.factory()
    st = REGISTRY[strategy](
        bench, model, lower(model), solver, float(rtol), float(atol)
    )
    st.prepare()
    st.run()
    out = Path(prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    MODES[mode](st, out)


if __name__ == "__main__":
    main()
