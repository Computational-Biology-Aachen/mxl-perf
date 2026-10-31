"""Where `Simulator` time goes with MxlPy's Native integrator.

`python -m mxl_perf.native_overhead OUT.json`.
"""

from __future__ import annotations

import cProfile
import json
import pstats
import statistics
import sys
import time
from functools import partial

from mxl_perf.hairer import ROOT
from mxl_perf.models import BENCHES

REPEATS = 30
TOP = 8


def _stage_times(bench, native) -> dict[str, float]:  # noqa: ANN001
    from mxlpy import Simulator

    model = bench.factory()
    y0 = {k: v * bench.y0_scale for k, v in model.get_initial_conditions().items()}
    integrator = partial(native, backend="llvm")
    Simulator(model, y0=y0, integrator=integrator, test_run=False)
    build, simulate, results, table, plain, reused = [], [], [], [], [], []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        sim = Simulator(model, y0=y0, integrator=integrator, test_run=False)
        t1 = time.perf_counter()
        sim.simulate(bench.t_end)
        t2 = time.perf_counter()
        res = sim.get_result().value
        t3 = time.perf_counter()
        res.variables  # noqa: B018
        t3b = time.perf_counter()
        res = sim.get_result().value
        t3c = time.perf_counter()
        res.get_variables(
            include_derived_variables=False,
            include_surrogate_variables=False,
            include_readouts=False,
        )
        plain.append(time.perf_counter() - t3c)
        sim.clear_results()
        sim.simulate(bench.t_end)
        t5 = time.perf_counter()
        build.append(t1 - t0)
        simulate.append(t2 - t1)
        results.append(t3 - t2)
        table.append(t3b - t3)
        reused.append(t5 - t3b - plain[-1])
    integ = sim.integrator
    solve = []
    for _ in range(REPEATS):
        integ.reset()
        t0 = time.perf_counter()
        integ.integrate(t_end=bench.t_end)
        solve.append(time.perf_counter() - t0)
    med = statistics.median
    return {"build_s": med(build), "simulate_s": med(simulate), "get_result_s": med(results), "variables_s": med(table), "plain_variables_s": med(plain),
            "clear_and_simulate_s": med(reused), "integrator_only_s": med(solve)}  # fmt: skip


def _hot_spots(bench, native) -> list[dict[str, float | str]]:  # noqa: ANN001
    from mxlpy import Simulator

    model = bench.factory()
    y0 = {k: v * bench.y0_scale for k, v in model.get_initial_conditions().items()}
    integrator = partial(native, backend="llvm")
    Simulator(model, y0=y0, integrator=integrator, test_run=False)
    prof = cProfile.Profile()
    prof.enable()
    for _ in range(REPEATS):
        Simulator(model, y0=y0, integrator=integrator, test_run=False).simulate(
            bench.t_end
        ).get_result()
    prof.disable()
    stats = pstats.Stats(prof).stats  # type: ignore[attr-defined]
    rows = sorted(stats.items(), key=lambda kv: -kv[1][3])
    return [
        {
            "where": f"{k[0].rsplit('/', 1)[-1]}:{k[2]}",
            "cumulative_ms_per_run": v[3] / REPEATS * 1e3,
        }
        for k, v in rows[:40]
        if "mxlpy" in k[0] or "pandas/core/frame" in k[0]
    ][:TOP]


def main() -> None:
    from mxlpy import Native

    out = {}
    for name in ("zhu2009", "poolman2000", "ebeling2026"):
        bench = BENCHES[name]
        out[name] = _stage_times(bench, Native) | {"hot": _hot_spots(bench, Native)}
        print(
            name,
            {k: round(v * 1e3, 3) for k, v in out[name].items() if k != "hot"},
            flush=True,
        )
        for h in out[name]["hot"]:
            print("  ", h["where"], round(h["cumulative_ms_per_run"], 3), flush=True)
    (ROOT / sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
