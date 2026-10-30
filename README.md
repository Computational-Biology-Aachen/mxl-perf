# mxl-perf

How much faster can lowerable MxlPy models integrate, measured against mxlweb-core's C integrators? Start with [reports/REPORT.md](reports/REPORT.md).

## Layout

- `src/mxl_perf/`: strategies, code generators, timing matrix, profilers and the report generator
- `c/`: native Hairer and LSODA builds, timing driver and hand-written models
- `node/`: runner for the WASM pipeline used by the websites
- `julia/`: runner for the Julia comparison, with pinned packages (installed into `build/`, so `~/.julia` is untouched)
- `results/`: raw timings, one JSON row per case
- `profiles/`: flamegraphs and profiler summaries (raw `.bin` and `perf.data` are gitignored)
- `reports/`: generated, don't edit by hand

## Reproduce

Needs gcc, gfortran, node, perf, valgrind, heaptrack and py-spy.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"   # otherwise uv may sync a parent project's env
./reproduce.sh 4                             # argument: a performance core with an idle sibling
```

Each case and profiling step has a time and memory limit, and so does each stage. The timing stages resume from existing rows in `results/*/runs.jsonl`, and profiling resumes from `profiles/`.

To regenerate only the reports: `.venv/bin/python -m mxl_perf.report`.
