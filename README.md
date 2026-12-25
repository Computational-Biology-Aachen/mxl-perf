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
- `src/mxl_perf/history/`: MxlPy across its releases (see below)

## Reproduce

Needs gcc, gfortran, node, perf, valgrind, heaptrack and py-spy.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"   # otherwise uv may sync a parent project's env
./reproduce.sh 4                             # argument: a performance core with an idle sibling
```

Each case and profiling step has a time and memory limit, and so does each stage. The timing stages resume from existing rows in `results/*/runs.jsonl`, and profiling resumes from `profiles/`.

To regenerate only the reports: `.venv/bin/python -m mxl_perf.report`.

The gradient and Jacobian stages (reports 10 and 11) need an MxlPy with the discrete adjoint (#256) and a matching mxlpy-native (ABI 5). `mxlpy-native` is installed editable from `../../pkg-py/mxlpy-native`, so check out matching branches of both before `uv sync`.

## MxlPy history

How MxlPy's performance and API surface changed from release to release. It's published at <https://cpbl.rwth-aachen.de/mxl-perf/>. Locally, open [reports/history.html](reports/history.html) in a browser; it is self-contained.

The `history` workflow rebuilds the page on every MxlPy release (MxlPy's `release.yml` sends a `repository_dispatch`), on manual dispatch, and on pushes that change `results/history/` or `src/mxl_perf/history/`. CI only recomputes the API surface. Timings depend on the machine, so they come from the committed `results/history/perf.jsonl`. After a release, run `./history.sh 4 --versions new` on the laptop and push the results.

```bash
./history.sh 4                           # every 5th release + HEAD
./history.sh 4 --versions new            # after a release: only the versions not measured yet
./history.sh 4 --versions 0.42.0,0.43.0  # bisect a jump
./history.sh 4 --backends scipy,native-llvm --sizes 10,100 --steps setup,warm
```

- **Versions** aren't checked out. Each gets a throwaway uv venv in `build/envs/<version>/`. Releases install `mxlpy[jax,native,sundials]==X` from PyPI, any other ref installs from `pkg-py/MxlPy` via `git+file://`. Both use `--exclude-newer` set to the release or commit date + 1 day, so the deps are the ones current back then. If an old release imports a module it only lists as an extra (v0.10 imports torch), `envs.py` installs that module and records it as a `repairs` entry.
- **Benchmark**: a synthetic Michaelis–Menten chain with N = 10/100/1000, built only with the API that has been stable since v0.1. rtol = atol = 1e-6 wherever a version accepts them (otherwise listed in `ignored_kwargs`). `err` is the max relative error of the end state against a SciPy Radau 1e-12 reference.
- **Steps**: `build` (model construction), `setup` (Simulator + first run, compiles included), `warm` (`clear_results()` + simulate), `extract` (`get_result()` → dataframes). Backends: default (the version's `DefaultIntegrator`; the only one the dashboard shows), scipy, diffrax, native-llvm, native-wasm, sundials (no Assimulo: conda only). The `default` rows with a `copied_from` field (up to 0.77.0, except 0.71–0.74, which were measured) are copies of the backend `DefaultIntegrator` resolved to in that version's env: scipy up to 0.65, sundials from 0.70. Whatever a version lacks becomes a `status: unavailable` row.
- **Worker**: `history/worker.py` runs inside the version's env, so it imports only the stdlib, numpy and that mxlpy. Each case runs in its own process, pinned to one core with time and memory limits. Rows include `host`, and the dashboard only compares rows from one host.
- **API surface**: `history/api.py` reads every tag statically with `git archive` + `ast` and writes `results/history/api.jsonl` and `api_symbols/<tag>.txt` (public names with signatures; the dashboard derives churn from them).
