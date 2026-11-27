#!/usr/bin/env bash
# Full measurement sequence, serial so nothing disturbs the timings.
# Each case and profiling step has its own time and memory limit, as does each stage here.
# Usage: ./reproduce.sh [cpu]   Pick a performance core whose hyperthread sibling is idle.
set -euo pipefail
cd "$(dirname "$0")"
CPU="${1:-4}"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync -q
(cd node && npm ci --silent)
make -s -C c wasm-math
J=build/julia/julia-1.13.3
if [ ! -x "$J/bin/julia" ]; then
  mkdir -p build/julia
  curl -fsSL https://julialang-s3.julialang.org/bin/linux/x64/1.13/julia-1.13.3-linux-x86_64.tar.gz | tar xz -C build/julia
fi
JULIA_DEPOT_PATH="$PWD/build/julia-depot" "$J/bin/julia" --project=julia -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
PY=.venv/bin/python
limit() { systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -p RuntimeMaxSec="$1" "${@:2}"; }
limit 1200 "$PY" -m mxl_perf.profile_all --cpu "$CPU"
limit 300 taskset -c "$CPU" "$PY" -m mxl_perf.boundary results/boundary.json
limit 2700 "$PY" -m mxl_perf.matrix results/policy1 --policy --cpu "$CPU" --budget 8 --timeout 300
limit 1800 "$PY" -m mxl_perf.matrix results/policy2 --policy --cpu "$CPU" --budget 3 --timeout 300
limit 1200 "$PY" -m mxl_perf.matrix results/tuned1 --tuned --cpu "$CPU" --budget 8 --timeout 200
limit 900 "$PY" -m mxl_perf.matrix results/tuned2 --tuned --cpu "$CPU" --budget 3 --timeout 200
# Needs pkg-py/MxlPy on a branch with the Native integrator.
limit 900 "$PY" -m mxl_perf.matrix results/native3 --native --cpu "$CPU" --budget 8 --timeout 120
limit 600 "$PY" -m mxl_perf.matrix results/native4 --native --cpu "$CPU" --budget 3 --timeout 120
limit 200 taskset -c "$CPU" "$PY" -W ignore -m mxl_perf.native_overhead results/native_overhead.json
# Radau loop x model language: scipy or native loop, Python or compiled model.
limit 2400 "$PY" -m mxl_perf.matrix results/pyrhs1 --pyrhs --cpu "$CPU" --budget 8 --timeout 300
limit 1800 "$PY" -m mxl_perf.matrix results/pyrhs2 --pyrhs --cpu "$CPU" --budget 3 --timeout 300
limit 600 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c "$CPU" "$PY" -m mxl_perf.radau_pyrhs results/radau_pyrhs.json
# Gradients (#256) and analytic Jacobians: need MxlPy and mxlpy-native with ABI 5 (discrete adjoint).
limit 7200 "$PY" -m mxl_perf.gradients results/gradients --cpu "$CPU" --timeout 900 --memory 6G
limit 1800 taskset -c "$CPU" "$PY" -m mxl_perf.jac_native results/jac_native.json --cpu "$CPU"
limit 1800 taskset -c "$CPU" "$PY" -m mxl_perf.jac_native results/jac_native.json --simulator
limit 3600 "$PY" -m mxl_perf.fit_backends results/fit_backends.jsonl --cpu "$CPU" --timeout 1500
"$PY" -m mxl_perf.report
