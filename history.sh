#!/usr/bin/env bash
# MxlPy over its releases: API surface of every tag, plus the perf suite per version
# (each version in its own uv venv under build/envs/, deps as of its release date).
# Usage: ./history.sh CPU [run.py flags]
#   ./history.sh 4                            every 5th release + HEAD (the default set)
#   ./history.sh 4 --versions new             releases newer than the last measured, + HEAD if moved
#   ./history.sh 4 --versions 0.42.0,0.43.0   bisect specific versions
#   ./history.sh 4 --backends scipy --sizes 10,100 --steps warm
# Pick a performance core whose hyperthread sibling is idle. Cases already in
# results/history/perf.jsonl for this host are skipped.
set -euo pipefail
cd "$(dirname "$0")"
CPU="${1:?usage: ./history.sh CPU [run.py flags]}"
shift
PY=.venv/bin/python # only needs numpy + scipy; MxlPy versions live in build/envs/
limit() { systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -p RuntimeMaxSec="$1" "${@:2}"; }
limit 600 "$PY" -m mxl_perf.history.api
limit 600 "$PY" -m mxl_perf.history.reference
limit 43200 "$PY" -m mxl_perf.history.run --cpu "$CPU" "$@"
"$PY" -m mxl_perf.history.dashboard
