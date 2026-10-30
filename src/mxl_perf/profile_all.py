"""Run all profilers and distil them into `profiles/summary.json`.

`python -m mxl_perf.profile_all [--cpu N]`. Timing runs must not overlap with this.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from mxl_perf.bench import _driver_input, build_driver
from mxl_perf.hairer import BUILD, ROOT
from mxl_perf.lower import lower
from mxl_perf.models import BENCHES

PROFILES = ROOT / "profiles"
MODELS = ("zhu2009", "ebeling2026")
SOLVER = {"zhu2009": "lsoda", "ebeling2026": "radau"}
TARGETS = ("P0", "P1", "P2", "P3ctypes", "P3cffi", "N1", "N3")
SHARE_TARGETS = ("P0", "P1", "P2", "P3ctypes", "P3cffi")
TOL = ("1e-8", "1e-8")
STEP_LIMIT_S = 300
CAP = [
    "systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0",
    "-p", f"RuntimeMaxSec={STEP_LIMIT_S}",
]  # fmt: skip
DONE_SUFFIX = {
    "perf": ".perfmeta.json",
    "memray": ".memmeta.json",
    "tracemalloc": ".tracemalloc.json",
    "rhs_share": ".rhsshare.json",
    "cprofile": ".cprofile.txt",
}

CATEGORIES = (
    ("blas/lapack", re.compile(r"openblas|lapack|blas", re.IGNORECASE)),
    ("numpy", re.compile(r"^_multiarray|^_umath|numpy")),
    ("scipy", re.compile(r"scipy|^_lsoda|^_vode|^_decomp|^_flinalg|^_cython")),
    ("python interpreter", re.compile(r"^python|^libpython")),
    ("libc (malloc, memcpy)", re.compile(r"^libc[.-]")),
    ("libm", re.compile(r"^libm[.-]")),
    ("hairer solver", re.compile(r"libhairer")),
    ("ctypes/ffi", re.compile(r"_ctypes|libffi|_cffi")),
    ("model code", re.compile(r"-O2\.so|\[JIT\]|^perf-\d+\.map|^\[unknown\]|anon")),
    ("kernel", re.compile(r"kernel|vmlinux")),
)


def target(mode: str, strategy: str, model: str, cpu: int) -> Path:
    prefix = PROFILES / model / f"{strategy}"
    if prefix.with_suffix(DONE_SUFFIX[mode]).exists():
        return prefix
    cmd = [
        *CAP, "taskset", "-c", str(cpu), sys.executable,
        *(["-X", "perf"] if mode == "perf" else []),
        "-m", "mxl_perf.profile_target", mode, strategy, model, SOLVER[model], *TOL, str(prefix),
    ]  # fmt: skip
    subprocess.run(
        cmd,
        check=True,
        env=os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    return prefix


def parse_perf_stat(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in path.read_text().splitlines():
        parts = line.split(",")
        if (
            len(parts) < 3
            or line.startswith("#")
            or not parts[0].replace(".", "").isdigit()
        ):
            continue
        name = parts[2].removeprefix("cpu_core/").removesuffix(":u").removesuffix("/u")
        if "atom" in parts[2]:
            continue
        out[name] = float(parts[0])
    return out


def categorize(dso: str, symbol: str) -> str:
    if symbol.startswith("py::"):
        return "python code (trampolines)"
    for label, pattern in CATEGORIES:
        if pattern.search(dso):
            return label
    return f"other: {Path(dso).name}"


def parse_perf_report(data: Path) -> dict[str, Any]:
    text = subprocess.run(
        ["perf", "report", "-i", str(data), "--stdio", "--no-children", "-g", "none",
         "--percent-limit", "0.05", "--sort", "dso,symbol"],
        capture_output=True, text=True, check=True, timeout=STEP_LIMIT_S,
    ).stdout  # fmt: skip
    data.with_suffix(".report.txt").write_text(text)
    by_cat: dict[str, float] = {}
    top: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = re.match(r"\s*([\d.]+)%\s+(\S+)\s+\[(.)\]\s+(.*)", line)
        if not m:
            continue
        pct, dso, _, sym = float(m[1]), m[2], m[3], m[4].strip()
        cat = categorize(dso, sym)
        by_cat[cat] = by_cat.get(cat, 0.0) + pct
        if len(top) < 25:
            top.append({"pct": pct, "dso": Path(dso).name, "symbol": sym[:80]})
    return {
        "categories": dict(sorted(by_cat.items(), key=lambda kv: -kv[1])),
        "top": top,
    }


def memray_stats(path: Path) -> dict[str, Any]:
    out_json = path.with_suffix(".stats.json")
    memray = Path(sys.executable).parent / "memray"
    if not out_json.exists():
        subprocess.run([str(memray), "stats", "--json", "--force", "-o", str(out_json), str(path)],
                       check=True, capture_output=True, timeout=STEP_LIMIT_S)  # fmt: skip
    html = path.with_suffix(".flamegraph.html")
    if not html.exists():
        subprocess.run([str(memray), "flamegraph", "--force", "-o", str(html), str(path)],
                       check=True, capture_output=True, timeout=STEP_LIMIT_S)  # fmt: skip
    raw = json.loads(out_json.read_text())
    return {
        "total_allocations": raw["total_num_allocations"],
        "total_bytes": raw["total_bytes_allocated"],
        "peak_bytes": raw["metadata"]["peak_memory"],
        "top_by_count": [
            {"where": a["location"][:110], "count": a["count"]}
            for a in raw["top_allocations_by_count"][:12]
        ],
    }


def py_spy(strategy: str, model: str, cpu: int) -> None:
    svg = PROFILES / model / f"{strategy}.pyspy.svg"
    if svg.exists():
        return
    script = ROOT / "src/mxl_perf/profile_target.py"
    cmd = [
        *CAP, "taskset", "-c", str(cpu), "py-spy", "record", "--native", "-r", "500",
        "-o", str(svg), "--", sys.executable, str(script), "tracemalloc", strategy, model,
        SOLVER[model], *TOL, str(PROFILES / model / f"{strategy}.pyspy"),
    ]  # fmt: skip
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    # py-spy exits non-zero ("No child process") after writing the SVG, under taskset.
    if not svg.exists():
        (PROFILES / model / f"{strategy}.pyspy.err.txt").write_text(res.stderr[-2000:])


def c_memory(model: str, cpu: int) -> dict[str, Any]:
    bench = BENCHES[model]
    binary, _, low = build_driver(bench, "C1", "-O2 -g")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=BUILD, delete=False) as f:
        f.write(_driver_input(low, bench))
    args = [
        str(binary),
        {"radau": "radau5"}.get(SOLVER[model], SOLVER[model]),
        f.name,
        str(bench.t_end),
        "1e-8",
        "1e-8",
        "0",
        "0",
        "2000000",
    ]
    outdir = PROFILES / model
    outdir.mkdir(parents=True, exist_ok=True)

    dhat_out = outdir / "C1.dhat.json"
    dhat = subprocess.run(
        [*CAP, "taskset", "-c", str(cpu), "valgrind", "--tool=dhat", f"--dhat-out-file={dhat_out}", *args],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    m = re.search(r"Total:\s+([\d,]+) bytes in ([\d,]+) blocks", dhat.stderr)
    m_peak = re.search(r"At t-gmax:\s+([\d,]+) bytes", dhat.stderr)

    ht_file = outdir / "C1.heaptrack"
    # Without --record-only, heaptrack opens its GUI and blocks until the limit.
    subprocess.run(
        [*CAP, "heaptrack", "--record-only", "-o", str(ht_file), *args],
        capture_output=True,
        check=True,
        stdin=subprocess.DEVNULL,
    )
    ht_gz = next(outdir.glob("C1.heaptrack*"))
    ht = subprocess.run(
        ["heaptrack_print", str(ht_gz)],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    (outdir / "C1.heaptrack.txt").write_text(ht.stdout[-6000:])
    calls = re.search(r"calls to allocation functions: (\d+)", ht.stdout)
    Path(f.name).unlink()
    solves = 3  # two warm-ups and the counting run: `samples=0` runs no timed loop
    total_bytes = int(m[1].replace(",", "")) if m else None
    total_blocks = int(m[2].replace(",", "")) if m else None
    return {
        "solves": solves,
        "dhat_total_bytes": total_bytes,
        "dhat_total_blocks": total_blocks,
        "dhat_peak_bytes": int(m_peak[1].replace(",", "")) if m_peak else None,
        "heaptrack_allocation_calls": int(calls[1]) if calls else None,
    }


def profile_strategy(strategy: str, model: str, cpu: int) -> dict[str, Any]:
    row: dict[str, Any] = {}
    prefix = target("perf", strategy, model, cpu)
    row["perf_meta"] = json.loads(prefix.with_suffix(".perfmeta.json").read_text())
    row["perf_stat"] = parse_perf_stat(prefix.with_suffix(".perfstat.csv"))
    row["perf_report"] = parse_perf_report(prefix.with_suffix(".perf.data"))
    target("memray", strategy, model, cpu)
    mem_meta = json.loads(prefix.with_suffix(".memmeta.json").read_text())
    row["memray"] = memray_stats(prefix.with_suffix(".memray.bin")) | mem_meta
    target("tracemalloc", strategy, model, cpu)
    row["tracemalloc"] = json.loads(prefix.with_suffix(".tracemalloc.json").read_text())
    if strategy in SHARE_TARGETS:
        target("rhs_share", strategy, model, cpu)
        row["rhs_share"] = json.loads(prefix.with_suffix(".rhsshare.json").read_text())
    py_spy(strategy, model, cpu)
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", type=int, default=4)
    args = p.parse_args()
    path = PROFILES / "summary.json"
    summary: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    for model in MODELS:
        rows = summary.setdefault(model, {})
        lower(BENCHES[model].factory())
        for strategy in (*TARGETS, "C1"):
            if "status" not in rows.get(strategy, {"status": "todo"}):
                continue
            print(model, strategy, flush=True)
            try:
                if strategy == "C1":
                    target("cprofile", "P0", model, args.cpu)
                    rows[strategy] = {"c_memory": c_memory(model, args.cpu)}
                else:
                    rows[strategy] = profile_strategy(strategy, model, args.cpu)
            except (
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                OSError,
            ) as e:
                rows[strategy] = {"status": "failed", "error": str(e)[:300]}
            path.write_text(json.dumps(summary, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
