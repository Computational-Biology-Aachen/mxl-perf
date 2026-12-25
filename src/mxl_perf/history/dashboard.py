"""results/history/*.jsonl -> reports/history.html, self-contained (data inlined,
no external requests), so it opens straight from the file system.

`python -m mxl_perf.history.dashboard`
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

from mxl_perf.history.envs import ROOT
from mxl_perf.history.worker import DEFAULT, MODEL

RESULTS = ROOT / "results/history"
OUT = ROOT / "reports/history.html"
REGRESSION = 1.15  # flag >15% slower (or faster) than the previous measured version


def _vkey(v: str) -> tuple[int, ...]:
    return (10**6,) if not v[0].isdigit() else tuple(int(p) for p in v.split("."))


def load(name: str) -> list[dict[str, Any]]:
    path = RESULTS / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def perf_rows() -> tuple[str | None, list[dict[str, Any]]]:
    rows = load("perf.jsonl")
    if not rows:
        return None, []
    host = Counter(r["host"] for r in rows).most_common(1)[0][0]
    last: dict[tuple, dict[str, Any]] = {}  # re-runs append; the newest row wins
    for r in rows:
        # the page follows the default integrator; other backends stay in perf.jsonl
        if r["host"] == host and r["backend"] in {DEFAULT, MODEL}:
            last[(r["version"], r["backend"], r["n"], r["step"])] = r
    keep = ("version", "sha", "date", "backend", "n", "step", "status", "median_s",
            "iqr_s", "err", "integrator", "ignored_kwargs", "repeats", "peak_rss_kb")  # fmt: skip
    out = []
    for r in last.values():
        row = {k: r.get(k) for k in keep}
        if r.get("message"):
            row["message"] = r["message"].strip().splitlines()[0][:200]
        row["numpy"] = (r.get("deps") or {}).get("numpy")
        out.append(row)
    return host, sorted(out, key=lambda r: (_vkey(r["version"]), r["backend"], r["n"]))


def changes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Steps >15% slower/faster than the previous measured version, IQRs apart."""
    series: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        if r["status"] == "ok":
            series.setdefault((r["backend"], r["n"], r["step"]), []).append(r)
    out = []
    for (backend, n, step), rs in series.items():
        for prev, cur in itertools.pairwise(rs):
            a, b = prev["median_s"], cur["median_s"]
            ratio = b / a
            iqr_a, iqr_b = prev["iqr_s"] or 0.0, cur["iqr_s"] or 0.0  # None: 1 sample
            lo_b, hi_b = b - iqr_b / 2, b + iqr_b / 2
            lo_a, hi_a = a - iqr_a / 2, a + iqr_a / 2
            apart = lo_b > hi_a or hi_b < lo_a
            if apart and (ratio > REGRESSION or ratio < 1 / REGRESSION):
                out.append({"backend": backend, "n": n, "step": step,
                            "integrators": [prev["integrator"], cur["integrator"]],
                            "from": prev["version"], "to": cur["version"],
                            "ratio": ratio, "before_s": a, "after_s": b})  # fmt: skip
    return sorted(out, key=lambda c: -abs(c["ratio"] - 1))


def api_rows() -> list[dict[str, Any]]:
    rows = sorted(load("api.jsonl"), key=lambda r: _vkey(r["version"]))
    prev: dict[str, str] | None = None
    for r in rows:
        path = RESULTS / "api_symbols" / f"{r['version']}.txt"
        lines = path.read_text().splitlines() if path.exists() else []
        cur = {s.split("(")[0]: s for s in lines}  # name -> name + signature
        if prev is None:
            r["added"] = r["removed"] = r["changed"] = 0
        else:
            r["added"] = len(cur.keys() - prev.keys())
            r["removed"] = len(prev.keys() - cur.keys())
            r["changed"] = sum(1 for k in cur.keys() & prev.keys() if cur[k] != prev[k])
        prev = cur
    return rows


def main() -> None:
    host, perf = perf_rows()
    data = {
        "host": host,
        "backends": [DEFAULT],
        "model": MODEL,
        "perf": perf,
        "changes": changes(perf),
        "api": api_rows(),
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    template = (Path(__file__).with_name("dashboard.html")).read_text()
    OUT.write_text(template.replace("/*DATA*/null", payload))
    print(OUT)


if __name__ == "__main__":
    main()
