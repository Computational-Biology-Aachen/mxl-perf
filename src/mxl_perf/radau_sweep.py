"""Rank RADAU5 settings by time against Julia's RadauIIA5 at equal error.

`python -m mxl_perf.radau_sweep RUN_DIR key=value,key=value ...`; `default` is Hairer's defaults.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np

from mxl_perf.radau_lab import STIFF, build, run

TOLS = (1e-4, 1e-6, 1e-8, 1e-10)


def julia_points(run_dir: str, model: str) -> list[tuple[float, float, float]]:
    out = []
    for line in (Path(run_dir) / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if (
            r["strategy"] == "JLRadauIIA5"
            and r["model"] == model
            and r["rtol"] == r["atol"]
        ):
            out.append((r["rtol"], r["err"], statistics.median(r["samples_s"])))
    return sorted(out)


def main() -> None:
    run_dir = sys.argv[1]
    built = {m: build(m) for m in STIFF}
    jl = {m: julia_points(run_dir, m) for m in STIFF}
    for arg in sys.argv[2:]:
        params = [] if arg == "default" else arg.split(",")
        parts, at_tol = [], []
        for m in STIFF:
            res = {t: run(m, t, params, *built[m]) for t in TOLS}
            pts = sorted(
                (np.log10(r["err"]), np.log10(r["median_s"])) for r in res.values()
            )
            for tol, err, secs in jl[m]:
                if (
                    tol in {1e-6, 1e-8, 1e-10}
                    and pts[0][0] <= np.log10(err) <= pts[-1][0]
                ):
                    t = 10 ** np.interp(
                        np.log10(err), [p[0] for p in pts], [p[1] for p in pts]
                    )
                    parts.append(float(t / secs))
                at_tol.append(res[tol]["median_s"] / secs) if tol != 1e-4 else None
        print(
            f"{arg:44} equal-error C/Julia geo {np.exp(np.mean(np.log(parts))):.2f} worst {max(parts):.2f}"
            f" | same-tol geo {np.exp(np.mean(np.log(at_tol))):.2f} worst {max(at_tol):.2f}"
            f" | {' '.join(f'{p:.2f}' for p in parts)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
