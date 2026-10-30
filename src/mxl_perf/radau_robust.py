"""Check tuned RADAU5 against Hairer's defaults on every lowerable mxl-models model.

`python -m mxl_perf.radau_robust OUT.json`. Writes one row per model and setting.
"""

from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys

import mxlmodels
import numpy as np

from mxl_perf import codegen_c
from mxl_perf.bench import _driver_input, traj_error
from mxl_perf.hairer import BUILD, ROOT
from mxl_perf.lower import lower
from mxl_perf.models import Bench
from mxl_perf.radau_lab import SOURCES, SRC_C

T_END = 500.0
HAIRER = ["hess=0", "thet=0.001"]
CASE_TIMEOUT_S = 20


def main() -> None:
    settings = {"hairer": HAIRER} | {a: a.split(",") for a in sys.argv[2:]}
    rows = []
    for name, fn in inspect.getmembers(mxlmodels, inspect.isfunction):
        if not name.startswith("get_") or any(
            p.default is p.empty for p in inspect.signature(fn).parameters.values()
        ):
            continue
        tag = name.removeprefix("get_")
        row: dict = {"model": tag}
        rows.append(row)
        try:
            low = lower(fn())
            bench = Bench(tag, fn, T_END, "robust", False)
            src, binary, inp = (
                BUILD / f"rb-{tag}.c",
                BUILD / f"rb-{tag}",
                BUILD / f"rb-{tag}.txt",
            )
            src.write_text(codegen_c.to_c(low))
            inp.write_text(_driver_input(low, bench))
            subprocess.run(
                ["gcc", "-std=gnu17", "-w", "-O2", f"-I{SRC_C}", str(ROOT / "c/radau_lab.c"), str(src),
                 *[str(SRC_C / s) for s in SOURCES], "-o", str(binary), "-lm"],
                check=True, capture_output=True, timeout=60,
            )  # fmt: skip
        except Exception as e:  # noqa: BLE001
            row["status"] = f"not lowerable: {type(e).__name__}"
            continue
        row["n"] = low.n

        def go(tol: float, params: list[str]) -> dict:
            res = subprocess.run(
                ["taskset", "-c", "4", str(binary), str(inp), str(T_END), str(tol), str(tol), "5", "0.3", *params],
                check=True, capture_output=True, text=True, timeout=CASE_TIMEOUT_S,
            )  # fmt: skip
            return json.loads(re.sub(r"-?(nan|inf)", "1e308", res.stdout))

        try:
            ref = np.array(go(1e-13, HAIRER)["y_end"])
        except (subprocess.SubprocessError, ValueError) as e:
            row["status"] = f"no reference: {type(e).__name__}"
            continue
        row["status"] = "ok"
        for label, params in settings.items():
            for tol in (1e-6, 1e-8):
                try:
                    r = go(tol, params)
                    row[f"{label}|{tol:g}"] = {"idid": r["idid"], "s": r["median_s"], "nfev": r["nfcn"] + r["njac"] * low.n,
                                               "err": traj_error(np.array(r["y_end"]), ref)}  # fmt: skip
                except (subprocess.SubprocessError, ValueError) as e:
                    row[f"{label}|{tol:g}"] = {"idid": None, "error": type(e).__name__}
        (ROOT / sys.argv[1]).write_text(json.dumps(rows, indent=1))
    for label in settings:
        for tol in ("1e-06", "1e-08"):
            times, errs, fails = [], [], []
            for r in rows:
                a, b = r.get(f"hairer|{tol}"), r.get(f"{label}|{tol}")
                if not a or not b or a.get("idid") != 1:
                    continue
                if b.get("idid") != 1 or not np.isfinite(b["err"]) or b["err"] > 1e100:
                    fails.append(r["model"])
                    continue
                times.append(b["s"] / a["s"])
                errs.append(
                    (max(b["err"], 1e-13) / max(a["err"], 1e-13), r["model"], b["err"])
                )
            errs.sort(key=lambda e: e[0])
            top = " ".join(f"{m}:{e:.0e}" for _, m, e in errs[-3:])
            print(f"{label:40} {tol} time geo {np.exp(np.mean(np.log(times))):.2f} worst {max(times):.2f}"
                  f" | err ratio geo {np.exp(np.mean([np.log(e[0]) for e in errs])):.2f} worst {errs[-1][0]:.0f} [{top}] fails {fails}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
