"""Try RADAU5 tuning parameters on the stiff models: `python -m mxl_perf.radau_lab [key=value ...]`."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from mxl_perf import codegen_c
from mxl_perf.bench import _driver_input, reference, traj_error
from mxl_perf.hairer import BUILD, ROOT
from mxl_perf.lower import lower
from mxl_perf.models import BENCHES

SRC_C = ROOT.parents[1] / "pkg-js/mxlweb-core/src-c"
SOURCES = ("radau5.c", "dc_decsol.c", "decsol.c", "libf2c_stubs.c")
STIFF = ("poolman2000", "matuszynska2019", "ebeling2026")


def build(name: str) -> tuple[str, str]:
    bench = BENCHES[name]
    low = lower(bench.factory())
    model, binary, inp = (
        BUILD / f"lab-{name}.c",
        BUILD / f"lab-{name}",
        BUILD / f"lab-{name}.txt",
    )
    model.write_text(codegen_c.to_c(low))
    inp.write_text(_driver_input(low, bench))
    subprocess.run(
        ["gcc", "-std=gnu17", "-g", "-w", *os.environ.get("LAB_OPT", "-O2").split(), f"-I{SRC_C}", str(ROOT / "c/radau_lab.c"), str(model),
         *[str(SRC_C / s) for s in SOURCES], "-o", str(binary), "-lm"],
        check=True,
    )  # fmt: skip
    return str(binary), str(inp)


def run(name: str, tol: float, params: list[str], binary: str, inp: str) -> dict:
    bench = BENCHES[name]
    res = subprocess.run(
        ["taskset", "-c", "4", binary, inp, str(bench.t_end), str(tol), str(tol), "20", "2", *params],
        check=True, capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    out = json.loads(res.stdout)
    out["err"] = traj_error(
        np.array(out.pop("y_end")), reference(bench, lower(bench.factory()))
    )
    return out


def main() -> None:
    sets = [a.split(",") if a != "default" else [] for a in sys.argv[1:]] or [[]]
    built = {m: build(m) for m in STIFF}
    for params in sets:
        print("##", " ".join(params) or "default")
        for m in STIFF:
            for tol in (1e-6, 1e-8, 1e-10):
                r = run(m, tol, params, *built[m])
                print(
                    f"{m:16} {tol:g} {r['median_s'] * 1e3:9.3f} ms err {r['err']:.1e} nfcn {r['nfcn']:6} "
                    f"njac {r['njac']:4} acc {r['naccpt']:4} rej {r['nrejct']:3} ndec {r['ndec']:4} nsol {r['nsol']:5} idid {r['idid']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
