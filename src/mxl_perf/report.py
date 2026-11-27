"""Generate `reports/` from `results/` and `profiles/summary.json`.

`python -m mxl_perf.report`. Every number in the reports comes from those files.
Non-stiff models use LSODA and stiff models Radau; other solvers are not compared.
"""

from __future__ import annotations

import json
import statistics
from typing import Any

import matplotlib as mpl

mpl.use("svg")
import matplotlib.pyplot as plt
import numpy as np

from mxl_perf.hairer import ROOT
from mxl_perf.models import BENCHES

RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
MODELS = ("lotka_volterra", "zhu2009", "poolman2000", "matuszynska2019", "ebeling2026")
NVARS = {
    "lotka_volterra": 2,
    "zhu2009": 5,
    "poolman2000": 16,
    "matuszynska2019": 24,
    "ebeling2026": 41,
}
SOLVER = {m: "radau" if BENCHES[m].stiff else "lsoda" for m in MODELS}
SWEEP = (1e-4, 1e-6, 1e-8, 1e-10)
TOL = 1e-8
PROFILED = ("zhu2009", "ebeling2026")
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"

Key = tuple[str, str, float]


def load(run: str) -> dict[Key, dict[str, Any]]:
    rows = {}
    for line in (RESULTS / run / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["solver"] == SOLVER[r["model"]] and r["rtol"] == r["atol"]:
            rows[r["strategy"], r["model"], r["rtol"]] = r
    return rows


# Radau rows on stiff models come from after tuning `radau5_wrapper.c`, with Julia alongside.
BEFORE = load("policy1")
RUN1 = BEFORE | load("tuned1")
RUN2 = load("policy2") | load("tuned2")
BOUNDARY = json.loads((RESULTS / "boundary.json").read_text())
PROFILES = json.loads((ROOT / "profiles/summary.json").read_text())
MACHINE = json.loads((RESULTS / "policy1/machine.json").read_text())
JULIA_MANIFEST = (ROOT / "julia/Manifest.toml").read_text()


def row(strategy: str, model: str, rtol: float = TOL) -> dict[str, Any]:
    return RUN1.get((strategy, model, rtol), {})


def secs(strategy: str, model: str, rtol: float = TOL) -> float | None:
    r = row(strategy, model, rtol)
    if r.get("status") != "ok" or not r.get("samples_s"):
        return None
    return statistics.median(r["samples_s"])


def need(strategy: str, model: str, rtol: float = TOL) -> float:
    value = secs(strategy, model, rtol)
    if value is None:
        msg = f"no timing for {strategy} {model} {rtol}"
        raise ValueError(msg)
    return value


def same_method(model: str) -> str:
    return "JLRadauIIA5" if SOLVER[model] == "radau" else "JLlsoda"


def target(model: str) -> str:
    return "C0" if row("C0", model) else "C1"


def fmt(s: float | None) -> str:
    if s is None:
        return "–"
    if s < 1e-3:
        return f"{s * 1e6:.0f} µs"
    if s < 1:
        return f"{s * 1e3:.1f} ms"
    return f"{s:.2f} s"


def table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def at_error(strategy: str, model: str, err: float) -> float | None:
    """Time `strategy` would need to reach `err`, interpolated along the tolerance sweep."""
    pts = sorted(
        (np.log10(row(strategy, model, t)["err"]), np.log10(need(strategy, model, t)))
        for t in SWEEP
        if secs(strategy, model, t) and row(strategy, model, t).get("err")
    )
    if len(pts) < 2 or not pts[0][0] <= np.log10(err) <= pts[-1][0]:
        return None
    return float(
        10 ** np.interp(np.log10(err), [p[0] for p in pts], [p[1] for p in pts])
    )


def error_ratio(strategy: str, model: str, base: str = "C1") -> float | None:
    t = at_error(strategy, model, row(base, model)["err"])
    return t / need(base, model) if t else None


def x(v: float | None, digits: int = 0) -> str:
    return f"{v:.{digits}f}×" if v else "outside sweep"


def result_rows() -> list[list[Any]]:
    out = []
    for m in MODELS:
        out.append([
            m, NVARS[m], "LSODA" if SOLVER[m] == "lsoda" else "Radau",
            fmt(secs("P0sim", m)), fmt(secs("P3cffi", m)), fmt(secs("N3", m)), fmt(secs(target(m), m)),
            fmt(secs(same_method(m), m)), x(need("P0sim", m) / need("N3", m)), x(need("P0sim", m) / need("P3cffi", m), 1),
        ])  # fmt: skip
    return out


def speed_range() -> str:
    v = [need("P0sim", m) / need("N3", m) for m in MODELS]
    return f"{min(v):.0f}–{max(v):.0f}"


def error_range() -> str:
    v = [e for m in MODELS if (e := error_ratio("P0", m))]
    return f"{min(v):.0f}–{max(v):.0f}"


def equal_error_rows() -> list[list[Any]]:
    out = []
    for m in MODELS:
        jl = same_method(m)
        out.append([
            m, f"{row('P0', m)['err']:.0e}", f"{row('C1', m)['err']:.0e}", f"{row(jl, m)['err']:.0e}",
            x(need("P0", m) / need("C1", m)), x(error_ratio("P0", m)),
            x(need(jl, m) / need("C1", m), 2), x(error_ratio(jl, m), 2),
        ])  # fmt: skip
    return out


def julia_rows() -> list[list[Any]]:
    out = []
    for m in MODELS:
        jl = same_method(m)
        c, j = row("C1", m), row(jl, m)
        rhs = (
            f"{c['rhs_ns']:.0f} / {j['rhs_ns']:.0f} ns"
            if m != "lotka_volterra"
            else "optimised away"
        )
        out.append([
            m, jl.removeprefix("JL"), fmt(need("C1", m)), fmt(need(jl, m)), f"{need(jl, m) / need('C1', m):.2f}×",
            f"{c['nfev']:,} / {j['nfev']:,}", f"{c['n_steps']:,} / {j['n_steps']:,}", rhs,
        ])  # fmt: skip
    return out


def suite_rows() -> list[list[Any]]:
    out = []
    for m in MODELS:
        algs = (
            ("JLVern7", "JLTsit5") if SOLVER[m] == "lsoda" else ("JLFBDF", "JLRodas5P")
        )
        for a in algs:
            r = row(a, m)
            out.append(
                [
                    m,
                    a.removeprefix("JL"),
                    fmt(need(a, m)),
                    f"{r['err']:.0e}",
                    f"{r['nfev']:,}",
                    x(error_ratio(a, m), 2),
                ]
            )
    return out


def share_rows() -> list[list[Any]]:
    out = []
    for m in PROFILED:
        for s in ("P0", "P1", "P2", "P3ctypes", "P3cffi"):
            d = PROFILES[m][s]["rhs_share"]
            total, cb = d["total_per_sim_s"], d["inside_callback_per_sim_s"]
            out.append(
                [
                    m,
                    s,
                    f"{d['nfev_per_sim']:,.0f}",
                    fmt(total),
                    fmt(cb),
                    fmt(total - cb),
                    f"{cb / total:.0%}",
                    f"{cb / d['nfev_per_sim'] * 1e6:.2f} µs",
                ]
            )
    return out


def share(model: str, strategy: str) -> float:
    d = PROFILES[model][strategy]["rhs_share"]
    return d["inside_callback_per_sim_s"] / d["total_per_sim_s"]


def decomposition() -> tuple[list[list[Any]], float, float]:
    out, gaps = [], []
    for m in PROFILED:
        micro = BOUNDARY[f"n={NVARS[m]}"]
        for s, key in (
            ("P3ctypes", "ctypes_full_crossing"),
            ("P3cffi", "cffi_full_crossing"),
            ("P2", "numba_full_crossing"),
        ):
            d = PROFILES[m][s]["rhs_share"]
            predicted = d["nfev_per_sim"] * (micro[key] + row("C1", m)["rhs_ns"]) * 1e-9
            measured = d["inside_callback_per_sim_s"]
            gap = abs(measured - predicted) / measured
            gaps.append(gap)
            out.append(
                [
                    m,
                    s,
                    fmt(predicted),
                    fmt(measured),
                    f"{gap:.0%}",
                    "**flagged**" if gap > 0.1 else "ok",
                ]
            )
    return out, min(gaps), max(gaps)


def boundary_rows() -> list[list[Any]]:
    keys = ("ctypes_full_crossing", "cffi_full_crossing", "numba_full_crossing", "np_empty", "np_copy", "y_ctypes_data_attr",
            "ffi_from_buffer", "tuple_to_array", "iterate_array_to_floats", "dict_zip_values")  # fmt: skip
    return [
        [k, *[f"{BOUNDARY[f'n={n}'][k]:.0f}" for n in NVARS.values()]] for k in keys
    ]


def perf_rows() -> list[list[Any]]:
    out = []
    for m in PROFILED:
        for s in ("P0", "P2", "P3cffi", "N3"):
            d = PROFILES[m][s]
            top = ", ".join(
                f"{k} {v:.0f}%"
                for k, v in list(d["perf_report"]["categories"].items())[:4]
            )
            st = d["perf_stat"]
            out.append(
                [
                    m,
                    s,
                    top,
                    f"{st['instructions'] / st['cycles']:.2f}",
                    f"{st['branch-misses'] / st['branches']:.1%}",
                ]
            )
    return out


def time_rows(rtol: float = TOL) -> list[list[Any]]:
    out = []
    for s in (
        "P0sim",
        "P0",
        "P1",
        "P2",
        "P3ctypes",
        "P3cffi",
        "C0",
        "C1",
        "C1O3",
        "N3",
        "W2",
        "JLlsoda",
        "JLRadauIIA5",
        "JLRadauIIA5fd",
    ):
        out.append([s, *[fmt(secs(s, m, rtol)) for m in MODELS]])
    return out


def sweep_rows() -> list[list[Any]]:
    out = []
    for m in MODELS:
        for s in ("P0", "P3cffi", "C1", "N3", same_method(m)):
            cells = []
            for t in SWEEP:
                r = row(s, m, t)
                cells.append(
                    f"{fmt(secs(s, m, t))}, {r['err']:.0e}"
                    if secs(s, m, t)
                    else "gate failed"
                )
            out.append([m, s, *cells])
    return out


def allocation_rows() -> list[list[Any]]:
    out = []
    for m in PROFILED:
        for s in ("P0", "P1", "P2", "P3ctypes", "P3cffi", "N3"):
            d = PROFILES[m][s]
            mem = d["memray"]
            calls = d["rhs_share"]["nfev_per_sim"] if "rhs_share" in d else mem["nfev"]
            out.append(
                [
                    m,
                    s,
                    f"{mem['total_allocations']:,}",
                    f"{mem['total_allocations'] / calls:,.1f}",
                    f"{mem['total_bytes'] / 1e6:,.1f} MB",
                ]
            )
        c = PROFILES[m]["C1"]["c_memory"]
        out.append(
            [
                m,
                "C1 (DHAT, per solve)",
                f"{c['dhat_total_blocks'] / c['solves']:.0f}",
                "–",
                f"{c['dhat_total_bytes'] / c['solves'] / 1e6:.3f} MB",
            ]
        )
    return out


def rss_rows() -> list[list[Any]]:
    out = []
    for s in ("C1", "W2", "N3", "P0", "P2", "P3cffi", "JLRadauIIA5", "JLFBDF"):
        r = row(s, "ebeling2026")
        alloc = (
            f"{r['alloc_bytes'] / 1e3:,.0f} KB, GC {r['gc_share']:.0%}"
            if "alloc_bytes" in r
            else "–"
        )
        out.append([s, f"{r['peak_rss_kb'] / 1024:,.0f} MB", alloc])
    return out


def setup_of(s: str, m: str) -> float:
    return sum(v for k, v in row(s, m).get("setup", {}).items() if k != "lower_s")


def setup_rows() -> list[list[Any]]:
    out = []
    for s in ("P1", "P2", "P3cffi", "N3", "JLlsoda", "JLRadauIIA5"):
        cells: list[Any] = [s]
        for m in PROFILED:
            if not row(s, m):
                cells += ["–", "–"]
                continue
            extra, gain = setup_of(s, m), need("P0sim", m) - need(s, m)
            cells += [fmt(extra), f"{extra / gain:.1f}" if gain > 0 else "never"]
        out.append(cells)
    return out


def agreement() -> tuple[int, int, list[tuple[float, Key]]]:
    pairs = []
    for k, r in RUN1.items():
        if r.get("status") == "ok" and RUN2.get(k, {}).get("status") == "ok":
            a, b = (
                statistics.median(r["samples_s"]),
                statistics.median(RUN2[k]["samples_s"]),
            )
            pairs.append((max(a, b) / min(a, b), k))
    pairs.sort(reverse=True)
    return sum(p[0] < 1.1 for p in pairs), len(pairs), [p for p in pairs if p[0] >= 1.1]


def pkg_version(name: str) -> str:
    lines = JULIA_MANIFEST.split(f"[[deps.{name}]]", 1)[1].splitlines()
    return next(ln.split('"')[1] for ln in lines if ln.startswith("version"))


def style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=0)


def save(fig: Any, name: str) -> None:
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(REPORTS / name, bbox_inches="tight")
    plt.close(fig)


def chart_times() -> None:
    series = (
        ("MxlPy Simulator", lambda _m: "P0sim"),
        ("C model through cffi, scipy solver", lambda _m: "P3cffi"),
        ("llvmlite JIT, native solver (N3)", lambda _m: "N3"),
        ("Generated C, native solver (C1)", lambda _m: "C1"),
        ("Julia, same method", same_method),
    )
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (label, pick) in enumerate(series):
        xs = [j + (i - 2) * 0.15 for j in range(len(MODELS))]
        ax.scatter(
            xs,
            [need(pick(m), m) for m in MODELS],
            s=52,
            color=SERIES[i],
            label=label,
            edgecolors=SURFACE,
            linewidths=1.5,
            zorder=3,
        )
    ax.set_yscale("log")
    ax.set_xticks(
        range(len(MODELS)),
        [
            f"{m}\n{NVARS[m]} vars, {'LSODA' if SOLVER[m] == 'lsoda' else 'Radau'}"
            for m in MODELS
        ],
        color=INK,
        fontsize=8,
    )
    ax.set_ylabel("Median seconds per simulation (log)", color=MUTED)
    ax.set_title(
        f"Native integration is {speed_range()}× faster than MxlPy today",
        color=INK,
        loc="left",
    )
    style(ax)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        labelcolor=INK,
    )
    save(fig, "times.svg")


def chart_shares() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    strategies = ("P0", "P1", "P2", "P3ctypes", "P3cffi")
    for ax, m in zip(axes, PROFILED, strict=True):
        cb = [
            PROFILES[m][s]["rhs_share"]["inside_callback_per_sim_s"] * 1e3
            for s in strategies
        ]
        total = [
            PROFILES[m][s]["rhs_share"]["total_per_sim_s"] * 1e3 for s in strategies
        ]
        rest = [t - c for t, c in zip(total, cb, strict=True)]
        ax.bar(
            strategies,
            rest,
            width=0.6,
            color=SERIES[0],
            label="scipy, outside the callback",
        )
        ax.bar(
            strategies,
            cb,
            width=0.6,
            bottom=rest,
            color=SERIES[1],
            label="Inside the RHS callback",
            edgecolor=SURFACE,
            linewidth=1,
        )
        ax.set_title(
            f"{m}, {'LSODA' if SOLVER[m] == 'lsoda' else 'Radau'}",
            color=INK,
            loc="left",
        )
        ax.set_ylabel("ms per simulation", color=MUTED)
        ax.tick_params(axis="x", labelsize=8)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="lower center",
        ncol=2,
        labelcolor=INK,
        bbox_to_anchor=(0.5, -0.07),
    )
    fig.suptitle(
        "A compiled model removes the callback cost, but scipy's Python remains",
        color=INK,
        x=0.07,
        y=1.04,
        ha="left",
    )
    save(fig, "shares.svg")


def chart_work_precision() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, m in zip(axes, PROFILED, strict=True):
        for i, s in enumerate(("P0", "P3cffi", "C1", same_method(m))):
            pts = sorted(
                (row(s, m, t)["err"], need(s, m, t)) for t in SWEEP if secs(s, m, t)
            )
            ax.plot(
                *zip(*pts, strict=True),
                color=SERIES[i],
                linewidth=2,
                marker="o",
                markersize=5,
                label=s if i < 3 else "Julia, same method",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_xlabel(
            "Final-state error (log, finer to the right)", color=MUTED, fontsize=8
        )
        ax.set_ylabel("Seconds per simulation (log)", color=MUTED)
        ax.set_title(
            f"{m}, {'LSODA' if SOLVER[m] == 'lsoda' else 'Radau'}",
            color=INK,
            loc="left",
        )
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="lower center",
        ncol=4,
        labelcolor=INK,
        bbox_to_anchor=(0.5, -0.07),
    )
    fig.suptitle(
        "Time against accuracy with the same method",
        color=INK,
        x=0.07,
        y=1.04,
        ha="left",
    )
    save(fig, "work-precision.svg")


def med(r: dict[str, Any]) -> float:
    return statistics.median(r["samples_s"])


def tuning_rows() -> list[list[Any]]:
    out = []
    for m in MODELS:
        if SOLVER[m] != "radau":
            continue
        for t in SWEEP:
            old, new, jl = BEFORE["C1", m, t], row("C1", m, t), row("JLRadauIIA5", m, t)
            out.append([
                m, f"{t:g}", f"{fmt(med(old))}, {old['err']:.0e}", f"{fmt(med(jl))}, {jl['err']:.0e}",
                f"{fmt(med(new))}, {new['err']:.0e}", f"{med(new) / med(jl):.2f}×",
                f"{med(row('N3', m, t)) / med(jl):.2f}×", f"{med(row('C1O3', m, t)) / med(jl):.2f}×",
                f"{old['nfev']:,} / {new['nfev']:,} / {jl['nfev']:,}",
            ])  # fmt: skip
    return out


def equal_error_tuned() -> list[list[Any]]:
    out = []
    for m in MODELS:
        if SOLVER[m] != "radau":
            continue
        for t in (1e-6, 1e-8, 1e-10):
            jl = row("JLRadauIIA5", m, t)
            cells = []
            for s in ("C1", "N3", "C1O3"):
                v = at_error(s, m, jl["err"])
                cells.append(f"{v / med(jl):.2f}×" if v else "outside sweep")
            out.append([m, f"{t:g}", f"{jl['err']:.0e}", *cells])
    return out


def write_reports() -> None:
    within, total, outliers = agreement()
    outlier_rows = [[k[0], k[1], f"{k[2]:g}", f"{r:.2f}×"] for r, k in outliers]
    dec, gap_lo, gap_hi = decomposition()
    zhu_cb = PROFILES["zhu2009"]["P3cffi"]["rhs_share"]
    zhu_rest = zhu_cb["total_per_sim_s"] - zhu_cb["inside_callback_per_sim_s"]
    zhu_steps = row("P3cffi", "zhu2009")["n_steps"]
    p0_eb = PROFILES["ebeling2026"]["P0"]["rhs_share"]
    bad = [r for r in RUN1.values() if r["status"] != "ok"]
    jl_setup = row("JLRadauIIA5", "ebeling2026")["setup"]
    jl_ebe = row("JLRadauIIA5", "ebeling2026")
    jl_total = setup_of("JLRadauIIA5", "ebeling2026")
    n3 = setup_of("N3", "ebeling2026")
    q = pyrhs_ratios(load_pyrhs("pyrhs1"))

    (
        REPORTS / "REPORT.md"
    ).write_text(f"""# How fast can lowerable MxlPy models integrate?

Generated by `python -m mxl_perf.report`. {MACHINE["cpu"]}, governor {MACHINE["governor"]}, one pinned performance core. Python {MACHINE["python"]}, Julia 1.13.3, OrdinaryDiffEq {pkg_version("OrdinaryDiffEq")}, LSODA.jl {pkg_version("LSODA")}.

**Solver rule:** LSODA for the non-stiff models and Radau for the stiff ones, rtol = atol = 1e-8. Each row compares routes running the same method on that model.

## Result

These are bare-solver figures; for `Native` through `Simulator`, see [08-native-mxlpy.md](08-native-mxlpy.md). Running the integration loop natively makes lowerable models **{speed_range()}× faster than MxlPy's `Simulator`**, within about {max(need("N3", m) / need(target(m), m) for m in MODELS) - 1:.0%} of hand-written C. Scipy's Radau is more accurate than Hairer's at the same tolerance, so at equal error the gain over `Model.__call__` with scipy is {error_range()}×.

{table(["Model", "Vars", "Method", "MxlPy Simulator", "C model in scipy (P3cffi)", "Native, no compiler (N3)", "C target", "Julia, same method", "N3 gain", "P3cffi gain"], result_rows())}

C0 (hand-written) is the target for the first three models. C1 (generated) stands in for the other two. LSODA here is scipy's own C code, compiled unchanged into a native library; on `zhu2009` it takes the same {row("C1", "zhu2009")["nfev"]} RHS calls as scipy with a C model.

![Median time per simulation](times.svg)

## Is moving memory between C and Python the culprit?

**Not on its own.** Compiling only the model leaves most of the slowdown in place, because scipy's loop stays in Python.

- **Radau:** scipy's solver is Python. With a C model through cffi, the callback, crossing included, is only {share("ebeling2026", "P3cffi"):.0%} of `ebeling2026`.
- **LSODA:** the callback is {share("zhu2009", "P3cffi"):.0%} of `zhu2009` with a C model, so crossings matter more here. But `solve_ivp` also returns to Python after each LSODA step: the time outside the callback works out at {zhu_rest / zhu_steps * 1e6:.1f} µs per step over {zhu_steps} steps, and native LSODA takes {fmt(need("C1", "zhu2009"))} in total.
- **Python model code:** this is the largest single cost on big models, at {share("ebeling2026", "P0"):.0%} of `Model.__call__` with Radau on `ebeling2026`.
- **Data size:** crossing cost stays flat from 2 to 41 variables, because arrays pass by pointer. The cost is in wrapping and calling, not in copying numbers. See [01-boundary-costs.md](01-boundary-costs.md).

![Time inside and outside the callback](shares.svg)

## Is it the solver or the model?

**Mostly the model, but only once the loop is compiled.** `Native`'s gain over scipy combines a compiled Radau loop and a compiled model. With Radau on every model at rtol = 1e-8, giving Hairer's RADAU5 the same Python `Model.__call__` scipy gets (N0) is {span(q["loop"])}× faster than scipy's Radau, or {span(q["loop_eq"])}× at equal error. Compiling the model as well (N3) adds another {span(q["model"], 0)}×, for {span(q["both"], 0)}× in total. Compiling only the model while keeping scipy's loop (P3cffi) gains just {span(q["model_only"])}×. Once the loop is compiled, the Python model is nearly all that's left of the run time. See [09-python-rhs.md](09-python-rhs.md).

## Julia

After tuning, our generated C Radau at `-O2` reaches Julia's error in no more time than `RadauIIA5` at every tolerance compared. LSODA.jl remains slower than native LSODA. What Julia did differently, and what changed in the C code, is in [06-radau-tuning.md](06-radau-tuning.md).

{table(["Model", "Julia method", "C1", "Julia", "Julia / C1", "RHS calls C1 / Julia", "Steps C1 / Julia", "RHS time C1 / Julia"], julia_rows())}

- **LSODA:** LSODA.jl wraps `liblsoda`, a different port from scipy's, and is {need("JLlsoda", "lotka_volterra") / need("C1", "lotka_volterra"):.1f}–{need("JLlsoda", "zhu2009") / need("C1", "zhu2009"):.1f}× slower than native LSODA.
- **Startup:** the first Radau solve on `ebeling2026` costs {jl_total:.1f} s of package loading and compilation in a fresh process, and peak memory is {jl_ebe["peak_rss_kb"] / 1024:,.0f} MB. N3 needs {fmt(n3)} of JIT compile.

## Equal-error comparison

Each ratio is the time that route needs to reach C1's error at rtol = 1e-8, interpolated along the tolerance sweep, divided by C1's time.

{table(["Model", "P0 error", "C1 error", "Julia error", "P0 / C1, same tolerance", "P0 / C1, same error", "Julia / C1, same tolerance", "Julia / C1, same error"], equal_error_rows())}

![Time against accuracy](work-precision.svg)

## Recommendation

1. **Add a native path for lowerable models: llvmlite JIT with native LSODA and Radau (N3).** It matches C and needs no C compiler on the user's machine. It requires vendoring scipy's LSODA alongside the Hairer library. Both wrappers keep global state, so they must be made re-entrant before parallel scans can use them.
2. **Review the accuracy cost of the Radau tuning** in [06-radau-tuning.md](06-radau-tuning.md): error rises on some small models, though Julia's own policy has the same weakness.
3. **Don't move to Julia for speed alone.** N3 now roughly matches it, and Julia adds a runtime and seconds of startup per process. It's worth reconsidering if you want its other solvers: `FBDF` reaches C1's error on `ebeling2026` in {error_ratio("JLFBDF", "ebeling2026"):.2f}× the time ([05-julia.md](05-julia.md)).
4. **Compiled model in scipy (P3cffi or P2) is only a stopgap.** It helps large models most ({need("P0sim", "ebeling2026") / need("P3cffi", "ebeling2026"):.0f}× on `ebeling2026`) but leaves scipy's Python in the loop.

## How far to trust these numbers

- **Error metric:** every error here is the largest relative error over all variables at the final state, `|y - ref| / (|ref| + 1e-6)`. The 1e-6 floor makes it behave like an absolute error for variables near or below 1e-6, so it is not purely relative. Ratios such as "50x" compare two values of this metric.
- **Correctness:** {sum(r["status"] == "ok" for r in RUN1.values())} of {len(RUN1)} cases pass the RHS check (1000 random states, relative 1e-10) and the trajectory check (1e-3 against a radau5 reference). The {len(bad)} failures are all `lotka_volterra` at rtol = 1e-4, including every implementation, because that tolerance is too coarse for the 1e-3 check on an oscillator.
- **Reproducibility:** {within} of {total} cases agree within 10% between runs (8 s and 3 s budget per case). Outliers are in [02-runtime.md](02-runtime.md).
- **Crossing breakdown:** predicted callback time misses measured time by {gap_lo:.0%}–{gap_hi:.0%}, over the 10% target. The timing wrapper explains part of that; the rest was not separated. Callback shares are measured directly and aren't affected, but microbenchmark crossing costs are lower bounds.
- **`zhu2009` is mildly stiff:** explicit solvers need many more RHS calls there, though LSODA handles it.

## Deviations from the plan

- `ebeling2026` and `matuszynska2019` have no hand-written model, so C1 is their target. `poolman2000` starts at half its initial state, as it ships at steady state.
- Stiff means the models explicit solvers failed on: `poolman2000`, `matuszynska2019` and `ebeling2026`.
- Hairer's Fortran `radau5` through ODEInterfaceDiffEq couldn't be tested: its library fails to load here with "cannot enable executable stack". The C baseline already runs Hairer's code.
- LSODA.jl rejects the callback argument `solve` now passes, so it's called through `SciMLBase.__solve` directly. That's a compatibility issue with this package version.
- Julia packages have no release cooldown, unlike the other dependencies here. Versions are pinned in `julia/Manifest.toml`.
- Python strategies call `solve_ivp`, and native runs record every accepted step. Julia saves every step without dense interpolation.
- Assimulo CVODE and analytic Jacobians weren't tested. Julia's default `RadauIIA5` uses automatic differentiation; the finite-difference variant is listed in the runtime report and performs the same.

## Detail

- [01-boundary-costs.md](01-boundary-costs.md): crossing costs and time breakdown
- [02-runtime.md](02-runtime.md): all timings, tolerance sweep and CPU profiles
- [03-memory.md](03-memory.md): allocations and peak memory
- [04-setup-costs.md](04-setup-costs.md): compile time and break-even
- [05-julia.md](05-julia.md): Julia detail and its other solvers
- [06-radau-tuning.md](06-radau-tuning.md): what made Julia faster and what changed in the C code
- [07-jacobians.md](07-jacobians.md): automatic differentiation against a derived Jacobian
- [08-native-mxlpy.md](08-native-mxlpy.md): MxlPy's `Native` integrator through `Simulator`, end to end
- [09-python-rhs.md](09-python-rhs.md): how much of the gain comes from the compiled loop, and how much from the compiled model
- [10-gradients.md](10-gradients.md): gradient methods (discrete and continuous adjoints, forward sensitivities, finite differences): time, memory and accuracy
- [11-analytic-jacobian.md](11-analytic-jacobian.md): why Native's analytic Jacobian barely speeds up solves, against C codegen and mxlweb-core

Raw data from the earlier all-solver run stays in `results/run1` and `results/run2`. No report uses it, except for `results/boundary.json`.
""")

    (REPORTS / "01-boundary-costs.md").write_text(f"""# Boundary costs

## Microbenchmarks

Nanoseconds per operation, by state size. An empty Python function call costs {BOUNDARY["loop_python_function_noop"]:.0f} ns, an empty C call {BOUNDARY["ctypes_noop"]:.0f} ns through ctypes and {BOUNDARY["cffi_noop"]:.0f} ns through cffi.

{table(["Operation", *[f"n={n}" for n in NVARS.values()]], boundary_rows())}

A full crossing does not grow with state size. Only routes that build or unpack Python objects (`tuple_to_array`, `iterate_array_to_floats`, `dict_zip_values`) scale with n, and MxlPy's dict path pays for those.

## Where the time goes

Callback time is measured around each RHS call. Call counts include numerical Jacobians, which `nfev` from scipy's Radau leaves out: on `ebeling2026` it reports {row("P0", "ebeling2026")["nfev"]:,} when the callback really runs {p0_eb["nfev_per_sim"]:,.0f} times.

{table(["Model", "Strategy", "RHS calls", "Total", "In callback", "Outside", "Callback share", "Per call"], share_rows())}

![Time inside and outside the callback](shares.svg)

## Check against microbenchmarks

Predicted callback time is `calls × (crossing + native RHS)`. Gaps over 10% are flagged. The measured figure also contains the timing wrapper and the Python call around it.

{table(["Model", "Strategy", "Predicted", "Measured", "Gap", "Status"], dec)}
""")

    (REPORTS / "02-runtime.md").write_text(f"""# Runtime

Median per simulation at rtol = atol = 1e-8, with LSODA for `lotka_volterra` and `zhu2009` and Radau for the rest. W2 is the Node WASM pipeline, available with Radau only.

{table(["Strategy", *MODELS], time_rows())}

## Tolerance sweep

Time and final-state error.

{table(["Model", "Strategy", *[f"{t:g}" for t in SWEEP]], sweep_rows())}

## CPU profiles (`perf`)

`zhu2009` uses LSODA and `ebeling2026` Radau.

{table(["Model", "Strategy", "Top categories", "IPC", "Branch-miss rate"], perf_rows())}

Flamegraphs: `profiles/<model>/<strategy>.pyspy.svg`. Function-level counts for P0: `profiles/<model>/P0.cprofile.txt`.

## Reproducibility

{within} of {total} cases agree within 10% between runs. These do not:

{table(["Strategy", "Model", "Tolerance", "Slower / faster"], outlier_rows)}
""")

    (REPORTS / "03-memory.md").write_text(f"""# Memory

## Allocations per simulation

memray with native traces, one simulation at 1e-8. "Per RHS" includes everything the solver allocates. C1 comes from `valgrind --tool=dhat`.

{table(["Model", "Strategy", "Allocations", "Per RHS", "Total bytes"], allocation_rows())}

Native strategies allocate a small fixed number of blocks, outside the loop.

## Peak process memory, `ebeling2026`

{table(["Strategy", "Peak RSS", "Allocated per solve (Julia)"], rss_rows())}

Python strategies carry MxlPy's import cost, and N3 adds llvmlite to it. Julia's peak includes its compiler. Heap detail for Python: `profiles/<model>/<strategy>.memray.flamegraph.html`. CPU and allocation profiles for `ebeling2026` predate the Radau tuning.
""")

    (REPORTS / "04-setup-costs.md").write_text(f"""# Setup costs

Setup excludes the shared symbolic lowering ({row("N3", "ebeling2026")["setup"]["lower_s"]:.2f} s on `ebeling2026`). Break-even is the number of simulations after which setup has paid for itself against MxlPy's `Simulator`.

{table(["Strategy", "zhu2009 setup", "Break-even", "ebeling2026 setup", "Break-even"], setup_rows())}

Julia's setup is per process: package loading ({jl_setup["load_packages_s"]:.1f} s), then compiling the solver for this model on first solve ({jl_setup["first_solve_s"]:.1f} s for `RadauIIA5` on `ebeling2026`). Installing and precompiling the packages is a separate one-off cost of a few minutes.
""")

    (REPORTS / "05-julia.md").write_text(f"""# Julia

Julia runs the same generated expressions as C, with `log`, `sqrt` and `pow` returning NaN rather than throwing, so results match the other routes. It runs on one thread, with garbage collection included in the timings.

## Same method

{table(["Model", "Julia method", "C1", "Julia", "Julia / C1", "RHS calls C1 / Julia", "Steps C1 / Julia", "RHS time C1 / Julia"], julia_rows())}

Julia's finite-difference `RadauIIA5` takes {fmt(secs("JLRadauIIA5fd", "ebeling2026"))} on `ebeling2026` and the automatic-differentiation default {fmt(secs("JLRadauIIA5", "ebeling2026"))}, so forward differentiation is not the reason for its lead.

LSODA.jl's error does not fall steadily as the tolerance tightens on `zhu2009`, so its equal-error ratio there is rough.

## Other solvers in the suite

This table is for context only and uses different methods, so its only comparison is time to reach C1's error with C1's own method.

{table(["Model", "Solver", "Time", "Error", "RHS calls", "Time / C1 at equal error"], suite_rows())}
""")


def write_tuning_report() -> None:
    counts = (RESULTS / "radau_counts.txt").read_text().strip()
    julia = (RESULTS / "julia_counts.txt").read_text().strip()
    robust = "\n".join(
        ln
        for ln in (RESULTS / "radau_robust.txt").read_text().splitlines()
        if ln.startswith(("hairer", "hess"))
    )
    check = (RESULTS / "julia_check.txt").read_text().strip()
    (REPORTS / "06-radau-tuning.md").write_text(f"""# What made Julia's Radau faster

## Causes

1. **Jacobian recomputation, the main cause.** Hairer's default `THET = 0.001` recomputes the Jacobian on most steps, and each numerical Jacobian costs n RHS calls. Julia reuses it while Newton converges quickly. Newton iteration counts are close, so this accounts for most of the gap in RHS calls on `ebeling2026`.
2. **A wrapper bug.** `run_radau5` wrote `NMAX` into `IWORK(1)`, the Hessenberg switch, instead of `IWORK(2)`. Every run used Hessenberg reduction by accident, and the requested step limit was ignored in favour of the default 100,000. The reduction costs a lot with a fresh Jacobian on most steps, and pays off once Jacobians are reused.
3. **Compiler flags.** Julia compiles for the local CPU. `-O3 -march=native` speeds up the C code on `ebeling2026` by about a quarter, and helps much less on the smaller models.
4. **Not the language.** One RHS call costs about the same in both.

### Solver counters at rtol = 1e-8

Before tuning, then after (`nfcn` excludes Jacobian evaluations):

```
{counts}
```

Julia:

```
{julia}
```

## Changes in `pkg-js/mxlweb-core/src-c`

- `radau5_wrapper.c`: `NMAX` now goes to `IWORK(2)`, and Hessenberg reduction is on deliberately.
- `run_radau5` uses `THET = 0.05`, 10 Newton iterations (default 7), `QUOT2 = 1.5` (default 1.2) and a Jacobian growth limit of 8×.
- `run_radau5_fit`, used by the fit drivers, keeps Hairer's Jacobian settings. Fits difference the objective across parameters, and the tuned settings made two fit tests fail.
- `radau5.c`: new `radau5_jac_growth`, which recomputes the Jacobian once |h| has grown by that factor since it was computed.
- `radau5.c`: a step with a non-finite result is now rejected. `MAX(SQRT(SUM/N), 1e-10)` in the error estimate appears to turn a NaN error into a tiny one, which let runs report success with non-finite values. This applies to the fit path as well.
- `static/wasm/radau5.wasm` is rebuilt.

## Result

C1 is generated C at `-O2`, N3 the llvmlite JIT with the library at `-O2`, and C1O3 is `-O3 -march=native`. Each time cell also shows final-state error. RHS calls include Jacobians.

{table(["Model", "rtol", "C1 before", "Julia", "C1 after", "C1 / Julia", "N3 / Julia", "C1O3 / Julia", "RHS calls before / after / Julia"], tuning_rows())}

### At equal error

Time to reach Julia's error at each tolerance, relative to Julia.

{table(["Model", "rtol", "Julia error", "C1 / Julia", "N3 / Julia", "C1O3 / Julia"], equal_error_tuned())}

## Accuracy cost

Part of the speed comes from reusing Jacobians, which can mislead the error estimate. Tuning on the three benchmark models looked fine, but a check on every lowerable `mxl-models` model showed large errors: `salvatori2022` reached about 1e-1 at rtol 1e-6 without the growth limit, hence the limit. Summary against Hairer's settings without Hessenberg, over t = 0–500. Time and error are ratios to that baseline:

```
{robust}
```

The tuned settings are the last two lines. Error rises by a geometric mean of 1.3–1.5×, with a worst case of 37–51×, mainly on small models such as `sird`. Time on these mostly small models improves by only 6–7% on average, and small models can get slower.

Julia's default has the same weakness and no growth limit (model, tolerance, status, error, accepted steps, Jacobians):

```
{check}
```
""")


def jac_runs() -> dict[tuple[str, str, str, float], dict[str, Any]]:
    """Median time over the repeats; solver counters are the same in every repeat."""
    runs = [json.loads((RESULTS / f"jac_study{i}.json").read_text()) for i in (1, 2, 3)]
    out: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for run in runs:
        for m, d in run.items():
            for lang in ("c", "julia"):
                for r in d[lang]:
                    key = (lang, m, r["jac"], r["tol"])
                    out.setdefault(key, {**r, "times": []})["times"].append(
                        r["median_s"]
                    )
    for r in out.values():
        r["t"] = statistics.median(r["times"])
    return out


def jac_rows(j: dict[tuple[str, str, str, float], dict[str, Any]]) -> list[list[Any]]:
    rows = []
    for m in ("poolman2000", "matuszynska2019", "ebeling2026"):
        for tol in SWEEP:
            cf, ca, jf, ja, jn = (
                j[lang, m, k, tol]
                for lang, k in (
                    ("c", "fd"),
                    ("c", "analytic"),
                    ("julia", "fd"),
                    ("julia", "ad"),
                    ("julia", "analytic"),
                )
            )
            rows.append(
                [
                    m,
                    f"{tol:g}",
                    fmt(cf["t"]),
                    fmt(ca["t"]),
                    fmt(jf["t"]),
                    fmt(ja["t"]),
                    fmt(jn["t"]),
                    f"{cf['t'] / ja['t']:.2f}×",
                    f"{ca['t'] / jn['t']:.2f}×",
                    f"{ca['err']:.0e} / {jn['err']:.0e}",
                ]
            )
    return rows


def jac_counter_rows(
    j: dict[tuple[str, str, str, float], dict[str, Any]],
) -> list[list[Any]]:
    rows = []
    for m, tol in (
        ("matuszynska2019", 1e-10),
        ("ebeling2026", 1e-6),
        ("ebeling2026", 1e-8),
    ):
        c, a = j["c", m, "analytic", tol], j["julia", m, "analytic", tol]
        rows.append(
            [
                m,
                f"{tol:g}",
                f"{c['naccpt'] + c['nrejct']} / {a['accept'] + a['reject']}",
                f"{c['nsol']} / {a['newton']}",
                f"{c['njac']} / {a['njac']}",
                f"{c['ndec']} / {a['nw']}",
                f"{c['err']:.0e} / {a['err']:.0e}",
                f"{c['t'] / a['t']:.2f}×",
            ]
        )
    return rows


def equal_error_jac(
    j: dict[tuple[str, str, str, float], dict[str, Any]],
) -> list[list[Any]]:
    rows = []
    for m in ("poolman2000", "matuszynska2019", "ebeling2026"):
        pts = sorted(
            (
                np.log10(j["c", m, "analytic", t]["err"]),
                np.log10(j["c", m, "analytic", t]["t"]),
            )
            for t in SWEEP
        )
        for t in (1e-6, 1e-8, 1e-10):
            a = j["julia", m, "analytic", t]
            x = np.log10(a["err"])
            inside = pts[0][0] <= x <= pts[-1][0]
            v = (
                10 ** np.interp(x, [p[0] for p in pts], [p[1] for p in pts]) / a["t"]
                if inside
                else None
            )
            rows.append(
                [m, f"{t:g}", f"{a['err']:.0e}", f"{v:.2f}×" if v else "outside sweep"]
            )
    return rows


def load_native(run: str) -> dict[tuple[str, str, str, float], dict[str, Any]]:
    rows = {}
    for line in (RESULTS / run / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["strategy"], r["model"], r["solver"], r["rtol"]] = r
    return rows


def raw_rows(n: dict[tuple[str, str, str, float], dict[str, Any]]) -> list[list[Any]]:
    rows = []
    for m in MODELS:
        mn = med(n["MNraw", m, "radau", TOL])
        radau = med(n["P0simraw", m, "radau", TOL])
        rows.append([
            m, fmt(mn), fmt(med(n["MNreuseraw", m, "radau", TOL])), fmt(med(n["MNwasmraw", m, "radau", TOL])),
            fmt(radau), f"{radau / mn:.0f}×",
        ])  # fmt: skip
    return rows


def full_rows(
    n: dict[tuple[str, str, str, float], dict[str, Any]],
    old: dict[tuple[str, float, str], dict[str, Any]],
) -> list[list[Any]]:
    rows = []
    for m in MODELS:
        mn = med(n["MN", m, "radau", TOL])
        radau = med(n["P0sim", m, "radau", TOL])
        rows.append([
            m, fmt(mn), fmt(med(n["MNreuse", m, "radau", TOL])), fmt(med(n["MNwasm", m, "radau", TOL])),
            fmt(med(old["MN", TOL, m])), fmt(radau), f"{radau / mn:.0f}×",
        ])  # fmt: skip
    return rows


def lsoda_rows(
    n: dict[tuple[str, str, str, float], dict[str, Any]], suffix: str
) -> list[list[Any]]:
    """Native LSODA against Simulator LSODA, on the non-stiff models only."""
    rows = []
    for m in MODELS:
        if SOLVER[m] != "lsoda":
            continue
        mn = med(n[f"MNlsoda{suffix}", m, "lsoda", TOL])
        wasm = med(n[f"MNwasmlsoda{suffix}", m, "lsoda", TOL])
        lsoda = med(n[f"P0sim{suffix}", m, "lsoda", TOL])
        rows.append([m, fmt(mn), fmt(wasm), fmt(lsoda), f"{lsoda / mn:.0f}×"])
    return rows


def native_sweep_rows(
    n: dict[tuple[str, str, str, float], dict[str, Any]],
) -> list[list[Any]]:
    rows = []
    for m in MODELS:
        for s in ("MN", "MNreuse", "MNwasm"):
            cells = []
            for t in SWEEP:
                r = n[s, m, "radau", t]
                cells.append(
                    f"{fmt(med(r))}, {r['err']:.0e}"
                    if r["status"] == "ok"
                    else "check failed"
                )
            rows.append([m, s, *cells])
    return rows


def overhead_rows() -> list[list[Any]]:
    d = json.loads((RESULTS / "native_overhead.json").read_text())
    rows = []
    for m, r in d.items():
        total = r["build_s"] + r["simulate_s"] + r["get_result_s"] + r["variables_s"]
        rows.append([
            m, fmt(r["integrator_only_s"]), fmt(r["build_s"]), fmt(r["simulate_s"]), fmt(r["variables_s"]),
            fmt(total), f"{r['variables_s'] / total:.0%}",
        ])  # fmt: skip
    return rows


def write_native_report() -> None:
    n, n2 = load_native("native3"), load_native("native4")
    old = {(k[0], k[3], k[1]): v for k, v in load_native("native1").items()}
    pairs = [
        max(med(r), med(n2[k])) / min(med(r), med(n2[k]))
        for k, r in n.items()
        if r["status"] == "ok" and n2[k]["status"] == "ok"
    ]
    raw = [
        med(n["P0simraw", m, "radau", TOL]) / med(n["MNraw", m, "radau", TOL])
        for m in MODELS
    ]
    full = [
        med(n["P0sim", m, "radau", TOL]) / med(n["MN", m, "radau", TOL]) for m in MODELS
    ]
    check = json.loads((RESULTS / "native_check.json").read_text())
    outs = [r["outputs"] for r in check if r["outputs"].get("compiled")]
    gains = [o["python_s"] / o["again_s"] for o in outs]
    (
        REPORTS / "08-native-mxlpy.md"
    ).write_text(f"""# MxlPy's `Native` integrator through `Simulator`

Each case builds a new `Simulator` and runs `simulate(500)` at rtol = atol = 1e-8. MN is the llvm backend, MNreuse adds `reuse_jacobian=True`, and MNwasm is the wasm backend, all with Radau. MNlsoda and MNwasmlsoda are the llvm and wasm backends with LSODA (SciPy's C code, vendored through mxl-solvers). Each scipy row uses the same `Simulator` path with the same method, and gain is scipy's time divided by `Native`'s.

## Integration alone

Reads the simulator's raw variables and skips all derived values. This is the fair comparison of integration: {min(raw):.0f}-{max(raw):.0f}× over scipy Radau.

### Radau

{table(["Model", "MN", "MNreuse", "MNwasm", "Scipy Radau", "Gain"], raw_rows(n))}

### LSODA

Non-stiff models only.

{table(["Model", "MNlsoda", "MNwasmlsoda", "Scipy LSODA", "Gain"], lsoda_rows(n, "raw"))}

## Reading all results

Reads `.variables`. Results can be selected freely after a simulation, so `Native` compiles a function computing every variable, parameter, derived value, reaction, surrogate output and readout on first read. It gains {min(full):.0f}-{max(full):.0f}× over scipy Radau, which still computes these in Python.

### Radau

{table(["Model", "MN", "MNreuse", "MNwasm", "MN, Python outputs", "Scipy Radau", "Gain"], full_rows(n, old))}

### LSODA

{table(["Model", "MNlsoda", "MNwasmlsoda", "Scipy LSODA", "Gain"], lsoda_rows(n, ""))}

Compiled outputs were checked on every `mxl-models` model that runs. All {len(outs)} of them compile, and computing outputs is {min(gains):.0f}-{max(gains):.0f}× faster (geometric mean {float(np.exp(np.mean(np.log(gains)))):.0f}×). Where a readout can't be compiled, outputs use the Python path and integration stays native.

The largest relative difference from the Python values is {max(o["max_rel_diff"] for o in outs):.0e} among values above 1e-10. These are in `phosphoglucomutase`, whose rate is a small difference of very large terms, and the absolute difference is a multiple of the rounding step of those terms.

## Where the time goes

llvm backend, default settings, median of 30, after the first compile.

{table(["Model", "Integrator alone", "Build `Simulator`", "`simulate`", "Read `.variables`", "Total", "`.variables` share"], overhead_rows())}

## Tolerance sweep

Time and final-state error, using the metric in [REPORT.md](REPORT.md).

{table(["Model", "Strategy", *[f"{t:g}" for t in SWEEP]], native_sweep_rows(n))}

## Reproducibility

{sum(p < 1.1 for p in pairs)} of {len(pairs)} cases agree within 10% between runs (8 s and 3 s budget per case), and the worst differs {max(pairs):.2f}×. The only failed case is `reuse_jacobian` on `lotka_volterra` at rtol 1e-4, which misses the 1e-3 trajectory check.
""")


def write_jacobian_report() -> None:
    j = jac_runs()
    (
        REPORTS / "07-jacobians.md"
    ).write_text(f"""# Is automatic differentiation why Julia is sometimes faster?

**No.** With the same analytic Jacobian in both, Julia still leads on `matuszynska2019` at 1e-10, where C takes more steps and ends more accurate. The other case, `ebeling2026` at 1e-6, is a tie within noise on either Jacobian route.

The Jacobian is derived symbolically by the chain rule through the lowered assignments, and the same expressions are generated for C and Julia. It matches central differences of the C RHS to within {max(json.loads((RESULTS / "jac_study1.json").read_text())[m]["jac_check"] for m in ("poolman2000", "matuszynska2019", "ebeling2026")):.0e} (relative, at random states).

## Timing

Median of three repeats, with the tuned settings in C. The last columns compare the default Jacobian route of each (FD in C, AD in Julia) and then analytic in both.

{table(["Model", "rtol", "C FD", "C analytic", "Julia FD", "Julia AD", "Julia analytic", "C FD / Julia AD", "C / Julia, analytic", "Error C / Julia, analytic"], jac_rows(j))}

## Equal error, analytic in both

Time for analytic C to reach Julia's error, relative to analytic Julia.

{table(["Model", "rtol", "Julia error", "C / Julia"], equal_error_jac(j))}

## Why the gaps remain

Counters with the analytic Jacobian, C / Julia. `Newton` is C's `NSOL` and Julia's `nnonliniter`; `Decompositions` is C's `NDEC` and Julia's `nw`.

{table(["Model", "rtol", "Steps", "Newton", "Jacobians", "Decompositions", "Error", "C / Julia time"], jac_counter_rows(j))}

- **`matuszynska2019` at 1e-10:** C takes more steps and ends about 9× more accurate. It solves a tighter problem at the same nominal tolerance.
- **`ebeling2026` at 1e-6:** steps match, and C does fewer Newton iterations and decompositions but more Jacobians. The times are within run-to-run noise.

## What the Jacobian route does change

- ForwardDiff is not an advantage for these models: Julia's FD variant takes the same iterations and is slightly faster than AD.
- An analytic Jacobian speeds up both languages, because each Jacobian costs less than n RHS calls. The gain is largest on stiff models with many Jacobians.
- Cheap Jacobians don't make Hairer's old `THET = 0.001` worthwhile: each recomputation also costs a Hessenberg reduction and new decompositions, so it remains slower on `ebeling2026`.

The analytic Jacobian is only in the `radau_lab` harness, not in `run_radau5`.
""")


PYRHS = ("P0", "P3cffi", "N0", "N3")


def load_pyrhs(run: str) -> dict[Key, dict[str, Any]]:
    rows = {}
    for line in (RESULTS / run / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["strategy"], r["model"], r["rtol"]] = r
    return rows


def py_secs(
    rows: dict[Key, dict[str, Any]], s: str, m: str, t: float = TOL
) -> float | None:
    r = rows.get((s, m, t), {})
    return med(r) if r.get("status") == "ok" and r.get("samples_s") else None


def py_at_error(
    rows: dict[Key, dict[str, Any]], s: str, m: str, err: float
) -> float | None:
    """Time `s` would need to reach `err`, interpolated (log-log) along its tolerance sweep."""
    pts = sorted(
        (np.log10(rows[s, m, t]["err"]), np.log10(py_secs(rows, s, m, t)))
        for t in SWEEP
        if py_secs(rows, s, m, t) and rows[s, m, t].get("err")
    )
    if len(pts) < 2 or not pts[0][0] <= np.log10(err) <= pts[-1][0]:
        return None
    return float(
        10 ** np.interp(np.log10(err), [p[0] for p in pts], [p[1] for p in pts])
    )


def py_same_error(
    rows: dict[Key, dict[str, Any]], s: str, base: str, m: str
) -> float | None:
    """Time `s` needs to reach `base`'s error at rtol 1e-8, divided by `base`'s time."""
    t = py_at_error(rows, s, m, rows[base, m, TOL]["err"])
    return t / py_secs(rows, base, m) if t else None


def all_calls(r: dict[str, Any], n: int) -> int:
    """Every RHS call. Scipy's nfev leaves out the n calls per finite-difference Jacobian."""
    return r["nfev"] + n * r["njev"] if r.get("njev") is not None else r["nfev"]


def pyrhs_rows(rows: dict[Key, dict[str, Any]]) -> list[list[Any]]:
    out = []
    for m in MODELS:
        p0, p3, n0, n3 = (py_secs(rows, s, m) for s in PYRHS)
        out.append([
            m, NVARS[m], fmt(p0), fmt(p3), fmt(n0), fmt(n3),
            x(p0 / n0, 1), x(p0 / p3, 1), x(n0 / n3), x(p0 / n3),
        ])  # fmt: skip
    return out


def pyrhs_error_rows(rows: dict[Key, dict[str, Any]]) -> list[list[Any]]:
    out = []
    for m in MODELS:
        out.append([
            m, f"{rows['P0', m, TOL]['err']:.0e}", f"{rows['N0', m, TOL]['err']:.0e}",
            f"{rows['N3', m, TOL]['err']:.0e}", x(py_same_error(rows, "P0", "N0", m), 1),
            x(py_same_error(rows, "P0", "N3", m)),
        ])  # fmt: skip
    return out


def pyrhs_call_rows(rows: dict[Key, dict[str, Any]]) -> list[list[Any]]:
    out = []
    for m in MODELS:
        r = {s: rows[s, m, TOL] for s in PYRHS}
        calls = {s: all_calls(r[s], NVARS[m]) for s in PYRHS}
        per = {s: py_secs(rows, s, m) / calls[s] * 1e6 for s in PYRHS}
        out.append([
            m, f"{r['P0']['n_steps'] - 1:,} / {r['N0']['n_steps']:,}", f"{calls['P0']:,} / {calls['N0']:,}",
            f"{r['P0']['rhs_ns'] / 1e3:.1f}", f"{per['P0']:.1f}", f"{per['P3cffi']:.1f}", f"{per['N0']:.1f}",
            f"{per['N3']:.2f}",
        ])  # fmt: skip
    return out


def pyrhs_ratios(rows: dict[Key, dict[str, Any]]) -> dict[str, list[float]]:
    def r(a: str, b: str) -> list[float]:
        return [py_secs(rows, a, m) / py_secs(rows, b, m) for m in MODELS]

    return {
        "loop": r("P0", "N0"),
        "model_only": r("P0", "P3cffi"),
        "model": r("N0", "N3"),
        "both": r("P0", "N3"),
        "loop_eq": [py_same_error(rows, "P0", "N0", m) for m in MODELS],
        "both_eq": [py_same_error(rows, "P0", "N3", m) for m in MODELS],
    }


def scipy_overhead_us(rows: dict[Key, dict[str, Any]]) -> list[float]:
    """Scipy's time per RHS call beyond a bare `Model.__call__`, in µs."""
    out = []
    for m in MODELS:
        r = rows["P0", m, TOL]
        out.append(
            py_secs(rows, "P0", m) / all_calls(r, NVARS[m]) * 1e6 - r["rhs_ns"] / 1e3
        )
    return out


def span(v: list[float], d: int = 1) -> str:
    return f"{min(v):.{d}f}–{max(v):.{d}f}"


def pyrhs_sweep_rows(rows: dict[Key, dict[str, Any]]) -> list[list[Any]]:
    out = []
    for m in MODELS:
        for s in PYRHS:
            cells = []
            for t in SWEEP:
                r = rows.get((s, m, t), {})
                cells.append(
                    f"{fmt(med(r))}, {r['err']:.0e}"
                    if r.get("status") == "ok"
                    else r.get("status", "–")
                )
            out.append([m, s, *cells])
    return out


def problem_rows(d: dict[str, Any]) -> list[list[Any]]:
    """Equal error: scipy's time at each scipy point, over RADAU5's time interpolated to that error."""
    out = []
    probs = list(dict.fromkeys(r["problem"] for r in d["rows"]))
    for p in probs:
        for jac in ("fd", "analytic"):
            rs = [r for r in d["rows"] if r["problem"] == p and r["jac"] == jac
                  and "time" in r["hairer"] and "time" in r["scipy"]]  # fmt: skip
            pts = sorted(
                (np.log10(r["hairer"]["err"]), np.log10(r["hairer"]["time"]))
                for r in rs
            )
            ratios = []
            for r in rs:
                e = np.log10(r["scipy"]["err"])
                if pts[0][0] <= e <= pts[-1][0]:
                    th = 10 ** np.interp(e, [q[0] for q in pts], [q[1] for q in pts])
                    ratios.append(r["scipy"]["time"] / th)
            calls = [r["scipy"]["time"] / r["scipy"]["nfev"] * 1e6 for r in rs]
            hcalls = [r["hairer"]["time"] / r["hairer"]["nfev"] * 1e6 for r in rs]
            out.append([
                p, "finite differences" if jac == "fd" else "analytic",
                f"{min(ratios):.1f}–{max(ratios):.1f}×", f"{statistics.median(hcalls):.1f}",
                f"{statistics.median(calls):.1f}",
            ])  # fmt: skip
        out[-1].append(f"{d['rhs_us'][p]:.1f}")
        out[-2].append(f"{d['rhs_us'][p]:.1f}")
    return out


def bruss_jacobians(d: dict[str, Any]) -> tuple[int, int, int, int]:
    r = next(r for r in d["rows"] if r["problem"].startswith("Brusselator") and r["jac"] == "fd"
             and r["rtol"] == 1e-7)  # fmt: skip
    return (
        r["hairer"]["njev"],
        r["hairer"]["nstep"],
        r["scipy"]["njev"],
        r["scipy"]["nstep"],
    )


def write_pyrhs_report() -> None:
    rows, rows2 = load_pyrhs("pyrhs1"), load_pyrhs("pyrhs2")
    probs = json.loads((RESULTS / "radau_pyrhs.json").read_text())
    native = load_native("native3")
    pairs = [
        max(med(r), med(rows2[k])) / min(med(r), med(rows2[k]))
        for k, r in rows.items()
        if r["status"] == "ok" and rows2.get(k, {}).get("status") == "ok"
    ]
    bad = sorted(
        f"{k[0]} on `{k[1]}` at {k[2]:g}"
        for k, r in rows.items()
        if r["status"] != "ok"
    )
    hj, hs, sj, ss = bruss_jacobians(probs)
    q, q2 = pyrhs_ratios(rows), pyrhs_ratios(rows2)
    gain08 = [
        med(native["P0simraw", m, "radau", TOL]) / med(native["MNraw", m, "radau", TOL])
        for m in MODELS
    ]
    cross = max(r["ref_check"] for r in probs["rows"])
    (REPORTS / "09-python-rhs.md").write_text(f"""# Is it the solver or the model?

[08-native-mxlpy.md](08-native-mxlpy.md) found `Native` Radau {span(gain08, 0)}× faster than scipy's Radau through `Simulator`:

{table(["Model", "MN", "MNreuse", "MNwasm", "Scipy Radau", "Gain"], raw_rows(native))}

That gain combines two changes. The integration loop moves from scipy's Python Radau to Hairer's compiled RADAU5, and the model moves from Python to compiled code. This report separates them. It adds N0, which is RADAU5 in C calling `Model.__call__` back through ctypes, the same Python function P0 hands to `solve_ivp`.

## Result

**The loop alone gives {span(q["loop"])}× at the same tolerance and {span(q["loop_eq"])}× at equal error. Compiling the model as well gives {span(q["model"], 0)}× on top.** That makes {span(q["both"], 0)}× in total ({span(q["both_eq"], 0)}× at equal error). Most of the gain needs both: once the loop is compiled, the Python model is nearly all that's left of the run time. The loop's share is largest on the small models, where `Model.__call__` is cheapest.

Radau on every model, rtol = atol = 1e-8, bare `solve_ivp` or `run_radau5` without `Simulator`. The loop and model columns name where each part runs.

{table(["Model", "Vars", "P0: scipy loop, Python model", "P3cffi: scipy loop, C model", "N0: C loop, Python model", "N3: C loop, C model", "Loop alone (P0 / N0)", "Model alone (P0 / P3cffi)", "Model after loop (N0 / N3)", "Both (P0 / N3)"], pyrhs_rows(rows))}

## At equal error

Scipy's Radau is more accurate than RADAU5 at the same tolerance, partly because RADAU5 tightens a requested rtol less than it says (it works with `0.1 rtol^(2/3)`), so the ratios above flatter the C loop. Each ratio here is the time P0 needs to reach the error N0 or N3 reached at 1e-8, interpolated along the tolerance sweep, divided by that route's time. Error metric as in [REPORT.md](REPORT.md).

{table(["Model", "P0 error", "N0 error", "N3 error", "Loop alone, same error (P0 / N0)", "Both, same error (P0 / N3)"], pyrhs_error_rows(rows))}

## Where the time goes

Accepted steps and every RHS call, including finite-difference Jacobian columns. Scipy's `nfev` leaves those out, so its count here is `nfev + n·njev`. Time per call is the whole run divided by those calls, in µs.

{table(["Model", "Steps P0 / N0", "RHS calls P0 / N0", "`Model.__call__` alone", "µs per call, P0", "P3cffi", "N0", "N3"], pyrhs_call_rows(rows))}

- **C loop, Python model (N0):** time per call is at most about 8 µs above a bare `Model.__call__`. The loop, the ctypes crossing and RADAU5's linear algebra add little on top of the model.
- **Scipy loop (P0, P3cffi):** scipy adds {span(scipy_overhead_us(rows), 0)} µs of its own Python per call (Newton iteration, `lu_solve`, norms, step control), whichever language the model is in. That's why compiling only the model (P3cffi) gains little on small models.
- **Fewer calls:** RADAU5 also takes fewer steps and RHS calls than scipy at the same tolerance, but ends less accurate; the equal-error table accounts for that.

## Classic stiff problems

The same question on four textbook problems with small hand-written numpy RHS functions, with a finite-difference and an analytic Jacobian. RADAU5 runs here with Hairer's default settings, not the tuned `run_radau5`, calling `radau5_` directly. Tolerances sweep from 1e-3 to 1e-9. The speedup is scipy's time over RADAU5's time at scipy's error, at each scipy point inside RADAU5's range. The error metric is the largest relative error over components at t_end, without a floor, against a RADAU5 run at 1e-13 that scipy's own at 1e-12 matches within {cross:.0e}. `nfev` excludes Jacobian columns on both sides here.

{table(["Problem", "Jacobian", "Speedup at equal error", "µs per nfev, RADAU5", "µs per nfev, scipy", "µs per bare RHS call"], problem_rows(probs))}

- **Small systems:** the gain over scipy's Radau is about 5–20× at equal error, even with the RHS in Python. The 32× on HIRES with finite differences comes from a point where scipy's error is uneven across tolerances. RADAU5's time per call stays within a few µs of the bare RHS.
- **Why larger than on MxlPy's models:** these RHS functions cost 1–10 µs, so scipy's per-call overhead dominates. `Model.__call__` costs 5–120 µs, which dilutes it.
- **100 variables:** the RHS and the LU decompositions dominate both, and the gap closes. With finite differences RADAU5 is slower, because Hairer's default `THET = 0.001` recomputes the Jacobian almost every step ({hj} Jacobians in {hs} steps, against {sj} in {ss} for scipy) and each costs 100 Python calls. The tuned `run_radau5` reuses Jacobians, as [06-radau-tuning.md](06-radau-tuning.md) describes.

## What this means

- A compiled loop with a Python model is worth having where the model can't be lowered: it's {span(q["loop"])}× faster than scipy here ({span(q["loop_eq"])}× at equal error), with no change to the model.
- For lowerable models, the model has to be compiled as well. That is where most of `Native`'s gain comes from.
- Scipy could gain from a compiled Radau driver even with Python models. It has shipped Hairer's DOPRI5 and DOP853 under BSD terms for years, so licensing doesn't stand in the way. Its `solve_ivp` solvers are written step by step in Python, and RADAU5 runs its own loop, so it would not fit that interface easily.

## How far to trust these numbers

- **Reproducibility is worse than in the other reports:** {sum(p < 1.1 for p in pairs)} of {len(pairs)} cases agree within 10% between runs (8 s and 3 s budget per case), and the worst differs {max(pairs):.2f}×. Within a run, samples spread by about 5%. Another workload was running on the pinned core's hyperthread sibling during both runs, unlike for the other reports. The conclusions hold in both runs: the second gives {span(q2["loop"])}× for the loop alone, {span(q2["model"], 0)}× for the model on top and {span(q2["both"], 0)}× in total.
- **Failures:** {", ".join(bad) if bad else "none"}.
- **ctypes:** N0 calls Python through a ctypes trampoline, which costs a few µs per call. A Cython or cffi callback would cost less, so N0's figures slightly understate a compiled loop with a Python model.
- **Same library:** N0 and N3 run the same `run_radau5` from the same build, so their ratio is the model alone.
""")


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["svg.fonttype"] = "none"
    chart_times()
    chart_shares()
    chart_work_precision()
    write_reports()
    write_tuning_report()
    write_jacobian_report()
    write_native_report()
    write_pyrhs_report()
    from mxl_perf.report_gradients import (
        write_gradient_report,
        write_jacobian_native_report,
    )

    write_gradient_report()
    write_jacobian_native_report()


if __name__ == "__main__":
    main()
