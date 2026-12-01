"""Reports 10 (gradient methods) and 11 (analytic Jacobians), called by `mxl_perf.report`.

Sources: `results/gradients/runs.jsonl` (`mxl_perf.gradients`), `results/jac_native.json`
(`mxl_perf.jac_native`) and `results/fit_backends.jsonl` (`mxl_perf.fit_backends`).
"""

from __future__ import annotations

import json
import statistics
from typing import Any

from mxl_perf.report import REPORTS, RESULTS, fmt, table

ORDER = (
    "discrete Radau",
    "discrete LSODA",
    "discrete CVODE_BDF",
    "continuous Native",
    "continuous Python",
    "forward Sundials",
    "FD Native",
)


def mib(b: float | None) -> str:
    if b is None:
        return "–"
    if b < 2**20:
        return f"{b / 2**10:.0f} KiB"
    return f"{b / 2**20:.1f} MiB"


def e(v: float | None) -> str:
    return "–" if v is None else f"{v:.0e}"


def span(vals: list[float], digits: int = 1) -> str:
    return f"{min(vals):.{digits}f}–{max(vals):.{digits}f}"


###############################################################################
# 10: gradient methods
###############################################################################


def grad_rows() -> list[dict[str, Any]]:
    path = RESULTS / "gradients/runs.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if r["method"] != "reference"]


def grad_table(rows: list[dict[str, Any]]) -> str:
    out = []
    for r in sorted(
        rows, key=lambda r: (r.get("rtol", 0) * -1, ORDER.index(r["method"]))
    ):
        if r["status"] != "ok":
            out.append(
                [r["method"], f"{r.get('rtol', '–'):.0e}", r["status"], *["–"] * 6]
            )
            continue
        tape = f"{mib(r['tape'])} ({r['steps']} steps)" if r.get("tape") else "–"
        out.append([
            r["method"], f"{r['rtol']:.0e}", fmt(r["first"]), fmt(r["forward"]),
            fmt(r["backward"]), fmt(r["forward"] + r["backward"]), mib(r["heap_peak"]),
            tape, e(r.get("err")),
        ])  # fmt: skip
    return table(
        ["Method", "rtol", "First call", "Forward", "Backward", "Warm total", "Heap peak", "Tape", "Error"],
        out,
    )  # fmt: skip


def write_gradient_report() -> None:
    rows = grad_rows()
    ok = [r for r in rows if r["status"] == "ok"]

    def pick(**kw: Any) -> list[dict[str, Any]]:
        return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]

    def get(method: str, **kw: Any) -> dict[str, Any] | None:
        hits = [r for r in pick(method=method, **kw) if r["status"] == "ok"]
        return hits[0] if hits else None

    chain_sections = []
    for n in sorted(
        {r["n"] for r in rows if r["problem"] == "chain" and "t_end" not in r}
    ):
        sel = [r for r in pick(problem="chain", n=n) if "t_end" not in r]
        p = sel[0]["n_par"]
        chain_sections.append(f"### n = {n}, P = {p}\n\n{grad_table(sel)}")
    model_sections = []
    for name in dict.fromkeys(r["problem"] for r in rows if r["problem"] != "chain"):
        sel = pick(problem=name)
        info = next((r for r in sel if "n_y" in r), {"n_y": "?", "n_par": "?"})
        model_sections.append(
            f"### {name} (n = {info['n_y']}, P = {info['n_par']})\n\n{grad_table(sel)}"
        )
    growth = []
    for r in sorted(
        (
            r
            for r in ok
            if r["problem"] == "chain" and r["n"] == 10 and r.get("rtol") == 1e-8
        ),
        key=lambda r: (ORDER.index(r["method"]), r.get("t_end", 10.0)),
    ):
        if r["method"] not in (
            "discrete Radau",
            "continuous Native",
            "FD Native",
            "forward Sundials",
        ):
            continue
        growth.append([
            r["method"], f"{r.get('t_end', 10.0):g}", r.get("steps", "–"), mib(r.get("tape")),
            mib(r["heap_peak"]), fmt(r["forward"] + r["backward"]), e(r.get("err")),
        ])  # fmt: skip

    # Headline ratios over the chain and the models, warm totals.
    bw_ratio, total_ratio = [], []
    for r in ok:
        if r["method"] != "discrete Radau":
            continue
        key = {k: r[k] for k in ("problem", "rtol") if k in r} | (
            {"n": r["n"]} if "n" in r else {}
        )
        if "t_end" in r:
            key["t_end"] = r["t_end"]
        c = [
            x
            for x in pick(method="continuous Native", **key)
            if x["status"] == "ok" and x.get("t_end") == r.get("t_end")
        ]
        if c:
            bw_ratio.append(c[0]["backward"] / r["backward"])
            total_ratio.append(
                (c[0]["forward"] + c[0]["backward"]) / (r["forward"] + r["backward"])
            )
    fd_ratio = []
    for r in ok:
        if r["method"] == "FD Native":
            d = [x for x in ok if x["method"] == "discrete Radau" and x["problem"] == r["problem"]
                 and x.get("n") == r.get("n") and x.get("rtol") == r.get("rtol") and x.get("t_end") == r.get("t_end")]  # fmt: skip
            if d:
                fd_ratio.append(
                    (r["forward"] + r["backward"])
                    / (d[0]["forward"] + d[0]["backward"])
                )
    # The tape starts with room for 256 steps and doubles (mxl-solvers grow()), so below
    # 256 steps its bytes are 256 step records.
    rec_doubles = {
        r["n_y"]: r["tape"] / 256 / 8
        for r in ok
        if r.get("tape") and r["method"] == "discrete Radau" and r["steps"] <= 256
    }
    rec_text = ", ".join(f"{v:.0f} at n = {k}" for k, v in sorted(rec_doubles.items()))
    fwd10 = get("forward Sundials", problem="chain", n=10, rtol=1e-8)
    dis10 = get("discrete Radau", problem="chain", n=10, rtol=1e-8)
    dis30 = get("discrete Radau", problem="chain", n=30, rtol=1e-8)
    cpy30 = get("continuous Python", problem="chain", n=30, rtol=1e-8)
    failed = [
        f"{r['problem']} {r.get('n', '')} {r['method']} rtol {r.get('rtol')}: {r['status']}"
        for r in rows
        if r["status"] != "ok"
    ]

    (
        REPORTS / "10-gradients.md"
    ).write_text(f"""# Gradient methods: time, memory and accuracy

Generated by `python -m mxl_perf.report` from `results/gradients/runs.jsonl` (`python -m mxl_perf.gradients results/gradients`). Each case runs in its own process, pinned to one core, with a time and memory limit.

**Problem.** The gradient of `sum(w * y(t))` w.r.t. every parameter, with random cotangents `w` (fixed seed) on all variables at 20 time points, through `adjoint_sensitivities.time_course_pullback`. The chain is an n-state chain with a dense tanh layer, P = n + n² + n parameters (rates, weights, biases), t in [0, 10]. The models come from mxl-models, w.r.t. all their parameters. atol = rtol / 100.

**Methods.**
- `discrete <solver>`: Native's discrete adjoint (#256). The forward solve records its steps (the tape), and the backward pass runs in C.
- `continuous Native`: the compiled continuous adjoint.
- `continuous Python`: the continuous adjoint in Python with Sundials.
- `forward Sundials`: forward sensitivities with n(1 + P) states.
- `FD Native`: central differences of whole Native simulations, 2P + 1 of them.

**Columns.**
- **First call:** the first pullback plus its backward pass, including code generation.
- **Forward:** a warm pullback (solve plus tape or sensitivities). **Backward:** a warm call of the pullback with `w`. Both are medians of 3–15 repeats.
- **Heap peak:** the highest heap use memray saw during one warm forward + backward, counting C mallocs and Python's allocator. It is measured from the start of that call, so imports, compiled code and caches aren't in it.
- **Tape:** bytes and steps the discrete adjoint recorded.
- **Error:** max |g − g_ref| / max |g_ref| against forward sensitivities at rtol 1e-12, or the discrete adjoint at 1e-12 where those are too large (n · P > 3000) or would silently fall back to finite differences (pfennig2024).

## Summary

- **Discrete vs continuous, both compiled:** the discrete backward pass is {span(bw_ratio)}× faster than the continuous one, and forward + backward is {span(total_ratio, 2)}× faster. The discrete forward pass costs about the same as the continuous one: it records the steps instead of a Hermite trajectory.
- **Memory:** the tape is small and doesn't depend on P. A Radau step record is about 4n doubles ({rec_text}). The tape starts with room for 256 steps and doubles when full, so every run here holds 256 records: {mib(dis10["tape"]) if dis10 else "–"} at n = 10 and {mib(dis30["tape"]) if dis30 else "–"} at n = 30, P = 960.
  - Forward sensitivities hold n(1 + P) states. At n = 10 that is {mib(fwd10["heap_peak"]) if fwd10 else "–"} of heap, against {mib(dis10["heap_peak"]) if dis10 else "–"} for the discrete adjoint.
- **Finite differences** take {span(fd_ratio, 0)}× as long as the discrete adjoint for the whole gradient (2P + 1 simulations through `Simulator`). Their memory is flat, like the adjoints'.
- **Accuracy:** at the same rtol, the discrete gradient is as close to the reference as the continuous one, or closer (see Error). Differentiating the computed solution is what makes it consistent with the loss an optimiser sees; see TODO.md #256.

## Where the time goes at large P

At n = 30, P = 960, the C solve and the backward pass take a few ms, but a warm pullback takes about 20 ms. Most of that is MxlPy's Python bookkeeping, measured with cProfile:
- `forward_sensitivities._check_names` rebuilds `variables | parameters` for every name: O(P²).
- `_chain_factors` calls `list.index` per name: O(P²).
- `_chain_factors` builds a dense P × P chain-rule matrix (7.4 MB at P = 960). That matrix is the ~7.5 MiB heap floor every method shares at n = 30, larger than the discrete tape.

Both are easy follow-ups in MxlPy: sets instead of lists, and a sparse or identity-plus-block chain matrix. The continuous Python adjoint ({fmt(cpy30["backward"]) if cpy30 else "–"} backward at n = 30, rtol 1e-8) is slow for a different reason: its products are Python callbacks.

## Chain

{(chr(10) * 2).join(chain_sections)}

## Models

On the mxl-models models at rtol 1e-6, most methods fail. Each failure's cause was traced by hand:

- **matuszynska2019:** only the discrete adjoint and finite differences give a gradient.
  - **Continuous adjoints:** both fail in the backward λ solve. In Native, RADAU5 returns `idid` −3 (step size too small); in Python, CVODE reports `CV_CONV_FAILURE`.
    - The compiled continuous adjoint reports this as "inconsistent experiments", because the solver's `idid` −3 collides with the setup error −3 in `_SETUP_ERRORS` (a misleading message).
  - **Forward sensitivities:** Sundials fails with `CV_CONV_FAILURE` at this tolerance, although the 1e-12 reference worked.
  - **Discrete vs FD:** the discrete adjoint is about 90× faster than finite differences and 100× more accurate.
- **pfennig2024** (array nodes, re-run 2026-12-01):
  - **Reference:** the discrete adjoint at 1e-12. Forward sensitivities can't be used, as sympy can't differentiate its array symbols (`light_spectrum`, `wavelength`, ...) and the forward method silently falls back to finite differences; `reference()` aborts at that fallback.
  - **Discrete adjoint:** works since its self-check (`adjoint_sensitivities._native._check_adjoint`) stopped evaluating the model at random parameters, where it is NaN everywhere. It is the most accurate method here at rtol 1e-6, and about 190× faster than finite differences.
  - **Continuous adjoints:** the compiled one works; the Python one fails, as it needs sympy's Jacobian.
  - **Forward Sundials** is finite differences through Sundials (the fallback): 15× slower than FD through Native and 50× less accurate, because Sundials' integration error at rtol 1e-6 dominates the 1e-3 difference step.
- **ebeling2026** (not re-run since the self-check fix): the discrete adjoint was rejected by `_check_adjoint`, although at the model's own parameters it agreed with central differences to 1.0e-5.
  - **Symbolic code generation:** the continuous adjoints exceeded 6 GB within 270 s. Forward sensitivities hit the 900 s limit.
  - **ebeling2026 has no reference:** the reference would have used the discrete adjoint, which the check rejects. So its finite-difference row has no error.

{(chr(10) * 2).join(model_sections)}

## Tape growth with the step count

n = 10, rtol 1e-8, the same 20 data points over longer horizons.

{table(["Method", "t_end", "Steps", "Tape", "Heap peak", "Warm total", "Error"], growth)}

Longer horizons hardly add steps here, because the chain settles to a steady state. The tape stays at its initial 256-step allocation, so the discrete adjoint's memory and time barely change. The continuous adjoint's backward pass, by contrast, grows with the horizon: 5.5 → 31.9 ms. At about 4n doubles per step, `Native.max_tape_bytes` (1 GiB by default) allows about 3.3 million steps at n = 10 and 800,000 at n = 41 (ebeling2026), far more than these models take.

## Failures

{chr(10).join(f"- {f}" for f in failed) if failed else "None."}
""")


###############################################################################
# 11: analytic Jacobians
###############################################################################


def write_jacobian_native_report() -> None:  # noqa: PLR0912
    data = json.loads((RESULTS / "jac_native.json").read_text())
    fits = [
        json.loads(line)
        for line in (RESULTS / "fit_backends.jsonl").read_text().splitlines()
    ]

    per_call = []
    for m, r in data.items():
        c_ratio = r["c_j"] / r["c_f"] if "c_j" in r else None
        per_call.append([
            m, r["n"], f"{r['native_f'] * 1e9:.0f}", f"{r['native_j'] * 1e9:.0f}",
            f"{r['c_f'] * 1e9:.0f}" if "c_f" in r else "–", f"{r['c_j'] * 1e9:.0f}" if "c_j" in r else "–",
            f"{r['native_j'] / r['native_f']:.1f}", f"{c_ratio:.1f}" if c_ratio else "–", r["n"],
            f"{r['jac_sympy']:.2f} s", f"{r['jac_llvm']:.2f} s", "yes" if r["jac_checked"] else "**no**",
        ])  # fmt: skip

    native, shares_fd, ratios = (
        [],
        [],
        {"Radau": [], "Radau reuse": [], "LSODA": [], "CVODE_BDF": []},
    )
    for m, r in data.items():
        for s in r["solves"]:
            label = s["method"] + (" reuse" if s["reuse"] else "")
            failed = s["fd_idid"] <= 0 or s["analytic_idid"] <= 0
            fd_share = (s["fd_nf"] - s["analytic_nf"]) * r["native_f"] / s["fd_s"]
            an_share = s["analytic_nj"] * r["native_j"] / s["analytic_s"]
            ratio = s["analytic_s"] / s["fd_s"]
            if not failed:
                shares_fd.append(fd_share)
                ratios[label].append(ratio)
            native.append([
                m, label, f"{s['tol']:.0e}", fmt(s["fd_s"]), fmt(s["analytic_s"]),
                f"{ratio:.2f}" if not failed else f"failed ({s['fd_idid']} / {s['analytic_idid']})",
                s["analytic_nj"], f"{fd_share:.0%}" if not failed else "–",
                f"{an_share:.0%}" if not failed else "–",
            ])  # fmt: skip

    lab, lab_ratios = [], []
    for m, r in data.items():
        for s in r.get("radau_lab", []):
            a, b = s["fd"], s["analytic"]
            ok = a["idid"] > 0 and b["idid"] > 0
            if ok:
                lab_ratios.append(b["median_s"] / a["median_s"])
            lab.append([
                m, s["setting"], f"{s['tol']:.0e}", fmt(a["median_s"]), fmt(b["median_s"]),
                f"{b['median_s'] / a['median_s']:.2f}" if ok else f"failed ({a['idid']} / {b['idid']})",
                f"{a['nstep']} / {b['nstep']}", f"{a['njac']} / {b['njac']}", a["ndec"], a["nsol"], a["nfcn"],
            ])  # fmt: skip

    sim, sim_ratios, firsts = [], [], []
    for m, r in data.items():
        for s in r.get("simulator", []):
            ok = s["finite_difference_ok"] and s["analytic_ok"]
            ratio = s["analytic_s"] / s["finite_difference_s"]
            if ok:
                sim_ratios.append(ratio)
            sim.append([
                m, s["method"], f"{s['tol']:.0e}", fmt(s["finite_difference_s"]), fmt(s["analytic_s"]),
                f"{ratio:.2f}" if ok else ("both fail" if not s["finite_difference_ok"] else "**analytic fails**"),
            ])  # fmt: skip
            if s["method"] == "Radau" and s["tol"] == 1e-6:
                firsts.append([m, fmt(s["finite_difference_first"]), fmt(s["analytic_first"]),
                               f"{s['analytic_first'] / s['finite_difference_first']:.1f}×"])  # fmt: skip

    fit_rows = []
    by = {(f["n"], f["backend"]): f for f in fits}
    for n in sorted({f["n"] for f in fits}):
        for backend in ("lm", "lm-jacobian"):
            f = by.get((n, backend))
            if not f:
                continue
            if f["status"] != "ok":
                fit_rows.append([n, f["n_par"], backend, f["status"], *["–"] * 6])
                continue
            fit_rows.append([
                n, f["n_par"], backend, n * (1 + f["n_theta"]) if backend == "lm-jacobian" else n,
                fmt(f["first_iter_s"]), fmt(f["fit_s"]), f["nfev"], f"{f['residual_norm']:.1e}",
                f"{f['max_rel_par_error']:.0e}", mib(f["wasm_memory_bytes"]),
            ])  # fmt: skip

    def med(v: list[float]) -> str:
        return f"{statistics.median(v):.2f}" if v else "–"

    (
        REPORTS / "11-analytic-jacobian.md"
    ).write_text(f"""# Why the analytic Jacobian barely speeds up Native

Generated by `python -m mxl_perf.report` from `results/jac_native.json` (`python -m mxl_perf.jac_native`) and `results/fit_backends.jsonl` (`python -m mxl_perf.fit_backends`).

**Question.** The #256 work added a compiled analytic Jacobian to Native (`jacobian_method="analytic"`). It made `Simulator` solves no faster, so finite differences (FD) stayed the default. Is that because of how MxlPy builds it (sympy, rather than mxlweb-core-style codegen)? Or would any analytic Jacobian gain little here?

**Answer.**
- **It isn't how the Jacobian is built.** Native's sympy-derived, LLVM-compiled Jacobian costs about as much per call as mxl-perf's chain-rule C codegen compiled by gcc. Both cost 3–7 RHS calls, against n for FD.
  - Raw solves with it are faster in both builds, by about the same amount: median analytic / FD time is {med(ratios["Radau"])} for Native Radau and {med(lab_ratios)} for C codegen Radau, both with the same RADAU5.
- **What limits the gain:** the solver spends only {span([s * 100 for s in shares_fd], 0)}% of its time on FD Jacobians. RADAU5's LU decompositions, Newton iterations and step control are the rest, and CVODE reuses Jacobians for many steps. A free Jacobian could save at most that share.
- **Why `Simulator` showed no gain:**
  - `Simulator`'s fixed overhead dilutes the difference.
  - Native's Jacobian check rejects ebeling2026's Jacobian. Its sampled off-trajectory states give NaN entries in the pH column, so ebeling silently falls back to FD, although on its trajectory the analytic solve is 16% faster and agrees with FD to 5e-8.
  - nguyen2026's Jacobian is NaN at the initial state (d PsbS / d Vx). The check samples states away from y0, so it passes, and every solver then fails with it.
  - The first call costs 3–14× more because of sympy differentiation.
- **mxlweb-core doesn't do this at all:** its RADAU5 always uses FD Jacobians (`radau5_wrapper.c`, `IJAC = 0`). Its codegen Jacobian is the *parameter* Jacobian for fits (`lm-jacobian`). That shows the same pattern more strongly: forward sensitivities lose to FD everywhere except the smallest problem (see below).

## Cost of one evaluation

Timed in C (`c/fn_timer.c`), at the initial state, in ns. FD costs n RHS calls per Jacobian.

{table(["Model", "n", "RHS, Native", "Jacobian, Native", "RHS, C", "Jacobian, C", "Jacobian / RHS, Native", "Jacobian / RHS, C", "FD (= n RHS)", "sympy diff", "LLVM", "Passes Native's check"], per_call)}

pfennig2024 uses `ArraySimpson`, which mxl-perf's C printer can't emit, so it has no C codegen rows.

## Native, raw solves

Native's solver entry points called directly with Native's compiled model, with the FD (0) or the analytic Jacobian, from t = 0 to t_end without output grid. Solve times are medians. "Jacobians" counts analytic Jacobian calls. "FD share" is the time FD Jacobians take in the FD solve (extra RHS calls × RHS cost / solve time), and "analytic share" the same for the analytic Jacobian. rtol = atol.

{table(["Model", "Solver", "tol", "FD", "Analytic", "Analytic / FD", "Jacobians", "FD share", "Analytic share"], native)}

Median analytic / FD: Radau {med(ratios["Radau"])}, Radau with `reuse_jacobian` {med(ratios["Radau reuse"])}, LSODA {med(ratios["LSODA"])}, CVODE_BDF {med(ratios["CVODE_BDF"])}. matuszynska2019 with LSODA fails with either Jacobian (`idid` −5), as in [08-native-mxlpy.md](08-native-mxlpy.md).

## C codegen (mxlweb-core's RADAU5 sources, gcc -O2)

The `radau_lab` harness with mxl-perf's chain-rule Jacobian (`codegen_c.jac_c`). "default" is Native's default (Hessenberg form only) and "reuse" is `reuse_jacobian=True`. The counters are RADAU5's own; `nfcn` excludes FD columns.

{table(["Model", "Setting", "tol", "FD", "Analytic", "Analytic / FD", "Steps FD / analytic", "Jacobians FD / analytic", "Decompositions", "Linear solves", "nfcn"], lab)}

Same steps and Jacobian count with either Jacobian, and the same ratios as Native's. The gain is the cheaper Jacobian and nothing else. nguyen2026 fails here too, so the NaN comes from the model's maths, not from MxlPy's codegen.

## Through `Simulator`

`Simulator(model, integrator=partial(Native, jacobian_method=...)).simulate(t_end)`, warm, 100 output steps.

{table(["Model", "Solver", "tol", "FD", "Analytic", "Analytic / FD"], sim)}

First simulation of a fresh model (Radau, 1e-6), compile included:

{table(["Model", "FD", "Analytic", "Ratio"], firsts)}

## mxlweb-core: parameter Jacobians for fits

`lm` is lmdif, with FD over the parameters (P + 1 solves per Jacobian). `lm-jacobian` is lmder, whose Jacobian is one solve of the forward-sensitivity system that `buildJacobianWat` generates, with n(1 + P) states. Both run in mxlweb-core's WASM build in node (`node/fit-backends.ts`), with RADAU5 at rtol 1e-8. The model is the tanh chain, all parameters fitted from a ±30% start.
- "First iteration" is one Jacobian plus a trial step.
- `nfev` counts lmdif's FD evaluations but not lmder's Jacobians.
- The memory column is WASM linear memory, which only grows.

{table(["n", "P", "Backend", "States solved", "First iteration", "Fit", "nfev", "Residual", "Max rel. parameter error", "WASM memory"], fit_rows)}

- **Same pattern, stronger:** the analytic parameter Jacobian wins only at n = 3. RADAU5 solves the augmented system with a dense FD Jacobian of its own: n(1 + P) RHS calls of an augmented function that costs about (1 + P)× the RHS, plus O((n(1 + P))³) decompositions. FD over the parameters costs P + 1 plain solves.
- **Breaks at n = 10:** the augmented WAT module (1210 outputs) overflows node's default stack in mxlweb-core's `wat-compiler`, which spreads the whole module into one call. These rows ran with `--stack-size=500000`. A browser can't raise the stack, so `lm-jacobian` can't run at this size on the websites.
- **Same optimum:** both backends reach the same residual at every size. At n = 10, 120 parameters can't be identified from 200 noise-free data points, so both end with the same large parameter error. That column measures identifiability, not the backends.
- **Large fits:** adjoints are the method for these; see [10-gradients.md](10-gradients.md).

## What this means

- **sympy isn't the bottleneck, except on the first call.** Native's Jacobian is as fast per call as gcc codegen. The first call costs 0.2–1.2 s of sympy differentiation, which pays off only over many solves (fits, scans).
- **Expected gain:** with analytic Jacobians, Radau and LSODA run 10–25% faster on stiff models, and CVODE stays within ±5%. That is the most any Jacobian can give with these solvers.
- **Bugs to fix before analytic can be a default:**
  - `_check_jacobian` should also check at y0 and reject NaN or inf there (nguyen2026).
  - It shouldn't reject a Jacobian over NaN entries at random off-trajectory states (ebeling2026), or it should fall back per entry.
- **Possible default:** analytic for repeated solves of one model (fits, scans), FD for single simulations.
""")
