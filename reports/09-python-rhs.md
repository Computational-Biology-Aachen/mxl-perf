# Is it the solver or the model?

[08-native-mxlpy.md](08-native-mxlpy.md) found `Native` Radau 117–1141× faster than scipy's Radau through `Simulator`:

| Model | MN | MNreuse | MNwasm | Scipy Radau | Gain |
| --- | --- | --- | --- | --- | --- |
| lotka_volterra | 614 µs | 681 µs | 917 µs | 700.4 ms | 1141× |
| zhu2009 | 353 µs | 353 µs | 591 µs | 64.5 ms | 183× |
| poolman2000 | 1.0 ms | 886 µs | 1.4 ms | 154.3 ms | 147× |
| matuszynska2019 | 4.0 ms | 3.3 ms | 6.0 ms | 766.8 ms | 192× |
| ebeling2026 | 20.8 ms | 11.1 ms | 22.5 ms | 2.42 s | 117× |

That gain combines two changes. The integration loop moves from scipy's Python Radau to Hairer's compiled RADAU5, and the model moves from Python to compiled code. This report separates them. It adds N0, which is RADAU5 in C calling `Model.__call__` back through ctypes, the same Python function P0 hands to `solve_ivp`.

## Result

**The loop alone gives 2.9–7.5× at the same tolerance and 1.4–3.4× at equal error. Compiling the model as well gives 80–201× on top.** That makes 261–1520× in total (124–691× at equal error). Most of the gain needs both: once the loop is compiled, the Python model is nearly all that's left of the run time. The loop's share is largest on the small models, where `Model.__call__` is cheapest.

Radau on every model, rtol = atol = 1e-8, bare `solve_ivp` or `run_radau5` without `Simulator`. The loop and model columns name where each part runs.

| Model | Vars | P0: scipy loop, Python model | P3cffi: scipy loop, C model | N0: C loop, Python model | N3: C loop, C model | Loop alone (P0 / N0) | Model alone (P0 / P3cffi) | Model after loop (N0 / N3) | Both (P0 / N3) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lotka_volterra | 2 | 825.4 ms | 634.8 ms | 109.4 ms | 543 µs | 7.5× | 1.3× | 201× | 1520× |
| zhu2009 | 5 | 80.9 ms | 57.5 ms | 12.4 ms | 105 µs | 6.5× | 1.4× | 118× | 771× |
| poolman2000 | 16 | 164.9 ms | 58.6 ms | 57.3 ms | 632 µs | 2.9× | 2.8× | 91× | 261× |
| matuszynska2019 | 24 | 843.5 ms | 125.5 ms | 258.4 ms | 2.7 ms | 3.3× | 6.7× | 96× | 312× |
| ebeling2026 | 41 | 2.69 s | 245.5 ms | 737.1 ms | 9.2 ms | 3.7× | 11.0× | 80× | 294× |

## At equal error

Scipy's Radau is more accurate than RADAU5 at the same tolerance, partly because RADAU5 tightens a requested rtol less than it says (it works with `0.1 rtol^(2/3)`), so the ratios above flatter the C loop. Each ratio here is the time P0 needs to reach the error N0 or N3 reached at 1e-8, interpolated along the tolerance sweep, divided by that route's time. Error metric as in [REPORT.md](REPORT.md).

| Model | P0 error | N0 error | N3 error | Loop alone, same error (P0 / N0) | Both, same error (P0 / N3) |
| --- | --- | --- | --- | --- | --- |
| lotka_volterra | 8e-09 | 4e-07 | 4e-07 | 3.4× | 691× |
| zhu2009 | 4e-11 | 5e-09 | 5e-09 | 2.7× | 315× |
| poolman2000 | 1e-10 | 2e-08 | 2e-08 | 1.4× | 124× |
| matuszynska2019 | 5e-11 | 2e-08 | 2e-08 | 1.7× | 161× |
| ebeling2026 | 2e-09 | 8e-08 | 8e-08 | 1.8× | 147× |

## Where the time goes

Accepted steps and every RHS call, including finite-difference Jacobian columns. Scipy's `nfev` leaves those out, so its count here is `nfev + n·njev`. Time per call is the whole run divided by those calls, in µs.

| Model | Steps P0 / N0 | RHS calls P0 / N0 | `Model.__call__` alone | µs per call, P0 | P3cffi | N0 | N3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lotka_volterra | 4,165 / 1,736 | 30,130 / 15,213 | 5.0 | 27.4 | 21.1 | 7.2 | 0.04 |
| zhu2009 | 291 / 124 | 2,367 / 1,171 | 9.7 | 34.2 | 24.3 | 10.6 | 0.09 |
| poolman2000 | 307 / 136 | 3,697 / 1,687 | 26.1 | 44.6 | 15.9 | 34.0 | 0.37 |
| matuszynska2019 | 459 / 184 | 12,356 / 4,552 | 54.1 | 68.3 | 10.2 | 56.8 | 0.59 |
| ebeling2026 | 893 / 367 | 20,885 / 6,602 | 114.0 | 129.0 | 11.8 | 111.7 | 1.39 |

- **C loop, Python model (N0):** time per call is at most about 8 µs above a bare `Model.__call__`. The loop, the ctypes crossing and RADAU5's linear algebra add little on top of the model.
- **Scipy loop (P0, P3cffi):** scipy adds 14–24 µs of its own Python per call (Newton iteration, `lu_solve`, norms, step control), whichever language the model is in. That's why compiling only the model (P3cffi) gains little on small models.
- **Fewer calls:** RADAU5 also takes fewer steps and RHS calls than scipy at the same tolerance, but ends less accurate; the equal-error table accounts for that.

## Classic stiff problems

The same question on four textbook problems with small hand-written numpy RHS functions, with a finite-difference and an analytic Jacobian. RADAU5 runs here with Hairer's default settings, not the tuned `run_radau5`, calling `radau5_` directly. Tolerances sweep from 1e-3 to 1e-9. The speedup is scipy's time over RADAU5's time at scipy's error, at each scipy point inside RADAU5's range. The error metric is the largest relative error over components at t_end, without a floor, against a RADAU5 run at 1e-13 that scipy's own at 1e-12 matches within 6e-11. `nfev` excludes Jacobian columns on both sides here.

| Problem | Jacobian | Speedup at equal error | µs per nfev, RADAU5 | µs per nfev, scipy | µs per bare RHS call |
| --- | --- | --- | --- | --- | --- |
| Robertson (n=3) | finite differences | 11.4–19.1× | 2.6 | 22.9 | 1.3 |
| Robertson (n=3) | analytic | 11.2–18.8× | 2.4 | 20.8 | 1.3 |
| Van der Pol mu=1e3 (n=2) | finite differences | 12.7–15.5× | 1.7 | 20.9 | 0.7 |
| Van der Pol mu=1e3 (n=2) | analytic | 11.5–15.7× | 1.8 | 19.9 | 0.7 |
| HIRES (n=8) | finite differences | 6.0–32.3× | 4.8 | 24.1 | 2.2 |
| HIRES (n=8) | analytic | 5.3–9.0× | 3.5 | 23.0 | 2.2 |
| Brusselator 1D (n=100) | finite differences | 0.5–0.6× | 182.7 | 76.5 | 10.0 |
| Brusselator 1D (n=100) | analytic | 1.0–1.1× | 59.7 | 47.1 | 10.0 |

- **Small systems:** the gain over scipy's Radau is about 5–20× at equal error, even with the RHS in Python. The 32× on HIRES with finite differences comes from a point where scipy's error is uneven across tolerances. RADAU5's time per call stays within a few µs of the bare RHS.
- **Why larger than on MxlPy's models:** these RHS functions cost 1–10 µs, so scipy's per-call overhead dominates. `Model.__call__` costs 5–120 µs, which dilutes it.
- **100 variables:** the RHS and the LU decompositions dominate both, and the gap closes. With finite differences RADAU5 is slower, because Hairer's default `THET = 0.001` recomputes the Jacobian almost every step (91 Jacobians in 102 steps, against 25 in 216 for scipy) and each costs 100 Python calls. The tuned `run_radau5` reuses Jacobians, as [06-radau-tuning.md](06-radau-tuning.md) describes.

## What this means

- A compiled loop with a Python model is worth having where the model can't be lowered: it's 2.9–7.5× faster than scipy here (1.4–3.4× at equal error), with no change to the model.
- For lowerable models, the model has to be compiled as well. That is where most of `Native`'s gain comes from.
- Scipy could gain from a compiled Radau driver even with Python models. It has shipped Hairer's DOPRI5 and DOP853 under BSD terms for years, so licensing doesn't stand in the way. Its `solve_ivp` solvers are written step by step in Python, and RADAU5 runs its own loop, so it would not fit that interface easily.

## How far to trust these numbers

- **Reproducibility is worse than in the other reports:** 27 of 78 cases agree within 10% between runs (8 s and 3 s budget per case), and the worst differs 1.46×. Within a run, samples spread by about 5%. Another workload was running on the pinned core's hyperthread sibling during both runs, unlike for the other reports. The conclusions hold in both runs: the second gives 3.4–8.0× for the loop alone, 82–181× for the model on top and 281–1442× in total.
- **Failures:** N0 on `lotka_volterra` at 0.0001, N3 on `lotka_volterra` at 0.0001.
- **ctypes:** N0 calls Python through a ctypes trampoline, which costs a few µs per call. A Cython or cffi callback would cost less, so N0's figures slightly understate a compiled loop with a Python model.
- **Same library:** N0 and N3 run the same `run_radau5` from the same build, so their ratio is the model alone.
