# What made Julia's Radau faster

## Causes

1. **Jacobian recomputation, the main cause.** Hairer's default `THET = 0.001` recomputes the Jacobian on most steps, and each numerical Jacobian costs n RHS calls. Julia reuses it while Newton converges quickly. Newton iteration counts are close, so this accounts for most of the gap in RHS calls on `ebeling2026`.
2. **A wrapper bug.** `run_radau5` wrote `NMAX` into `IWORK(1)`, the Hessenberg switch, instead of `IWORK(2)`. Every run used Hessenberg reduction by accident, and the requested step limit was ignored in favour of the default 100,000. The reduction costs a lot with a fresh Jacobian on most steps, and pays off once Jacobians are reused.
3. **Compiler flags.** Julia compiles for the local CPU. `-O3 -march=native` speeds up the C code on `ebeling2026` by about a quarter, and helps much less on the smaller models.
4. **Not the language.** One RHS call costs about the same in both.

### Solver counters at rtol = 1e-8

Before tuning, then after (`nfcn` excludes Jacobian evaluations):

```
## hess=1
poolman2000      1e-08     0.631 ms err 8.4e-09 nfcn   1095 njac   85 acc  121 rej   1 ndec  129 nsol   323 idid 1
matuszynska2019  1e-08     3.314 ms err 8.1e-09 nfcn   2123 njac  172 acc  179 rej   3 ndec  199 nsol   648 idid 1
ebeling2026      1e-08    16.684 ms err 2.7e-07 nfcn   2948 njac  289 acc  339 rej  11 ndec  325 nsol   869 idid 1
## hess=1 thet=0.05 nit=10 quot2=1.5 growth=8
poolman2000      1e-08     0.514 ms err 1.7e-08 nfcn   1335 njac   22 acc  135 rej   3 ndec   71 nsol   398 idid 1
matuszynska2019  1e-08     2.610 ms err 1.6e-08 nfcn   2344 njac   92 acc  183 rej   0 ndec  122 nsol   720 idid 1
ebeling2026      1e-08     8.919 ms err 7.8e-08 nfcn   3568 njac   74 acc  366 rej   8 ndec  180 nsol  1067 idid 1
```

Julia:

```
poolman2000 nf=1457 nw=117 nsolve=863 njacs=14 nnonliniter=367 nnonlinconvfail=2 accept=123 reject=5
matuszynska2019 nf=4202 nw=180 nsolve=1675 njacs=74 nnonliniter=748 nnonlinconvfail=20 accept=174 reject=5
ebeling2026 nf=5193 nw=297 nsolve=2593 njacs=36 nnonliniter=1121 nnonlinconvfail=6 accept=335 reject=15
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

| Model | rtol | C1 before | Julia | C1 after | C1 / Julia | N3 / Julia | C1O3 / Julia | RHS calls before / after / Julia |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| poolman2000 | 0.0001 | 185 µs, 4e-06 | 234 µs, 3e-06 | 154 µs, 4e-06 | 0.66× | 0.70× | 0.64× | 746 / 548 / 637 |
| poolman2000 | 1e-06 | 344 µs, 2e-07 | 354 µs, 7e-08 | 266 µs, 8e-08 | 0.75× | 0.79× | 0.74× | 1,355 / 897 / 934 |
| poolman2000 | 1e-08 | 638 µs, 8e-09 | 566 µs, 1e-08 | 519 µs, 2e-08 | 0.92× | 0.95× | 0.89× | 2,455 / 1,687 / 1,457 |
| poolman2000 | 1e-10 | 1.1 ms, 6e-10 | 1.0 ms, 3e-09 | 959 µs, 6e-10 | 0.94× | 0.96× | 0.91× | 4,137 / 3,195 / 2,493 |
| matuszynska2019 | 0.0001 | 1.5 ms, 1e-05 | 3.3 ms, 2e-05 | 1.5 ms, 1e-05 | 0.46× | 0.46× | 0.44× | 2,687 / 2,661 / 3,610 |
| matuszynska2019 | 1e-06 | 2.0 ms, 3e-07 | 2.3 ms, 5e-07 | 1.7 ms, 7e-07 | 0.74× | 0.72× | 0.70× | 3,577 / 2,946 / 3,608 |
| matuszynska2019 | 1e-08 | 3.4 ms, 8e-09 | 2.9 ms, 1e-08 | 2.6 ms, 2e-08 | 0.90× | 0.87× | 0.85× | 6,251 / 4,552 / 4,202 |
| matuszynska2019 | 1e-10 | 6.2 ms, 2e-10 | 4.2 ms, 1e-09 | 4.6 ms, 1e-10 | 1.11× | 1.07× | 1.07× | 11,886 / 7,942 / 5,781 |
| ebeling2026 | 0.0001 | 5.2 ms, 2e-05 | 5.3 ms, 3e-05 | 4.0 ms, 4e-05 | 0.76× | 0.77× | 0.60× | 4,478 / 3,235 / 3,507 |
| ebeling2026 | 1e-06 | 9.0 ms, 6e-07 | 5.9 ms, 1e-06 | 6.0 ms, 8e-07 | 1.01× | 0.97× | 0.78× | 7,931 / 4,583 / 3,826 |
| ebeling2026 | 1e-08 | 16.8 ms, 3e-07 | 9.3 ms, 9e-08 | 9.1 ms, 8e-08 | 0.98× | 0.94× | 0.75× | 14,797 / 6,602 / 5,193 |
| ebeling2026 | 1e-10 | 29.1 ms, 6e-09 | 18.0 ms, 3e-09 | 15.9 ms, 4e-09 | 0.88× | 0.85× | 0.67× | 25,078 / 10,940 / 8,659 |

### At equal error

Time to reach Julia's error at each tolerance, relative to Julia.

| Model | rtol | Julia error | C1 / Julia | N3 / Julia | C1O3 / Julia |
| --- | --- | --- | --- | --- | --- |
| poolman2000 | 1e-06 | 7e-08 | 0.81× | 0.85× | 0.79× |
| poolman2000 | 1e-08 | 1e-08 | 0.99× | 1.03× | 0.96× |
| poolman2000 | 1e-10 | 3e-09 | 0.71× | 0.73× | 0.68× |
| matuszynska2019 | 1e-06 | 5e-07 | 0.77× | 0.75× | 0.74× |
| matuszynska2019 | 1e-08 | 1e-08 | 0.93× | 0.89× | 0.88× |
| matuszynska2019 | 1e-10 | 1e-09 | 0.85× | 0.82× | 0.81× |
| ebeling2026 | 1e-06 | 1e-06 | 0.99× | 0.95× | 0.78× |
| ebeling2026 | 1e-08 | 9e-08 | 0.96× | 0.92× | 0.73× |
| ebeling2026 | 1e-10 | 3e-09 | outside sweep | outside sweep | outside sweep |

## Accuracy cost

Part of the speed comes from reusing Jacobians, which can mislead the error estimate. Tuning on the three benchmark models looked fine, but a check on every lowerable `mxl-models` model showed large errors: `salvatori2022` reached about 1e-1 at rtol 1e-6 without the growth limit, hence the limit. Summary against Hairer's settings without Hessenberg, over t = 0–500. Time and error are ratios to that baseline:

```
hairer                                   1e-06 time geo 1.00 worst 1.00 | err ratio geo 1.00 worst 1 [zaks2012:3e-05 zhu_2005:4e-11 zhu_2009:1e-07] fails []
hairer                                   1e-08 time geo 1.00 worst 1.00 | err ratio geo 1.00 worst 1 [zaks2012:1e-07 zhu_2005:2e-11 zhu_2009:5e-09] fails []
hess=1                                   1e-06 time geo 0.93 worst 1.17 | err ratio geo 1.03 worst 6 [davis2017:2e-07 zhu_2005:7e-11 saadat2021:6e-13] fails []
hess=1                                   1e-08 time geo 0.94 worst 1.14 | err ratio geo 1.03 worst 6 [elowitz2000_repressilator:2e-07 ebeling_2026:3e-07 saadat2021:6e-13] fails []
hess=1,thet=0.05,nit=10                  1e-06 time geo 0.88 worst 1.32 | err ratio geo 3.34 worst 1289392 [sird:5e-03 sir:8e-03 salvatori2022:1e-01] fails []
hess=1,thet=0.05,nit=10                  1e-08 time geo 0.88 worst 1.20 | err ratio geo 2.93 worst 78431 [zaks2012:1e-05 zhu_2005:8e-08 salvatori2022:2e-04] fails []
hess=1,thet=0.05,nit=10,quot2=1.5,growth=8 1e-06 time geo 0.93 worst 1.25 | err ratio geo 1.52 worst 37 [sird:1e-03 matuszynska2016_npq:2e-05 lam2026:3e-07] fails []
hess=1,thet=0.05,nit=10,quot2=1.5,growth=8 1e-08 time geo 0.94 worst 1.27 | err ratio geo 1.34 worst 51 [selkov1968_glycolysis_oscillator:9e-07 sird:6e-05 tripartite_dynamics:1e-06] fails []
```

The tuned settings are the last two lines. Error rises by a geometric mean of 1.3–1.5×, with a worst case of 37–51×, mainly on small models such as `sird`. Time on these mostly small models improves by only 6–7% on average, and small models can get slower.

Julia's default has the same weakness and no growth limit (model, tolerance, status, error, accepted steps, Jacobians):

```
salvatori2022 1.0e-6 Success err 0.03558698761337765 acc 36 jac 2
salvatori2022 1.0e-8 Success err 2.384021520521455e-8 acc 72 jac 2
matuszynska2016_npq 1.0e-6 Success err 5.483325661043442e-7 acc 86 jac 75
matuszynska2016_npq 1.0e-8 Success err 9.81011066572669e-9 acc 153 jac 71
sir 1.0e-6 Success err 0.00011081355025789263 acc 28 jac 3
sir 1.0e-8 Success err 0.0008469237500562625 acc 53 jac 2
zaks2012 1.0e-6 Success err 1.4066531714500041e-5 acc 94 jac 35
zaks2012 1.0e-8 Success err 2.5225687632681544e-7 acc 183 jac 37
lam2026 1.0e-6 Success err 5.270084602043227e-7 acc 22 jac 3
lam2026 1.0e-8 Success err 4.904068871417422e-8 acc 42 jac 2
tripartite_dynamics 1.0e-6 Success err 3.48191748421533e-5 acc 262 jac 5
tripartite_dynamics 1.0e-8 Success err 1.0766205099204052e-5 acc 545 jac 3
```
