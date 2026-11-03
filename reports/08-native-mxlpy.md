# MxlPy's `Native` integrator through `Simulator`

Each case builds a new `Simulator` and runs `simulate(500)` at rtol = atol = 1e-8. MN is the llvm backend, MNreuse adds `reuse_jacobian=True`, and MNwasm is the wasm backend, all with Radau. MNlsoda and MNwasmlsoda are the llvm and wasm backends with LSODA (SciPy's C code, vendored through mxl-solvers). Each scipy row uses the same `Simulator` path with the same method, and gain is scipy's time divided by `Native`'s.

## Integration alone

Reads the simulator's raw variables and skips all derived values. This is the fair comparison of integration: 117-1141× over scipy Radau.

### Radau

| Model | MN | MNreuse | MNwasm | Scipy Radau | Gain |
| --- | --- | --- | --- | --- | --- |
| lotka_volterra | 614 µs | 681 µs | 917 µs | 700.4 ms | 1141× |
| zhu2009 | 353 µs | 353 µs | 591 µs | 64.5 ms | 183× |
| poolman2000 | 1.0 ms | 886 µs | 1.4 ms | 154.3 ms | 147× |
| matuszynska2019 | 4.0 ms | 3.3 ms | 6.0 ms | 766.8 ms | 192× |
| ebeling2026 | 20.8 ms | 11.1 ms | 22.5 ms | 2.42 s | 117× |

### LSODA

Non-stiff models only.

| Model | MNlsoda | MNwasmlsoda | Scipy LSODA | Gain |
| --- | --- | --- | --- | --- |
| lotka_volterra | 452 µs | 763 µs | 22.8 ms | 50× |
| zhu2009 | 373 µs | 644 µs | 11.2 ms | 30× |

## Reading all results

Reads `.variables`. Results can be selected freely after a simulation, so `Native` compiles a function computing every variable, parameter, derived value, reaction, surrogate output and readout on first read. It gains 86-687× over scipy Radau, which still computes these in Python.

### Radau

| Model | MN | MNreuse | MNwasm | MN, Python outputs | Scipy Radau | Gain |
| --- | --- | --- | --- | --- | --- | --- |
| lotka_volterra | 975 µs | 1.0 ms | 1.5 ms | 3.3 ms | 669.1 ms | 687× |
| zhu2009 | 796 µs | 799 µs | 1.3 ms | 3.6 ms | 68.2 ms | 86× |
| poolman2000 | 1.8 ms | 1.7 ms | 2.3 ms | 6.4 ms | 160.5 ms | 88× |
| matuszynska2019 | 5.3 ms | 4.6 ms | 7.5 ms | 14.8 ms | 785.9 ms | 147× |
| ebeling2026 | 22.7 ms | 12.9 ms | 25.0 ms | 39.9 ms | 2.41 s | 106× |

### LSODA

| Model | MNlsoda | MNwasmlsoda | Scipy LSODA | Gain |
| --- | --- | --- | --- | --- |
| lotka_volterra | 793 µs | 1.3 ms | 26.0 ms | 33× |
| zhu2009 | 837 µs | 1.3 ms | 14.5 ms | 17× |

Compiled outputs were checked on every `mxl-models` model that runs. All 29 of them compile, and computing outputs is 6-29× faster (geometric mean 12×). Where a readout can't be compiled, outputs use the Python path and integration stays native.

The largest relative difference from the Python values is 1e-04 among values above 1e-10. These are in `phosphoglucomutase`, whose rate is a small difference of very large terms, and the absolute difference is a multiple of the rounding step of those terms.

## Where the time goes

llvm backend, default settings, median of 30, after the first compile.

| Model | Integrator alone | Build `Simulator` | `simulate` | Read `.variables` | Total | `.variables` share |
| --- | --- | --- | --- | --- | --- | --- |
| zhu2009 | 109 µs | 22 µs | 179 µs | 434 µs | 639 µs | 68% |
| poolman2000 | 759 µs | 46 µs | 816 µs | 750 µs | 1.6 ms | 46% |
| ebeling2026 | 20.3 ms | 163 µs | 20.5 ms | 2.2 ms | 22.8 ms | 9% |

## Tolerance sweep

Time and final-state error, using the metric in [REPORT.md](REPORT.md).

| Model | Strategy | 0.0001 | 1e-06 | 1e-08 | 1e-10 |
| --- | --- | --- | --- | --- | --- |
| lotka_volterra | MN | 714 µs, 1e-03 | 791 µs, 2e-05 | 975 µs, 2e-07 | 1.3 ms, 4e-09 |
| lotka_volterra | MNreuse | check failed | 820 µs, 1e-05 | 1.0 ms, 4e-07 | 1.5 ms, 2e-08 |
| lotka_volterra | MNwasm | 1.1 ms, 1e-03 | 1.3 ms, 2e-05 | 1.5 ms, 2e-07 | 2.0 ms, 4e-09 |
| zhu2009 | MN | 738 µs, 1e-06 | 765 µs, 1e-07 | 796 µs, 5e-09 | 843 µs, 1e-10 |
| zhu2009 | MNreuse | 761 µs, 4e-06 | 771 µs, 1e-07 | 799 µs, 5e-09 | 873 µs, 9e-11 |
| zhu2009 | MNwasm | 1.2 ms, 1e-06 | 1.2 ms, 1e-07 | 1.3 ms, 5e-09 | 1.3 ms, 1e-10 |
| poolman2000 | MN | 1.3 ms, 4e-06 | 1.5 ms, 2e-07 | 1.8 ms, 8e-09 | 2.3 ms, 6e-10 |
| poolman2000 | MNreuse | 1.3 ms, 4e-06 | 1.4 ms, 8e-08 | 1.7 ms, 2e-08 | 2.2 ms, 6e-10 |
| poolman2000 | MNwasm | 1.8 ms, 4e-06 | 2.1 ms, 2e-07 | 2.3 ms, 8e-09 | 2.9 ms, 6e-10 |
| matuszynska2019 | MN | 3.3 ms, 1e-05 | 3.9 ms, 2e-07 | 5.3 ms, 8e-09 | 8.5 ms, 2e-10 |
| matuszynska2019 | MNreuse | 3.3 ms, 1e-05 | 3.6 ms, 7e-07 | 4.6 ms, 2e-08 | 6.8 ms, 1e-10 |
| matuszynska2019 | MNwasm | 4.6 ms, 4e-05 | 5.4 ms, 4e-07 | 7.5 ms, 8e-09 | 12.0 ms, 2e-10 |
| ebeling2026 | MN | 8.6 ms, 3e-05 | 13.5 ms, 6e-07 | 22.7 ms, 3e-07 | 37.2 ms, 5e-09 |
| ebeling2026 | MNreuse | 7.4 ms, 5e-05 | 9.4 ms, 8e-07 | 12.9 ms, 8e-08 | 20.7 ms, 4e-09 |
| ebeling2026 | MNwasm | 9.8 ms, 3e-05 | 14.6 ms, 6e-07 | 25.0 ms, 3e-07 | 40.7 ms, 6e-09 |

## Reproducibility

95 of 96 cases agree within 10% between runs (8 s and 3 s budget per case), and the worst differs 1.13×. The only failed case is `reuse_jacobian` on `lotka_volterra` at rtol 1e-4, which misses the 1e-3 trajectory check.
