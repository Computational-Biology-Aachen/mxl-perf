# Is automatic differentiation why Julia is sometimes faster?

**No.** With the same analytic Jacobian in both, Julia still leads on `matuszynska2019` at 1e-10, where C takes more steps and ends more accurate. The other case, `ebeling2026` at 1e-6, is a tie within noise on either Jacobian route.

The Jacobian is derived symbolically by the chain rule through the lowered assignments, and the same expressions are generated for C and Julia. It matches central differences of the C RHS to within 4e-04 (relative, at random states).

## Timing

Median of three repeats, with the tuned settings in C. The last columns compare the default Jacobian route of each (FD in C, AD in Julia) and then analytic in both.

| Model | rtol | C FD | C analytic | Julia FD | Julia AD | Julia analytic | C FD / Julia AD | C / Julia, analytic | Error C / Julia, analytic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| poolman2000 | 0.0001 | 149 µs | 138 µs | 227 µs | 233 µs | 228 µs | 0.64× | 0.61× | 4e-06 / 3e-06 |
| poolman2000 | 1e-06 | 262 µs | 249 µs | 340 µs | 348 µs | 345 µs | 0.75× | 0.72× | 8e-08 / 7e-08 |
| poolman2000 | 1e-08 | 511 µs | 499 µs | 570 µs | 568 µs | 555 µs | 0.90× | 0.90× | 2e-08 / 1e-08 |
| poolman2000 | 1e-10 | 950 µs | 933 µs | 1.0 ms | 1.0 ms | 988 µs | 0.94× | 0.94× | 6e-10 / 3e-09 |
| matuszynska2019 | 0.0001 | 1.5 ms | 1.3 ms | 2.0 ms | 2.2 ms | 1.6 ms | 0.71× | 0.84× | 7e-05 / 2e-05 |
| matuszynska2019 | 1e-06 | 1.7 ms | 1.4 ms | 2.0 ms | 2.3 ms | 1.7 ms | 0.74× | 0.82× | 7e-07 / 5e-07 |
| matuszynska2019 | 1e-08 | 2.6 ms | 2.2 ms | 2.7 ms | 2.9 ms | 2.4 ms | 0.91× | 0.92× | 2e-08 / 1e-08 |
| matuszynska2019 | 1e-10 | 4.6 ms | 4.1 ms | 3.9 ms | 4.2 ms | 3.7 ms | 1.11× | 1.09× | 1e-10 / 1e-09 |
| ebeling2026 | 0.0001 | 4.0 ms | 3.3 ms | 5.2 ms | 5.3 ms | 4.3 ms | 0.76× | 0.76× | 2e-05 / 3e-05 |
| ebeling2026 | 1e-06 | 6.0 ms | 5.1 ms | 5.7 ms | 5.9 ms | 5.1 ms | 1.01× | 0.99× | 8e-07 / 1e-06 |
| ebeling2026 | 1e-08 | 8.9 ms | 8.1 ms | 9.0 ms | 9.2 ms | 8.5 ms | 0.97× | 0.96× | 8e-08 / 9e-08 |
| ebeling2026 | 1e-10 | 15.6 ms | 14.7 ms | 17.8 ms | 18.0 ms | 17.4 ms | 0.87× | 0.85× | 4e-09 / 3e-09 |

## Equal error, analytic in both

Time for analytic C to reach Julia's error, relative to analytic Julia.

| Model | rtol | Julia error | C / Julia |
| --- | --- | --- | --- |
| poolman2000 | 1e-06 | 7e-08 | 0.78× |
| poolman2000 | 1e-08 | 1e-08 | 0.98× |
| poolman2000 | 1e-10 | 3e-09 | 0.71× |
| matuszynska2019 | 1e-06 | 5e-07 | 0.86× |
| matuszynska2019 | 1e-08 | 1e-08 | 0.95× |
| matuszynska2019 | 1e-10 | 1e-09 | 0.82× |
| ebeling2026 | 1e-06 | 1e-06 | 0.97× |
| ebeling2026 | 1e-08 | 9e-08 | 0.93× |
| ebeling2026 | 1e-10 | 3e-09 | outside sweep |

## Why the gaps remain

Counters with the analytic Jacobian, C / Julia. `Newton` is C's `NSOL` and Julia's `nnonliniter`; `Decompositions` is C's `NDEC` and Julia's `nw`.

| Model | rtol | Steps | Newton | Jacobians | Decompositions | Error | C / Julia time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| matuszynska2019 | 1e-10 | 386 / 348 | 1384 / 1250 | 142 / 70 | 191 / 257 | 1e-10 / 1e-09 | 1.09× |
| ebeling2026 | 1e-06 | 187 / 187 | 539 / 665 | 68 / 40 | 132 / 179 | 8e-07 / 1e-06 | 0.99× |
| ebeling2026 | 1e-08 | 374 / 350 | 1067 / 1121 | 74 / 36 | 180 / 297 | 8e-08 / 9e-08 | 0.96× |

- **`matuszynska2019` at 1e-10:** C takes more steps and ends about 9× more accurate. It solves a tighter problem at the same nominal tolerance.
- **`ebeling2026` at 1e-6:** steps match, and C does fewer Newton iterations and decompositions but more Jacobians. The times are within run-to-run noise.

## What the Jacobian route does change

- ForwardDiff is not an advantage for these models: Julia's FD variant takes the same iterations and is slightly faster than AD.
- An analytic Jacobian speeds up both languages, because each Jacobian costs less than n RHS calls. The gain is largest on stiff models with many Jacobians.
- Cheap Jacobians don't make Hairer's old `THET = 0.001` worthwhile: each recomputation also costs a Hessenberg reduction and new decompositions, so it remains slower on `ebeling2026`.

The analytic Jacobian is only in the `radau_lab` harness, not in `run_radau5`.
