# Julia

Julia runs the same generated expressions as C, with `log`, `sqrt` and `pow` returning NaN rather than throwing, so results match the other routes. It runs on one thread, with garbage collection included in the timings.

## Same method

| Model | Julia method | C1 | Julia | Julia / C1 | RHS calls C1 / Julia | Steps C1 / Julia | RHS time C1 / Julia |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lotka_volterra | lsoda | 184 µs | 409 µs | 2.22× | 3,417 / 3,363 | 1,639 / 1,617 | optimised away |
| zhu2009 | lsoda | 93 µs | 308 µs | 3.33× | 967 / 1,628 | 454 / 730 | 5 / 7 ns |
| poolman2000 | RadauIIA5 | 519 µs | 566 µs | 1.09× | 1,687 / 1,457 | 136 / 124 | 34 / 25 ns |
| matuszynska2019 | RadauIIA5 | 2.6 ms | 2.9 ms | 1.11× | 4,552 / 4,202 | 184 / 175 | 176 / 226 ns |
| ebeling2026 | RadauIIA5 | 9.1 ms | 9.3 ms | 1.02× | 6,602 / 5,193 | 367 / 336 | 284 / 356 ns |

Julia's finite-difference `RadauIIA5` takes 9.0 ms on `ebeling2026` and the automatic-differentiation default 9.3 ms, so forward differentiation is not the reason for its lead.

LSODA.jl's error does not fall steadily as the tolerance tightens on `zhu2009`, so its equal-error ratio there is rough.

## Other solvers in the suite

This table is for context only and uses different methods, so its only comparison is time to reach C1's error with C1's own method.

| Model | Solver | Time | Error | RHS calls | Time / C1 at equal error |
| --- | --- | --- | --- | --- | --- |
| lotka_volterra | Vern7 | 108 µs | 5e-08 | 5,212 | 0.40× |
| lotka_volterra | Tsit5 | 203 µs | 3e-07 | 7,611 | 0.74× |
| zhu2009 | Vern7 | 672 µs | 6e-09 | 25,812 | 7.26× |
| zhu2009 | Tsit5 | 657 µs | 4e-08 | 20,631 | 7.45× |
| poolman2000 | FBDF | 1.0 ms | 1e-08 | 1,720 | 1.79× |
| poolman2000 | Rodas5P | 1.3 ms | 2e-11 | 7,691 | outside sweep |
| matuszynska2019 | FBDF | 2.8 ms | 5e-09 | 3,418 | 0.94× |
| matuszynska2019 | Rodas5P | 11.8 ms | 5e-10 | 26,152 | 1.78× |
| ebeling2026 | FBDF | 7.2 ms | 2e-08 | 4,565 | 0.65× |
| ebeling2026 | Rodas5P | 39.4 ms | 2e-08 | 56,488 | 1.36× |
