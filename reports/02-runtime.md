# Runtime

Median per simulation at rtol = atol = 1e-8, with LSODA for `lotka_volterra` and `zhu2009` and Radau for the rest. W2 is the Node WASM pipeline, available with Radau only.

| Strategy | lotka_volterra | zhu2009 | poolman2000 | matuszynska2019 | ebeling2026 |
| --- | --- | --- | --- | --- | --- |
| P0sim | 25.8 ms | 14.0 ms | 156.9 ms | 794.0 ms | 2.47 s |
| P0 | 20.0 ms | 9.4 ms | 153.6 ms | 779.0 ms | 2.43 s |
| P1 | 7.5 ms | 3.4 ms | 77.1 ms | 339.0 ms | 775.9 ms |
| P2 | 5.9 ms | 1.7 ms | 49.5 ms | 116.6 ms | 191.7 ms |
| P3ctypes | 11.6 ms | 3.4 ms | 58.8 ms | 145.5 ms | 233.0 ms |
| P3cffi | 8.0 ms | 2.3 ms | 54.1 ms | 120.7 ms | 201.3 ms |
| C0 | 183 µs | 93 µs | 514 µs | – | – |
| C1 | 184 µs | 93 µs | 519 µs | 2.6 ms | 9.1 ms |
| C1O3 | – | – | 503 µs | 2.5 ms | 6.9 ms |
| N3 | 182 µs | 105 µs | 541 µs | 2.5 ms | 8.7 ms |
| W2 | – | – | 745 µs | 3.8 ms | 11.8 ms |
| JLlsoda | 409 µs | 308 µs | – | – | – |
| JLRadauIIA5 | – | – | 566 µs | 2.9 ms | 9.3 ms |
| JLRadauIIA5fd | – | – | 553 µs | 2.7 ms | 9.0 ms |

## Tolerance sweep

Time and final-state error.

| Model | Strategy | 0.0001 | 1e-06 | 1e-08 | 1e-10 |
| --- | --- | --- | --- | --- | --- |
| lotka_volterra | P0 | gate failed | 13.1 ms, 3e-04 | 20.0 ms, 4e-06 | 27.8 ms, 2e-09 |
| lotka_volterra | P3cffi | gate failed | 5.2 ms, 3e-04 | 8.0 ms, 4e-06 | 11.4 ms, 1e-08 |
| lotka_volterra | C1 | gate failed | 114 µs, 3e-04 | 184 µs, 4e-06 | 272 µs, 1e-08 |
| lotka_volterra | N3 | gate failed | 117 µs, 3e-04 | 182 µs, 4e-06 | 267 µs, 1e-08 |
| lotka_volterra | JLlsoda | gate failed | 276 µs, 3e-04 | 409 µs, 3e-06 | 611 µs, 7e-09 |
| zhu2009 | P0 | 2.3 ms, 2e-05 | 5.7 ms, 2e-07 | 9.4 ms, 7e-09 | 13.2 ms, 1e-10 |
| zhu2009 | P3cffi | 597 µs, 2e-05 | 1.4 ms, 2e-07 | 2.3 ms, 6e-09 | 3.3 ms, 9e-11 |
| zhu2009 | C1 | 26 µs, 2e-05 | 50 µs, 2e-07 | 93 µs, 6e-09 | 130 µs, 9e-11 |
| zhu2009 | N3 | 33 µs, 2e-05 | 57 µs, 2e-07 | 105 µs, 2e-09 | 146 µs, 7e-11 |
| zhu2009 | JLlsoda | 44 µs, 1e-05 | 139 µs, 1e-08 | 308 µs, 3e-08 | 685 µs, 1e-09 |
| poolman2000 | P0 | 34.3 ms, 4e-07 | 62.0 ms, 5e-08 | 153.6 ms, 1e-10 | 400.2 ms, 1e-12 |
| poolman2000 | P3cffi | 11.0 ms, 2e-06 | 21.1 ms, 2e-08 | 54.1 ms, 1e-10 | 138.6 ms, 1e-12 |
| poolman2000 | C1 | 154 µs, 4e-06 | 266 µs, 8e-08 | 519 µs, 2e-08 | 959 µs, 6e-10 |
| poolman2000 | N3 | 165 µs, 4e-06 | 279 µs, 8e-08 | 541 µs, 2e-08 | 977 µs, 6e-10 |
| poolman2000 | JLRadauIIA5 | 234 µs, 3e-06 | 354 µs, 7e-08 | 566 µs, 1e-08 | 1.0 ms, 3e-09 |
| matuszynska2019 | P0 | 207.7 ms, 2e-05 | 323.4 ms, 3e-08 | 779.0 ms, 5e-11 | 2.01 s, 1e-12 |
| matuszynska2019 | P3cffi | 38.6 ms, 1e-04 | 52.3 ms, 2e-08 | 120.7 ms, 5e-11 | 316.2 ms, 8e-13 |
| matuszynska2019 | C1 | 1.5 ms, 1e-05 | 1.7 ms, 7e-07 | 2.6 ms, 2e-08 | 4.6 ms, 1e-10 |
| matuszynska2019 | N3 | 1.5 ms, 1e-05 | 1.6 ms, 7e-07 | 2.5 ms, 2e-08 | 4.5 ms, 1e-10 |
| matuszynska2019 | JLRadauIIA5 | 3.3 ms, 2e-05 | 2.3 ms, 5e-07 | 2.9 ms, 1e-08 | 4.2 ms, 1e-09 |
| ebeling2026 | P0 | 439.7 ms, 2e-05 | 942.4 ms, 3e-07 | 2.43 s, 2e-09 | 6.03 s, 3e-11 |
| ebeling2026 | P3cffi | 36.9 ms, 8e-06 | 80.4 ms, 2e-07 | 201.3 ms, 2e-09 | 561.8 ms, 4e-11 |
| ebeling2026 | C1 | 4.0 ms, 4e-05 | 6.0 ms, 8e-07 | 9.1 ms, 8e-08 | 15.9 ms, 4e-09 |
| ebeling2026 | N3 | 4.1 ms, 5e-05 | 5.7 ms, 8e-07 | 8.7 ms, 8e-08 | 15.3 ms, 4e-09 |
| ebeling2026 | JLRadauIIA5 | 5.3 ms, 3e-05 | 5.9 ms, 1e-06 | 9.3 ms, 9e-08 | 18.0 ms, 3e-09 |

## CPU profiles (`perf`)

`zhu2009` uses LSODA and `ebeling2026` Radau.

| Model | Strategy | Top categories | IPC | Branch-miss rate |
| --- | --- | --- | --- | --- |
| zhu2009 | P0 | python interpreter 78%, numpy 10%, libc (malloc, memcpy) 4%, libm 2% | 3.33 | 0.2% |
| zhu2009 | P2 | python interpreter 53%, numpy 19%, other: _odepack.cpython-313-x86_64-linux-gnu.so 7%, libc (malloc, memcpy) 6% | 3.05 | 0.4% |
| zhu2009 | P3cffi | python interpreter 56%, numpy 16%, ctypes/ffi 10%, libc (malloc, memcpy) 6% | 3.06 | 0.3% |
| zhu2009 | N3 | hairer solver 50%, blas/lapack 18%, libm 16%, libc (malloc, memcpy) 7% | 3.90 | 0.2% |
| ebeling2026 | P0 | python interpreter 76%, numpy 11%, libc (malloc, memcpy) 3%, libm 2% | 3.09 | 0.9% |
| ebeling2026 | P2 | python interpreter 45%, numpy 24%, blas/lapack 10%, libc (malloc, memcpy) 5% | 1.89 | 2.1% |
| ebeling2026 | P3cffi | python interpreter 47%, numpy 23%, blas/lapack 9%, libc (malloc, memcpy) 5% | 1.93 | 1.9% |
| ebeling2026 | N3 | hairer solver 78%, libm 13%, python interpreter 0% | 3.66 | 1.6% |

Flamegraphs: `profiles/<model>/<strategy>.pyspy.svg`. Function-level counts for P0: `profiles/<model>/P0.cprofile.txt`.

## Reproducibility

180 of 183 cases agree within 10% between runs. These do not:

| Strategy | Model | Tolerance | Slower / faster |
| --- | --- | --- | --- |
| W2 | poolman2000 | 1e-08 | 2.65× |
| JLRadauIIA5 | matuszynska2019 | 0.0001 | 1.50× |
| JLFBDF | matuszynska2019 | 1e-06 | 1.45× |
