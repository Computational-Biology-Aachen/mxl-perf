# Setup costs

Setup excludes the shared symbolic lowering (0.26 s on `ebeling2026`). Break-even is the number of simulations after which setup has paid for itself against MxlPy's `Simulator`.

| Strategy | zhu2009 setup | Break-even | ebeling2026 setup | Break-even |
| --- | --- | --- | --- | --- |
| P1 | 14.6 ms | 1.4 | 2.65 s | 1.6 |
| P2 | 321.1 ms | 26.1 | 1.14 s | 0.5 |
| P3cffi | 42.6 ms | 3.7 | 160.5 ms | 0.1 |
| N3 | 4.5 ms | 0.3 | 33.5 ms | 0.0 |
| JLlsoda | 3.09 s | 225.9 | – | – |
| JLRadauIIA5 | – | – | 7.98 s | 3.2 |

Julia's setup is per process: package loading (2.2 s), then compiling the solver for this model on first solve (5.8 s for `RadauIIA5` on `ebeling2026`). Installing and precompiling the packages is a separate one-off cost of a few minutes.
