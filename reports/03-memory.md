# Memory

## Allocations per simulation

memray with native traces, one simulation at 1e-8. "Per RHS" includes everything the solver allocates. C1 comes from `valgrind --tool=dhat`.

| Model | Strategy | Allocations | Per RHS | Total bytes |
| --- | --- | --- | --- | --- |
| zhu2009 | P0 | 223,487 | 231.6 | 22.3 MB |
| zhu2009 | P1 | 83,466 | 83.2 | 4.6 MB |
| zhu2009 | P2 | 34,282 | 35.5 | 3.2 MB |
| zhu2009 | P3ctypes | 52,657 | 54.5 | 4.8 MB |
| zhu2009 | P3cffi | 37,185 | 38.5 | 4.0 MB |
| zhu2009 | N3 | 106 | 0.1 | 0.1 MB |
| zhu2009 | C1 (DHAT, per solve) | 15 | – | 0.105 MB |
| ebeling2026 | P0 | 50,016,469 | 2,393.8 | 5,593.0 MB |
| ebeling2026 | P1 | 18,597,428 | 887.8 | 823.1 MB |
| ebeling2026 | P2 | 1,481,585 | 71.4 | 269.5 MB |
| ebeling2026 | P3ctypes | 1,922,398 | 92.6 | 302.6 MB |
| ebeling2026 | P3cffi | 1,590,366 | 76.6 | 286.8 MB |
| ebeling2026 | N3 | 211 | 0.0 | 0.6 MB |
| ebeling2026 | C1 (DHAT, per solve) | 7 | – | 0.399 MB |

Native strategies allocate a small fixed number of blocks, outside the loop.

## Peak process memory, `ebeling2026`

| Strategy | Peak RSS | Allocated per solve (Julia) |
| --- | --- | --- |
| C1 | 5 MB | – |
| W2 | 86 MB | – |
| N3 | 523 MB | – |
| P0 | 439 MB | – |
| P2 | 577 MB | – |
| P3cffi | 441 MB | – |
| JLRadauIIA5 | 1,142 MB | 273 KB, GC 0% |
| JLFBDF | 906 MB | 800 KB, GC 0% |

Python strategies carry MxlPy's import cost, and N3 adds llvmlite to it. Julia's peak includes its compiler. Heap detail for Python: `profiles/<model>/<strategy>.memray.flamegraph.html`. CPU and allocation profiles for `ebeling2026` predate the Radau tuning.
