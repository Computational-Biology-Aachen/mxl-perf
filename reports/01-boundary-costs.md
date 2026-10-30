# Boundary costs

## Microbenchmarks

Nanoseconds per operation, by state size. An empty Python function call costs 17 ns, an empty C call 53 ns through ctypes and 75 ns through cffi.

| Operation | n=2 | n=5 | n=16 | n=24 | n=41 |
| --- | --- | --- | --- | --- | --- |
| ctypes_full_crossing | 1746 | 1757 | 1758 | 1747 | 1842 |
| cffi_full_crossing | 799 | 842 | 807 | 809 | 824 |
| numba_full_crossing | 324 | 321 | 330 | 326 | 332 |
| np_empty | 111 | 118 | 118 | 114 | 122 |
| np_copy | 108 | 113 | 114 | 110 | 119 |
| y_ctypes_data_attr | 518 | 526 | 540 | 513 | 531 |
| ffi_from_buffer | 198 | 201 | 204 | 202 | 208 |
| tuple_to_array | 213 | 265 | 410 | 495 | 705 |
| iterate_array_to_floats | 335 | 396 | 571 | 698 | 949 |
| dict_zip_values | 521 | 641 | 1023 | 1343 | 1885 |

A full crossing does not grow with state size. Only routes that build or unpack Python objects (`tuple_to_array`, `iterate_array_to_floats`, `dict_zip_values`) scale with n, and MxlPy's dict path pays for those.

## Where the time goes

Callback time is measured around each RHS call. Call counts include numerical Jacobians, which `nfev` from scipy's Radau leaves out: on `ebeling2026` it reports 7,437 when the callback really runs 20,894 times.

| Model | Strategy | RHS calls | Total | In callback | Outside | Callback share | Per call |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zhu2009 | P0 | 965 | 9.0 ms | 7.2 ms | 1.8 ms | 80% | 7.47 µs |
| zhu2009 | P1 | 1,003 | 3.4 ms | 1.8 ms | 1.6 ms | 52% | 1.76 µs |
| zhu2009 | P2 | 967 | 1.8 ms | 452 µs | 1.3 ms | 25% | 0.47 µs |
| zhu2009 | P3ctypes | 967 | 3.4 ms | 1.9 ms | 1.5 ms | 57% | 1.99 µs |
| zhu2009 | P3cffi | 967 | 2.5 ms | 1.0 ms | 1.5 ms | 42% | 1.07 µs |
| ebeling2026 | P0 | 20,894 | 2.43 s | 2.17 s | 265.2 ms | 89% | 103.67 µs |
| ebeling2026 | P1 | 20,947 | 803.2 ms | 577.0 ms | 226.2 ms | 72% | 27.54 µs |
| ebeling2026 | P2 | 20,757 | 196.8 ms | 22.0 ms | 174.8 ms | 11% | 1.06 µs |
| ebeling2026 | P3ctypes | 20,752 | 243.0 ms | 61.0 ms | 182.0 ms | 25% | 2.94 µs |
| ebeling2026 | P3cffi | 20,752 | 216.0 ms | 36.1 ms | 179.9 ms | 17% | 1.74 µs |

![Time inside and outside the callback](shares.svg)

## Check against microbenchmarks

Predicted callback time is `calls × (crossing + native RHS)`. Gaps over 10% are flagged. The measured figure also contains the timing wrapper and the Python call around it.

| Model | Strategy | Predicted | Measured | Gap | Status |
| --- | --- | --- | --- | --- | --- |
| zhu2009 | P3ctypes | 1.7 ms | 1.9 ms | 11% | **flagged** |
| zhu2009 | P3cffi | 819 µs | 1.0 ms | 21% | **flagged** |
| zhu2009 | P2 | 315 µs | 452 µs | 30% | **flagged** |
| ebeling2026 | P3ctypes | 44.1 ms | 61.0 ms | 28% | **flagged** |
| ebeling2026 | P3cffi | 23.0 ms | 36.1 ms | 36% | **flagged** |
| ebeling2026 | P2 | 12.8 ms | 22.0 ms | 42% | **flagged** |
