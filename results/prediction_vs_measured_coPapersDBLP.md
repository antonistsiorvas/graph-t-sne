# coPapersDBLP: prediction against measurement (ms, medians of 5 runs)

Prediction: `results/prediction_coPapersDBLP.md` (committed before the run). Measured: `results/timings_median.csv`. Error = measured / predicted - 1.

## seq, p = 1

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 913 | 834 | -9% |
|   of which mirror | 253 | 200 | -21% |
| attraction | 171 | 70 | -59% |
| tree build | 12 | 10 | -17% |
| centers of mass | 3.3 | 2.6 | -22% |
| walk | 4,192 | 3,540 | -16% |
| gradient | 6.5 | 5.8 | -11% |
| total | 5,298 | 4,462 | -16% |

## omp, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 499 | 282 | -44% |
|   of which mirror | 195 | 126 | -35% |
| attraction | 88 | 22 | -75% |
| tree build | 20 | 9.0 | -55% |
| centers of mass | 11 | 5.8 | -45% |
| walk | 706 | 658 | -7% |
| gradient | 2.6 | 3.0 | +16% |
| total | 1,327 | 980 | -26% |

## cilk, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 525 | 273 | -48% |
|   of which mirror | 237 | 119 | -50% |
| attraction | 83 | 23 | -72% |
| tree build | 15 | 8.2 | -45% |
| centers of mass | 1.4 | 1.5 | +9% |
| walk | 748 | 668 | -11% |
| gradient | 1.3 | 3.8 | +197% |
| total | 1,374 | 977 | -29% |

## pth, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 525 | 299 | -43% |
|   of which mirror | 195 | 120 | -39% |
| attraction | 120 | 27 | -78% |
| tree build | 23 | 9.0 | -60% |
| centers of mass | 12 | 7.5 | -40% |
| walk | 730 | 749 | +3% |
| gradient | 2.7 | 3.3 | +19% |
| total | 1,414 | 1,094 | -23% |
