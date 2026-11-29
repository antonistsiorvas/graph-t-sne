# coPapersDBLP: prediction against measurement (ms, medians of 5 runs)

Prediction: `results/prediction_coPapersDBLP.md` (committed before the run). Measured: `results/timings_median.csv`. Error = measured / predicted - 1.

## seq, p = 1

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 913 | 600 | -34% |
|   of which mirror | 253 | 157 | -38% |
| attraction | 171 | 77 | -55% |
| tree build | 12 | 18 | +48% |
| centers of mass | 3.3 | 2.8 | -15% |
| walk | 4,192 | 3,236 | -23% |
| gradient | 6.5 | 4.6 | -29% |
| total | 5,298 | 3,939 | -26% |

## omp, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 499 | 272 | -46% |
|   of which mirror | 195 | 123 | -37% |
| attraction | 88 | 23 | -74% |
| tree build | 20 | 8.3 | -59% |
| centers of mass | 11 | 5.3 | -50% |
| walk | 706 | 705 | -0% |
| gradient | 2.6 | 2.7 | +7% |
| total | 1,327 | 1,015 | -23% |

## cilk, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 525 | 235 | -55% |
|   of which mirror | 237 | 106 | -55% |
| attraction | 83 | 22 | -73% |
| tree build | 15 | 7.1 | -52% |
| centers of mass | 1.4 | 2.1 | +49% |
| walk | 748 | 626 | -16% |
| gradient | 1.3 | 3.5 | +169% |
| total | 1,374 | 895 | -35% |

## pth, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 525 | 295 | -44% |
|   of which mirror | 195 | 134 | -31% |
| attraction | 120 | 23 | -81% |
| tree build | 23 | 9.3 | -59% |
| centers of mass | 12 | 6.8 | -46% |
| walk | 730 | 603 | -17% |
| gradient | 2.7 | 3.0 | +9% |
| total | 1,414 | 941 | -33% |
