# coPapersDBLP: prediction against measurement (ms, medians of 5 runs)

Prediction: `results/prediction_coPapersDBLP_rerun.md` (recomputed after the run). Measured: `results/timings_median.csv`. Error = measured / predicted - 1.

## seq, p = 1

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 940 | 834 | -11% |
|   of which mirror | 222 | 200 | -10% |
| attraction | 221 | 70 | -68% |
| tree build | 13 | 10 | -22% |
| centers of mass | 3.2 | 2.6 | -20% |
| walk | 4,458 | 3,540 | -21% |
| gradient | 4.1 | 5.8 | +41% |
| total | 5,639 | 4,462 | -21% |

## omp, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 460 | 282 | -39% |
|   of which mirror | 183 | 126 | -31% |
| attraction | 65 | 22 | -66% |
| tree build | 14 | 9.0 | -38% |
| centers of mass | 9.0 | 5.8 | -36% |
| walk | 717 | 658 | -8% |
| gradient | 2.0 | 3.0 | +47% |
| total | 1,268 | 980 | -23% |

## cilk, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 642 | 273 | -58% |
|   of which mirror | 236 | 119 | -49% |
| attraction | 100 | 23 | -77% |
| tree build | 20 | 8.2 | -59% |
| centers of mass | 2.5 | 1.5 | -40% |
| walk | 755 | 668 | -12% |
| gradient | 1.6 | 3.8 | +145% |
| total | 1,521 | 977 | -36% |

## pth, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 617 | 299 | -52% |
|   of which mirror | 258 | 120 | -53% |
| attraction | 101 | 27 | -74% |
| tree build | 15 | 9.0 | -39% |
| centers of mass | 10 | 7.5 | -25% |
| walk | 787 | 749 | -5% |
| gradient | 2.4 | 3.3 | +36% |
| total | 1,532 | 1,094 | -29% |
