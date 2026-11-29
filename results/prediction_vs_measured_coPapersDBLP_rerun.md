# coPapersDBLP: prediction against measurement (ms, medians of 5 runs)

Prediction: `results/prediction_coPapersDBLP_rerun.md` (recomputed after the run). Measured: `results/timings_median.csv`. Error = measured / predicted - 1.

## seq, p = 1

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 848 | 600 | -29% |
|   of which mirror | 212 | 157 | -26% |
| attraction | 145 | 77 | -47% |
| tree build | 12 | 18 | +53% |
| centers of mass | 2.5 | 2.8 | +10% |
| walk | 3,915 | 3,236 | -17% |
| gradient | 4.6 | 4.6 | +1% |
| total | 4,926 | 3,939 | -20% |

## omp, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 432 | 272 | -37% |
|   of which mirror | 184 | 123 | -33% |
| attraction | 74 | 23 | -69% |
| tree build | 15 | 8.3 | -46% |
| centers of mass | 9.4 | 5.3 | -44% |
| walk | 722 | 705 | -2% |
| gradient | 2.0 | 2.7 | +35% |
| total | 1,255 | 1,015 | -19% |

## cilk, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 514 | 235 | -54% |
|   of which mirror | 179 | 106 | -41% |
| attraction | 91 | 22 | -76% |
| tree build | 17 | 7.1 | -59% |
| centers of mass | 1.9 | 2.1 | +7% |
| walk | 742 | 626 | -16% |
| gradient | 1.0 | 3.5 | +245% |
| total | 1,367 | 895 | -35% |

## pth, p = 12

| phase | predicted | measured | error |
|---|---|---|---|
| P (incl. mirror) | 409 | 295 | -28% |
|   of which mirror | 164 | 134 | -18% |
| attraction | 62 | 23 | -62% |
| tree build | 14 | 9.3 | -34% |
| centers of mass | 9.6 | 6.8 | -30% |
| walk | 696 | 603 | -13% |
| gradient | 2.2 | 3.0 | +38% |
| total | 1,194 | 941 | -21% |
