# Seeing a Graph: the t-SNE Gradient with Barnes–Hut, in Parallel

Parallel & Distributed Computer Systems 2026, Homework 1.

**The full assignment is in [assignment/README.md](assignment/README.md).**

## The assignment in short

The input is a large sparse graph and a point $y_i$ in the plane for each node.
At those points, compute one gradient of the t-SNE objective,
$4(F^{\mathrm{attr}} - F^{\mathrm{rep}})$, in four steps:

1. From the adjacency matrix $W$, compute the probabilities $P$. For each node,
   find $\beta_i$ by bisection so that the row has perplexity $\min(u, d_i)$,
   then symmetrize.
2. Compute the attraction $F^{\mathrm{attr}}$ along the edges, which is a
   sparse × dense product.
3. Build a quadtree of the points and use a Barnes–Hut walk to compute the
   repulsion $F^{\mathrm{rep}}$ and the normalization $Z$ over all pairs.
4. Assemble the gradient.

The parameters are $u = 10$ and $\theta = 0.5$. There are four versions:
**sequential, OpenMP, OpenCilk and Pthreads**, and all four must agree. Each phase
is timed against the number of threads and across three graphs (`k49_norm_10NN`,
`com-Amazon`, `coPapersDBLP`). The time of each phase on `coPapersDBLP` is
predicted before it is run. For `k49_norm_10NN`, Barnes–Hut is also compared with
the direct $O(n^2)$ repulsion.

## Where each implementation is

All the math is in one file, [src/tsne.c](src/tsne.c), shared by every version.
Each version is a short driver that runs the same phases in the same order and
differs only in how it splits the loops among threads:

| version    | file                     | executable | how the loops are split |
|------------|--------------------------|------------|-------------------------|
| sequential | [src/seq.c](src/seq.c)   | `./seq`    | plain `for` loops on one thread |
| OpenMP     | [src/omp.c](src/omp.c)   | `./omp`    | `#pragma omp parallel for`: `schedule(dynamic, 256)` for loops of uneven cost, `schedule(static)` for the rest |
| OpenCilk   | [src/cilk.c](src/cilk.c) | `./cilk`   | `cilk_for`; work stealing balances loops of uneven cost |
| Pthreads   | [src/pth.c](src/pth.c)   | `./pth`    | `run(n, func)`: thread $t$ gets the block $[tn/p, (t+1)n/p)$. `run_dynamic`: threads take chunks of 256 from a shared counter |

The loops of uneven cost are the rows of $P$, the attraction, the centers of
mass, the walk and the direct sum. In every version they are scheduled in chunks, not in equal
blocks.

## Build and run

```bash
bash env/setup.sh                    # once: gcc, OpenCilk, matio (Ubuntu 24.04 / WSL)
make                                 # builds seq, omp, cilk, pth

./seq data/k49_norm_10NN             # sequential
OMP_NUM_THREADS=4 ./omp  data/k49_norm_10NN
CILK_NWORKERS=4   ./cilk data/k49_norm_10NN
PTH_NUM_THREADS=4 ./pth  data/k49_norm_10NN

./seq data/k49_norm_10NN 0 direct    # also the direct O(n^2) repulsion
./seq data/com-Amazon 9              # quadtree depth L = 9 instead of the default
```

Each run prints the time of each phase and the errors against
`data/<graph>-ref.mat`. It saves $\beta$, $F^{\mathrm{attr}}$,
$F^{\mathrm{rep}}$, $Z$ and the gradient to `results/<graph>-<version>.mat`.

## Where the report's numbers come from

All timings come from one benchmark session ([scripts/bench.sh](scripts/bench.sh)):
4 versions, $p = 1, 2, 4, 8, 12$, 3 graphs, 5 runs each.

- [results/timings.txt](results/timings.txt): the raw runs, one `TIME` line per
  run, with the time of every phase in seconds.
- [results/timings_median.csv](results/timings_median.csv): the median, min and
  max over the 5 runs for each graph, version and $p$. It is made from
  `timings.txt` by [scripts/summarize.py](scripts/summarize.py). The timing table
  and most figures read from this file.

| in the report | data | made by |
|---|---|---|
| Accuracy table ($\beta$, $F^{\mathrm{attr}}$, $F^{\mathrm{rep}}$, $Z$ errors) | [results/accuracy.txt](results/accuracy.txt) | [scripts/accuracy.sh](scripts/accuracy.sh) |
| Time per phase table (sequential and 12 threads) | [results/timings_median.csv](results/timings_median.csv) | [scripts/summarize.py](scripts/summarize.py) |
| Prediction vs measured table (`coPapersDBLP`) | [results/prediction_coPapersDBLP.csv](results/prediction_coPapersDBLP.csv), [results/prediction_vs_measured_coPapersDBLP.md](results/prediction_vs_measured_coPapersDBLP.md) | [scripts/predict.py](scripts/predict.py), [scripts/compare.py](scripts/compare.py) |
| Figure 1: walk time against $L$ | [results/depth_sweep_seq.txt](results/depth_sweep_seq.txt) | [scripts/depth_sweep.sh](scripts/depth_sweep.sh), [scripts/plot.py](scripts/plot.py) |
| Figures 2–4: time per phase, speedup, scaling across graphs | [results/timings_median.csv](results/timings_median.csv) | [scripts/plot.py](scripts/plot.py) |
| Barnes–Hut vs direct sum | `direct` column of `timings_median.csv`; [results/crossover_p1.txt](results/crossover_p1.txt), [results/crossover_p12.txt](results/crossover_p12.txt) | `./seq ... direct`, [src/crossover.c](src/crossover.c) |
| Agreement of the four versions | [results/agreement.txt](results/agreement.txt) | [src/agree.c](src/agree.c) |
| Embedding figure | [results/embed_k49_norm_10NN.txt](results/embed_k49_norm_10NN.txt) | [src/embed.c](src/embed.c), [scripts/plot_embedding.py](scripts/plot_embedding.py) |

Older or side runs that the report compares against:
- [results/timings_previous.txt](results/timings_previous.txt): the earlier benchmark.
- [results/timings_omp_active.txt](results/timings_omp_active.txt) and
  [results/omp_wait_policy.txt](results/omp_wait_policy.txt): OpenMP with spinning threads.
- [results/timings_pth_static.txt](results/timings_pth_static.txt): the full
  benchmark from before `run_dynamic` (commit `b93afbd`). Its `pth` lines use
  static blocks for all loops.

## Repository layout

### `assignment/`
- [README.md](assignment/README.md): the assignment statement.

### `src/`: the C code

The shared code:

- [tsne.h](src/tsne.h) / [tsne.c](src/tsne.c): all the math, one function per
  row or per point, so that every driver can split the loops its own way.
  - `cond_row`: one row of $P$. It finds $\beta_i$ by bisection on the entropy
    and returns the conditional probabilities $p_{j|i}$.
  - `build_mirror`: for each nonzero $(i, j)$, the position of $(j, i)$. The
    symmetrization $p_{ij} = (p_{j|i} + p_{i|j}) / 2n$ uses it.
  - `attr_row`: the attraction on point $i$, which is row $i$ of
    $(D - A)\,Y^{\mathsf T}$.
  - The fixed-depth quadtree (`quadtree_t`, `tree_depth`, `tree_init`,
    `point_leaf`, `cell_mass`). The bounding square is cut into a
    $2^L \times 2^L$ grid of leaves and every level is kept as a plain array.
    The points are counting-sorted into the leaves, and the center of mass of
    each cell is summed from its 4 children.
  - `rep_point`: the Barnes–Hut walk for one point. It is a short recursion
    that uses the cell diagonal in the criterion and skips the point itself at
    the leaves. It returns the unnormalized repulsion and the point's share of $Z$.
  - `rep_direct_point`: the direct $O(n^2)$ repulsion for one point.
  - `rel_err` and `now`: the error measure and a wall-clock timer.
- [driver.h](src/driver.h) / [driver.c](src/driver.c): what the four drivers
  share. They read the input, allocate the arrays, check the results against
  the reference, print the times and save the results.
- [save.c](src/save.c): writes and reads the results as MAT files with the same
  variable names as `<graph>-ref.mat`.
- [data.h](src/data.h) / [data.c](src/data.c): the course's starter reader for
  the `.mat` files, unchanged.

The four versions: [seq.c](src/seq.c), [omp.c](src/omp.c),
[cilk.c](src/cilk.c) and [pth.c](src/pth.c) (see the table above).

Small programs that produce the measurements for the report (`make <name>`):

- [agree.c](src/agree.c): checks that the four versions agree by comparing each
  `results/<graph>-{omp,cilk,pth}.mat` with the `-seq.mat` file.
- [crossover.c](src/crossover.c): finds below what $n$ the direct sum is faster
  than Barnes–Hut, by timing both on the first $m$ points.
- [count_terms.c](src/count_terms.c): counts the cells and points each point
  visits in the walk.
- [count_bisection.c](src/count_bisection.c): counts how many rows need the
  bisection and how many entropy evaluations each one takes.
- [block_nnz.c](src/block_nnz.c): counts the nonzeros in each of $p$ equal
  blocks of rows. This is the reason the rows are scheduled in chunks.
- [mirror_compare.c](src/mirror_compare.c): compares the first version of the
  mirror table (a binary search per entry) with `build_mirror`.
- [embed.c](src/embed.c): the optional part. It iterates the gradient from
  $Y_0$ to draw the embedding.

### `scripts/`: benchmarks, prediction, plots
- [bench.sh](scripts/bench.sh): runs every version for $p = 1, 2, 4, 8, 12$,
  5 times each, and appends the times to `results/timings.txt`.
- [accuracy.sh](scripts/accuracy.sh): writes the errors against the reference
  to `results/accuracy.txt`.
- [depth_sweep.sh](scripts/depth_sweep.sh): measures the walk time against the
  quadtree depth $L$.
- [summarize.py](scripts/summarize.py): turns `results/timings.txt` into
  medians in `results/timings_median.csv`.
- [predict.py](scripts/predict.py): predicts each phase on `coPapersDBLP` from
  the `com-Amazon` runs.
- [compare.py](scripts/compare.py): compares the prediction with the
  measurement.
- [plot.py](scripts/plot.py): makes the report figures in `report/figs/`.
- [plot_embedding.py](scripts/plot_embedding.py): plots the output of `embed`.

### `results/`: the data behind every table and figure
- `<graph>-{seq,omp,cilk,pth}.mat`: $\beta$, $F^{\mathrm{attr}}$,
  $F^{\mathrm{rep}}$, $Z$ and the gradient for each graph and version.
- `timings.txt` (raw runs) and `timings_median.csv` (medians).
- `accuracy.txt` and `agreement.txt`: the errors against the reference, and
  whether the versions agree.
- `prediction_coPapersDBLP*` and `prediction_vs_measured_coPapersDBLP*`: the
  prediction and how it compares with the measurement.
- `crossover_p*.txt`, `depth_sweep_seq.txt`, `terms_per_point.txt`,
  `bisection_count.txt`, `block_nnz.txt`, `mirror_compare.txt` and
  `omp_wait_policy.txt`: the outputs of the programs and scripts above.
- `machine.txt`: the processor, memory and compilers used.

### `report/`
- [report.md](report/report.md): the report.
- `figs/`: its figures, made by `scripts/plot.py` and `scripts/plot_embedding.py`.

### Other folders and files
- `data/`: the three graphs (`<graph>.mat`), the points where the gradient is
  computed (`<graph>-Y0.mat`) and the reference results (`<graph>-ref.mat`).
- `starter/`: the course's starter code. `readdata` prints a summary of a graph.
- `env/setup.sh` and `.devcontainer/`: install the tools locally or in a Codespace.
- `figures/`: the MNIST images used in the assignment.
- [Makefile](Makefile): `make` builds the four versions, and `make <name>`
  builds each measurement program.
