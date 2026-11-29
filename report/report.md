---
title: "Seeing a Graph: the t-SNE Gradient with Barnes–Hut, in Parallel"
subtitle: "Parallel & Distributed Computer Systems 2026 — Homework 1"
author: "Antonios Tsiorvas, AEM 11379 — code and data: <https://github.com/antonistsiorvas/graph-t-sne>"
---

# 1. What is computed

For a graph with affinity matrix $W$, t-SNE places node $i$ at $y_i \in \mathbb{R}^2$ to
minimize $\mathrm{KL}(P\Vert Q)$. Its gradient,
$\partial C/\partial y_i = 4(F^{\mathrm{attr}}_i - F^{\mathrm{rep}}_i)$, splits into an
attraction along the edges, $F^{\mathrm{attr}} = (D-A)Y^{\mathsf T}$ with
$A_{ij} = p_{ij}(1+d_{ij}^2)^{-1}$ on the pattern of $W$ (a sparse × dense product,
$O(\mathrm{nnz})$), and a repulsion among all pairs normalized by $Z$, which costs $O(n^2)$
directly and about $O(n\log n)$ with a quadtree and Barnes–Hut. I compute it at the
given $Y_0$ with $u = 10$, $\theta = 0.5$, in four versions (sequential, OpenMP, OpenCilk,
Pthreads) that share all the math (`src/tsne.c`) and differ only in how loops are split.

# 2. Data structures and sequential algorithms

$W$ stays in the CSC form of the course reader; since it is symmetric, column $i$ is row
$i$. $P$ is a second value array on the same pattern, so $p_{ij}$ sits at the index of
$w_{ij}$. $Y$ and the forces are arrays of $2n$ doubles.

**$P$.** Per row, `cond_row` returns a uniform row ($\beta_i = 0$) if $u \ge d_i$ or all
weights are equal; otherwise it doubles an upper bound on $\beta_i$ until
$H_i(\beta) \le \log u$, then bisects to $|H_i - \log u| < 10^{-5}$, using
$(w_{ij}/\max_k w_{ik})^{\beta}$. Bisection works because $H_i$ falls monotonically from
$\log d_i$ at $\beta = 0$. On k49, 34,098 of 38,547 rows need it, at 18.3 entropy
evaluations per row on average (`src/count_bisection.c`). To symmetrize, `build_mirror` finds for each entry
$(i,j)$ the index of $(j,i)$: visiting the columns $j$ in increasing order, the entries
pointing into column $i$ arrive in the order of column $i$'s own (sorted) rows, so with
one counter per column the partner is `next[i]++` — the CSC transpose, $O(\mathrm{nnz})$.
It replaced a binary search per entry: identical table, 12–22× faster (best of 5:
com-Amazon 70 → 5.8 ms, coPapersDBLP 1.12 s → 50 ms; `src/mirror_compare.c`), but
sequential, since `next[]` carries state from column to column.

**Attraction.** `attr_row` computes row $i$ of $(D-A)Y^{\mathsf T}$ without forming $A$
or $D$: for each neighbor it computes $A_{ij}$ on the fly and accumulates
$A_{ij}(y_i - y_j)$. Each row writes only its own output.

**Quadtree (fixed depth $L$).** The bounding square of $Y$ is cut into $2^L \times 2^L$
leaves; level $l$ is three plain arrays of $4^l$ cells (`cnt`, `sumx`, `sumy`). Cell
$(c_x, c_y)$ is at index $c_y 2^l + c_x$ and its children are $(2c_x + a, 2c_y + b)$:
no pointers. *Build*: a counting sort — each point's leaf, counts, prefix sum into
`start`, scatter of point indices into `perm`, so leaf $c$ holds
`perm[start[c]..start[c+1]-1]`; $O(n + 4^L)$. *Centers of mass*: a leaf sums its points;
any other cell adds its four children's counts and coordinate sums; levels $L \to 0$.
*Walk*: for point $i$, from the root, skip empty cells; if
$r_{\mathrm{cell}} < \theta\,\Vert y_i - y_{\mathrm{cell}}\Vert$ with $r$ the cell
**diagonal**, add $N q^2 (y_i - y_{\mathrm{cell}})$ and $N q$, $q = (1 + d^2)^{-1}$;
else a leaf adds its points one by one, skipping $j = i$, and an inner cell visits its
children. A cell containing $y_i$ is never accepted ($y_i$ is within one diagonal of its
center; acceptance needs two). Each walk returns its share $z_i$; then
$Z = \sum_i z_i$ and $F^{\mathrm{rep}} /\!= Z$.

**Choice of $L$.** Figure 1: shallow trees spend the walk in long leaf sums (com-Amazon
29 s, coPapersDBLP 37 s at $L = 5$), deep trees in visiting many small, mostly empty cells,
and their $4^L$ arrays make building and centers of mass grow (coPapersDBLP: 1.1 s at
$L = 12$). The best depths on k49 and com-Amazon leave about 9 and 5 points per leaf, so
the default is $L = \mathrm{round}(\log_4(n/8))$, about 8 points per leaf, depending only
on $n$. Chosen from those two graphs, it was then confirmed on coPapersDBLP, swept only
afterwards: the rule gives $L = 8$ (8.2 points per leaf), and $L = 8$ is the measured best
(3.1 s; 3.6 s at $L = 9$, 4.4 s at $L = 7$). Accuracy does not depend on $L$. With it, each
point computes 566–698 terms instead of $n - 1$ (k49: 566 = 219 cells + 347 points;
com-Amazon: 584; coPapersDBLP: 698), every other point covered exactly once
(`src/count_terms.c`).

![Walk time against the depth $L$ (sequential, one run per $L$; `results/depth_sweep_seq.txt`, `scripts/depth_sweep.sh`).](figs/depth.png){width=48%}

# 3. Parallelization

Every phase is a loop over independent rows, points, cells or entries; the three models
split the same loops (`src/omp.c`, `src/cilk.c`, `src/pth.c`).

| loop | OpenMP | OpenCilk | Pthreads | why |
|---|---|---|---|---|
| rows of $P$, attraction, walk, direct sum, cells of a level | `dynamic, 256` | `cilk_for` | chunks of 256 from a shared counter | costs differ per row (degree, bisection steps) and per point (dense regions: up to 1,579 terms vs 584 on average) |
| symmetrize, normalize, gradient, copies | `static` | `cilk_for` | one block per thread | equal, tiny iterations |
| leaf of each point + count | `atomic` | `__atomic_fetch_add` | `__atomic_fetch_add` | two points may hit the same leaf counter |
| scatter into `perm` | `atomic capture` | `__atomic_fetch_add` | `__atomic_fetch_add` | each point takes the next free slot of its leaf |
| levels of the centers of mass | in order, $L \to 0$ | same | same | a level needs its children |
| mirror, prefix sum, bounding box | sequential | sequential | sequential | loop-carried (`next[]`), $4^L$ cells, < 1 ms |
| $Z = \sum_i z_i$ | sequential sum of $z_i$ | sequential sum of $z_i$ | one partial sum per thread | no shared accumulator |

In OpenMP and OpenCilk, $Z$ is summed from an array of $z_i$ in one sequential loop, in
the same order as the sequential version. Pthreads follows the pattern of the course
examples (`dp2.c` [4]): `run(n, func)` creates $p$ threads, each with its own `arg_t`
struct, starts them on `func`, a `void *func(void *)`, and joins them. In a loop of equal
iterations thread $t$ does the block $[tn/p, (t+1)n/p)$. For the loops of uneven cost,
`run_dynamic` resets a shared counter and calls `run`; each thread takes the next 256
iterations with `__atomic_fetch_add` until the counter passes $n$, as
`schedule(dynamic, 256)` does. *Why chunks:* cut into 12 equal blocks of rows, the
heaviest block of coPapersDBLP would hold 2.2× the mean number of nonzeros, because its
high-degree nodes are numbered close together (k49 1.01×, com-Amazon 1.09×; an exact
count, `src/block_nnz.c`, `results/block_nnz.txt`). Chunks of 256 rows give it about 176
chunks per thread, and the slowest thread finishes at most one chunk after the others
(at most 256 × 3,299 nonzeros, a third of a thread's share; in practice far less). A thread
that sums (the walk, the direct sum) adds every chunk it takes into a local variable and
writes it once to its own `arg[t].partial`, which `run` adds after `pthread_join`. The
only shared writes are the counter and the counting sort, both atomic; there is no lock.
`cilk_for` splits ranges recursively and balances by work stealing. OpenMP runs with
`OMP_WAIT_POLICY=passive` (Section 6).

**Agreement.** All four versions agree to round-off on all three graphs
($\le 1.2\cdot10^{-14}$ relative in every output; `src/agree.c`, `results/agreement.txt`):
the atomic scatter changes the order of points inside a leaf, Pthreads adds $Z$ in
per-thread partial sums whose points change from run to run, and gcc and clang combine
floating-point operations differently. $\beta$, $F^{\mathrm{attr}}$, $F^{\mathrm{rep}}$
and $Z$ of every graph and version are saved in `results/<graph>-<version>.mat`.

# 4. Results

**Machine.** Intel Core i5-1235U: 2 performance cores (hyper-threaded, up to 4.4 GHz) +
8 efficiency cores (up to 3.3 GHz), 12 hardware threads; L3 12 MB; 7.6 GB RAM visible to WSL2 (Ubuntu 24.04; `lscpu` misreports the CPU as 6 × 2).
gcc 13.3 (`-O3 -march=native`, `-fopenmp` / `-pthread`), OpenCilk 3.0 clang 19.1.7
(`-O3 -march=native -fopencilk`). Every time is the median of 5 runs, all versions and
graphs measured in one session (`scripts/bench.sh`, `results/timings.txt`). The laptop is
noisy: over the 5 runs, the walk varies typically by 1.15× (max/min), but $P$, the mirror
and the attraction typically by 1.4–1.5× and up to 3.6×, so I interpret only differences
larger than that in the short phases.

**Accuracy** against `<graph>-ref.mat` ($F$: $\max|x - x_{\mathrm{ref}}|/\max|x_{\mathrm{ref}}|$;
`scripts/accuracy.sh`, `results/accuracy.txt`):

| graph | $\max\lvert\beta - \beta_{\mathrm{ref}}\rvert$ | $F^{\mathrm{attr}}$ | $F^{\mathrm{rep}}$ | $Z$ |
|---|---|---|---|---|
| k49_norm_10NN | 1.2e-4 | 1.2e-5 | 8.9e-3 | 5.1e-3 |
| com-Amazon | 0 | 7.9e-16 | 8.1e-3 | 4.9e-3 |
| coPapersDBLP | 0 | 3.9e-15 | 5.6e-3 | 3.6e-3 |

$\beta$ and $F^{\mathrm{attr}}$ agree to the bisection tolerance (weighted) or to round-off
(unweighted); Barnes–Hut stays below $10^{-2}$.

**Time per phase** (ms; sequential, and 12 threads with speedup):

| graph | version | $P$ (mirror) | attraction | build | mass | walk | total |
|---|---|---|---|---|---|---|---|
| k49 | seq | 202 (3.5) | 1.7 | 0.64 | 0.07 | 145 | 350 |
| | OpenMP 12 | 70 (2.6) | 1.1 | 2.1 | 4.1 | 43 | 121 (**2.9×**) |
| | OpenCilk 12 | 92 (2.7) | 0.48 | 1.3 | 0.12 | 41 | 135 (**2.6×**) |
| | Pthreads 12 | 83 (2.6) | 1.5 | 2.5 | 3.8 | 45 | 137 (**2.6×**) |
| com-Amazon | seq | 52 (12.9) | 8.8 | 7.3 | 1.6 | 2,426 | 2,498 |
| | OpenMP 12 | 26 (11.2) | 4.5 | 9.5 | 5.8 | 447 | 495 (**5.1×**) |
| | OpenCilk 12 | 31 (10.9) | 5.6 | 10.7 | 1.2 | 460 | 509 (**4.9×**) |
| | Pthreads 12 | 25 (10.0) | 3.8 | 8.8 | 5.9 | 431 | 476 (**5.2×**) |
| coPapersDBLP | seq | 600 (157) | 77.0 | 18.1 | 2.8 | 3,236 | 3,939 |
| | OpenMP 12 | 272 (123) | 22.8 | 8.3 | 5.3 | 705 | 1,015 (**3.9×**) |
| | OpenCilk 12 | 235 (106) | 22.2 | 7.1 | 2.1 | 626 | 895 (**4.4×**) |
| | Pthreads 12 | 295 (134) | 23.3 | 9.3 | 6.8 | 603 | 941 (**4.2×**) |

![Time per phase against threads $p$, com-Amazon. Dashed: sequential. (k49 and coPapersDBLP: `figs/time_k49_norm_10NN.png`, `figs/time_coPapersDBLP.png`.)](figs/time_com-Amazon.png)

![Speedup of the whole gradient over the sequential version.](figs/speedup.png){width=80%}

**What limits each phase.**
*Walk* (97% of the sequential time on com-Amazon, 82% on coPapersDBLP) scales best:
5.3–5.6× on com-Amazon, 4.6–5.4× on coPapersDBLP, 3.2–3.5× on k49. Points are
independent and read-only on the tree, so the limits are the hardware and the balance:
only 2 of the 10 cores are performance cores, threads 3–12 run on efficiency cores at
about 3/4 of the clock and share caches, and per point costs differ (584 terms on average,
up to 1,579), which the chunks of 256 points even out in every version. The three walks
are within 7% of each other on com-Amazon (431–460 ms) and 10% on k49 (41–45 ms). On
coPapersDBLP OpenMP's walk is slower (705 vs 603–626 ms; even its fastest run, 669 ms, is
above the other two medians), although it runs the same loop with the same chunks as
Pthreads; I did not find the cause. The jump from 1 to 2 threads is superlinear on
com-Amazon (2.5× in all three versions), which I attribute to the single thread not
always running on a performance core (not verified).
*$P$* reaches 2.2–2.9× on k49, where bisection dominates, but only 1.7–2.1× on com-Amazon,
where rows are uniform and the sequential mirror stays: 10–11 of the 25–31 ms that remain
(Amdahl). On coPapersDBLP it reaches 2.0–2.6×, with the mirror 106–134 of 235–295 ms
(45% in every version).
*Attraction* reaches 1.1–3.5× on k49, 1.6–2.3× on com-Amazon and 3.3–3.5× on
coPapersDBLP: a few flops per nonzero against an indirect read of $y_j$ and the streaming
of `row`, `P`, so it is memory-bound; on k49 (1.7 ms) it is too short to amortize starting
the threads, while coPapersDBLP gives each thread enough work. The cost of a row is its
degree, 1 to 3,299 on coPapersDBLP, and equal blocks of rows would give one thread 2.2×
the mean (Section 3), a cap of 12/2.2 = 5.4×; with chunks of 256 rows the three versions
reach the same 3.3–3.5×, where memory stops them.
*Build and centers of mass* gain little or get slower (build 0.25–0.5× on k49, 0.7–0.8× on
com-Amazon, 2.0–2.6× on coPapersDBLP; centers of mass 0.02–0.5× with OpenMP and Pthreads):
they take 1–18 ms, the bounding box and prefix sum are sequential, and the counting sort
pays one atomic per point. Starting threads costs as much as the work: Pthreads creates
and joins $p$ threads in every `run` (9 calls for the 9 levels of the centers of mass; a
level of at most 256 cells is a single chunk, done by one thread) and passive OpenMP wakes
its threads for every loop, 5.8–5.9 ms at 12 threads on com-Amazon, while `cilk_for` runs
a short loop on the worker that starts it unless others steal (1.2 ms, a 1.3× speedup).
*Across graphs* (Figure 4): the walk grows about linearly in $n$ (terms per
point 566, 584, 698), but its time per term is 6.7 ns on k49, 12.4 ns on com-Amazon and
8.6 ns on coPapersDBLP, so cache size alone does not explain it (Section 5). The phases
proportional to nnz grow with nnz, not $n$: from com-Amazon to coPapersDBLP, nnz grows
16.5×, $P$ 12×, attraction 8.8×, while $n$ grows 1.6×. $P$ is faster on com-Amazon than on
k49 despite 3× the nonzeros: no bisection.

![Sequential time per phase across the graphs, against $n$ (left) and the number of stored nonzeros nnz (right).](figs/scaling_n.png)

**Barnes–Hut against the direct sum** (k49, parallel `rep_direct_point`): the direct
$O(n^2)$ repulsion takes 2,111 ms sequentially and 411–415 ms at 12 threads (5.1×, it
scales better than the walk: regular, compute-bound). Barnes–Hut (build + mass + walk) is
**14× faster** sequentially and **8–10× faster** at 12 threads, while its error is
$8.9\cdot10^{-3}$ instead of $1.2\cdot10^{-4}$ (the reference itself is Barnes–Hut at
$\theta = 0.1$). **Below what $n$ is the direct sum faster?** Timing both on the first
$m$ points of k49 (`src/crossover.c`, median of 7; `results/crossover_p1.txt`,
`crossover_p12.txt`): sequentially they tie at **$n \approx 1{,}000$** (1.3 ms each);
below it the direct sum wins (0.58× at $m = 100$), above it Barnes–Hut wins by a factor that
grows with $n$ (1.6× at 2,000, 4.9× at 10,000, 14.9× at 38,547). With 12 threads
the crossover moves to **$n \approx 5{,}000$** (13 ms each): Barnes–Hut has a floor of about
6 ms even for 100 points, from starting its 8 to 11 parallel loops (tree build, one per
level for the centers of mass, walk, normalization), while the direct sum has two loops
and costs 1.3–1.8 ms up to $m = 500$. Barnes–Hut stays within $10^{-2}$ of the direct sum at every $m$.

# 5. Predict, then measure: coPapersDBLP

Before running it (prediction committed first: `results/prediction_coPapersDBLP.md`,
`scripts/predict.py`), I predicted each phase from com-Amazon, also unweighted and also
larger than the cache: sequential time = com-Amazon's time per unit × coPapersDBLP's
units — per nonzero for $P$, mirror and attraction (16.5× more), per point for build and
mass (1.6×), per term for the walk ($n$ × 584 terms); in parallel, each phase keeps its
com-Amazon speedup, the mirror staying sequential. Expected: the walk still dominates,
but $P$ grows from 2% to 17% of the sequential time, and at 12 threads the mirror is 40%
of $P$.

| phase (ms) | predicted seq | measured seq | error | predicted OpenMP 12 | measured OpenMP 12 | error |
|---|---|---|---|---|---|---|
| $P$ (mirror) | 913 (253) | 600 (157) | −34% | 499 (195) | 272 (123) | −46% |
| attraction | 171 | 77 | −55% | 88 | 23 | −74% |
| build / mass | 12 / 3.3 | 18 / 2.8 | +48% / −15% | 20 / 11 | 8.3 / 5.3 | −59% / −50% |
| walk | 4,192 | 3,236 | −23% | 706 | 705 | −0% |
| total | 5,298 | 3,939 | −26% | 1,327 | 1,015 | −23% |

(All versions: `results/prediction_vs_measured_coPapersDBLP.md`.) The structure was right:
the walk still dominates (82%), $P$ rises from 2% to 15% of the sequential time (predicted
17%), and at 12 threads the mirror is 45% of $P$ (predicted 40%), which keeps $P$ near
2–2.6×. Sequentially the large phases were overestimated: walk −23%, $P$ −34%, attraction
−55%; in parallel $P$, attraction, build and mass were overestimated by 46–74%, but the
short phases vary up to 3.6× between runs (Section 4; the build, +48% sequentially, is one
of them), so only the attraction and the walk say something about the model.
*The attraction costs less per nonzero* than on com-Amazon: 2.5 vs 4.7 ns (medians; the
fastest runs give 2.2 vs 4.0). This was the first risk noted before the run: with median
degree 34 instead of 4, the per-row work (loop setup, loading $y_i$) is shared by 8× more
entries; the model scaled per nonzero what is partly per row. $P$ shows the same effect,
smaller: 20 vs 28 ns per nonzero by the medians, 18 vs 21 ns by the fastest runs.
*The walk does more work but takes less time*: 698 terms per point instead of the assumed
584 (+20%; the assumption was wrong), but 8.6 ns per term instead of 12.4 (−31%). Near-leaf
terms, which need no division or square root, are 46% of the terms instead of 36%, and
consecutive node numbers may be close in the plane, reusing the cells in cache; I did not
verify which dominates.
*In parallel*, the OpenMP walk lands at −0% only by compensation: a faster sequential walk
with a smaller speedup (4.6× vs 5.4× on com-Amazon). So the speedup of the whole gradient
is 3.9–4.4×, below com-Amazon's 4.9–5.2×, as the larger sequential mirror predicted.
*Recomputed.* The prediction above used com-Amazon's medians from an earlier session
(`results/timings_previous.txt`). The same model on this session's com-Amazon medians
(`python3 scripts/predict.py rerun`; `results/prediction_coPapersDBLP_rerun.md`,
`results/prediction_vs_measured_coPapersDBLP_rerun.md`) gives 4,926 ms sequentially
(−20% measured, against −26%) and 1,255 ms for OpenMP at 12 threads (−19%, against −23%);
the walk at 12 threads lands within 2–16% in every version (Pthreads −13%). The two
predictions differ by 7%, about what the noise moves the model's inputs, and the
conclusions above hold: the walk is predictable, and at 12 threads the attraction is
overestimated most of the five phases (−62% to −76%).

# 6. One bug: OpenMP got slower with more threads

*Noticed.* In the first benchmark, OpenMP's $P$ phase on com-Amazon took 40 ms on 1
thread but **95 ms on 12**, while OpenCilk and Pthreads stayed near 30 ms
(OpenMP: `results/timings_omp_active.txt`; OpenCilk and the earlier Pthreads version:
`results/timings_previous.txt`). Slower with more threads, in one version only.
*Found.* $P$ has three parts; the per-part times showed the parallel loops were fine and
the extra time was in `build_mirror` — the one part that runs on a **single thread** in
every version: 31 ms with 12 OpenMP threads against 12–14 ms in OpenCilk and Pthreads. Nothing in the mirror
depends on OpenMP, so the slowdown had to come from the other threads. gcc's OpenMP keeps
idle threads **spinning** for a while after a parallel loop so that the next loop starts
fast; the 11 spinning threads compete with the one thread doing the mirror, including its
hyper-threaded sibling. Test: 12 threads, 3 runs each — mirror 19–66 ms with spinning
threads, 11–13 ms with `OMP_WAIT_POLICY=passive` (`results/omp_wait_policy.txt`).
*Fixed.* The benchmark sets `OMP_WAIT_POLICY=passive`: $P$ drops from 95 to 30 ms
(com-Amazon) and from 105 to 70 ms (k49; both from the first benchmark,
`results/timings_omp_active.txt` against `results/timings_previous.txt`). *But* it is a trade-off, not a free fix: woken
threads start each loop later, so the tiny loops pay — the centers of mass go from 0.9 to
6.6 ms and the attraction from 3.1 to 5.4 ms on com-Amazon; the walk is unchanged
(454 vs 437 ms). Spinning favors many short parallel loops; sleeping favors sequential
code between them.

# 7. Use of AI assistants

I developed this project with Claude (Anthropic), used through Claude Code as a pair
programmer. Claude helped me understand t-SNE, its gradient and the Barnes–Hut method, and
how OpenMP, OpenCilk and Pthreads work, through explanations and worked examples as we
wrote each part. I specified each part and the rules it had to follow (a fixed-depth
quadtree with plain arrays; all the math in one file shared by the four versions; the
simplest code unless a measurement shows otherwise; no run of `coPapersDBLP` before my
prediction), chose between the alternatives it proposed (the counter instead of a binary
search for the mirror table, the OpenMP wait policy, which bug to report), tested and
questioned each step, and had every part explained until I could explain it myself.
Claude assisted me in writing the code and the scripts to these specifications (Claude Code wrote the plotting script
entirely) and ran the measurements. What it got
wrong that I caught: it told me to run `coPapersDBLP` before I had made the prediction;
it described the direct $O(n^2)$ sum as part of the sequential version, while the
assignment asks for it in parallel; and it found the mirror table with a binary search per
entry until I asked for something simpler. Its first Pthreads version did not follow the
course's pattern (C11 atomics and the loop bounds passed through globals, instead of one
`arg_t` struct per thread, thread functions `void *f(void *)` and partial sums added after
`pthread_join`), and I had it rewritten that way; the shared chunk counter of the loops of
uneven cost now runs inside that pattern. Its first OpenCilk code also contained a
`cilk_for` that silently ran sequentially, found from the compiler's warning. Every number
in this report comes from a file in `results/`, generated by the code in `src/` and
`scripts/`.

# References

[1] L. van der Maaten. Accelerating t-SNE using tree-based algorithms. *JMLR* 15:3221–3245, 2014.
[2] J. Barnes, P. Hut. A hierarchical $O(N \log N)$ force-calculation algorithm. *Nature* 324:446–449, 1986.
[3] M. Wattenberg, F. Viégas, I. Johnson. How to use t-SNE effectively. *Distill*, 2016.
[4] N. Pitsianis, X. Sun, B. Zhang. Programming multicores with Pthreads and OpenMP. Course slides and examples (`pthreads.tgz`), Parallel & Distributed Computer Systems.
