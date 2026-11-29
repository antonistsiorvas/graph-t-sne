# PDS Homework 1: graph t-SNE gradient with Barnes–Hut

The assignment is assignment/README.md. I must explain every line in an oral exam.

## Rules
- Keep the code as simple as possible. Prefer clear loops over clever tricks.
  No optimizations unless a measurement shows they matter.
- Explain every change you make, and why it is the simple choice.
- Do not run data/coPapersDBLP: I must predict its timings first.
- Use the variable names from assignment/README.md: beta, P, Fattr, Frep, Z, theta, u.

## Design
- src/tsne.c: all the math, one function per row or point (cond_row, attr_row,
  rep_point, quadtree build). Shared by every version.
- src/seq.c, omp.c, cilk.c, pth.c: drivers that only differ in how loops are split.
- Quadtree: fixed depth L, levels stored as plain arrays, points counting-sorted
  into leaves, centers of mass summed from 4 children. Walk = short recursion.
  Cell criterion uses the cell DIAGONAL; skip the point itself at leaves.
- Pthreads: the course pattern (dp2.c): run(n, func) gives thread t the block
  [t*n/p, (t+1)*n/p) in its own arg_t struct; thread functions are
  void *f(void *vp); per-thread partial sums for Z in arg[t].partial, added
  after pthread_join. Use only the course's Pthreads functions.
  Loops of uneven cost (rows of P, attraction, cells of a level, walk, direct
  sum) use run_dynamic: same threads, each takes chunks of 256 from a shared
  counter with __atomic_fetch_add, like OpenMP's schedule(dynamic, 256).
- data.c/data.h are the course starter reader, unchanged.

## Checks
- beta and Fattr match the -ref.mat values (~1e-4 for k49, round-off otherwise).
- Frep max-relative error and Z relative error ~1e-2 or less at theta = 0.5.
- All four versions agree.
