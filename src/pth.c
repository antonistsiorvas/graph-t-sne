/* pth.c -- Pthreads version: seq.c with each loop split into p blocks.
 * Threads: PTH_NUM_THREADS (default: all hardware threads).
 *
 * The pattern of the course (dp2.c, guide 2.2): run(n, func) cuts the
 * iterations [0, n) into p contiguous blocks, thread t gets
 * [t*n/p, (t+1)*n/p) in its own arg_t struct, and runs func(&arg[t]).
 * Every thread function has the form void *func(void *vp). A thread that
 * computes a sum writes it only to its own arg[t].partial; run() joins the
 * threads and only then adds the partials. No locks: no thread writes where
 * another one writes (except the counting sort, which uses __atomic_fetch_add).
 * The thread functions read the data from the globals below.               */
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>
#include "driver.h"

/* ---- run: p threads, one block each ---------------------------------- */

typedef struct {
  int64_t start, end;                    /* this thread's block [start, end) */
  double  partial;                       /* output: this thread's sum        */
} arg_t;

static int p;                            /* number of threads                */

static double run(int64_t n, void *(*func)(void *)) {
  pthread_t th[p];
  arg_t     arg[p];
  for (int t = 0; t < p; t++) {
    arg[t].start   = (int64_t)t * n / p;           /* correct also when    */
    arg[t].end     = (int64_t)(t + 1) * n / p;     /* p does not divide n  */
    arg[t].partial = 0.0;
    pthread_create(&th[t], NULL, func, &arg[t]);
  }
  double sum = 0.0;
  for (int t = 0; t < p; t++) {
    pthread_join(th[t], NULL);           /* wait for thread t ...           */
    sum += arg[t].partial;               /* ... and only then read its sum  */
  }
  return sum;
}

/* ---- data the thread functions use ----------------------------------- */

static run_t        r;
static const double *Y;
static quadtree_t   T;
static int          level;               /* level for mass_cells         */
static double       Zsum;                /* Z or Zdir, for normalize     */
static double      *Fnorm;               /* Frep or Fdir, for normalize  */

/* ---- thread functions: the loops of seq.c over [start, end) ----------- */

static void *P_rows(void *vp) {
  arg_t *w = (arg_t *)vp;
  for (int64_t i = w->start; i < w->end; i++) {
    int64_t s = r.W.colptr[i], d = r.W.colptr[i + 1] - s;
    r.beta[i] = cond_row(r.W.val + s, d, r.S.u, r.Pc + s);
  }
  return NULL;
}
static void *P_symmetrize(void *vp) {
  arg_t *w = (arg_t *)vp;
  for (int64_t k = w->start; k < w->end; k++)
    r.P[k] = (r.Pc[k] + r.Pc[r.mirror[k]]) / (2.0 * r.n);
  return NULL;
}
static void *attr_rows(void *vp) {
  arg_t *w = (arg_t *)vp;
  for (int64_t i = w->start; i < w->end; i++) attr_row(&r.W, r.P, Y, i, r.Fattr);
  return NULL;
}
static void *leaf_count(void *vp) {
  arg_t *w = (arg_t *)vp;
  for (int64_t i = w->start; i < w->end; i++) {
    T.leaf[i] = point_leaf(&T, Y, i);
    __atomic_fetch_add(&T.start[T.leaf[i] + 1], 1, __ATOMIC_RELAXED);
  }
  return NULL;
}
static void *next_copy(void *vp) {
  arg_t *w = (arg_t *)vp;
  for (int64_t c = w->start; c < w->end; c++) T.next[c] = T.start[c];
  return NULL;
}
static void *scatter(void *vp) {
  arg_t *w = (arg_t *)vp;
  for (int64_t i = w->start; i < w->end; i++) {
    int64_t slot = __atomic_fetch_add(&T.next[T.leaf[i]], 1, __ATOMIC_RELAXED);
    T.perm[slot] = i;
  }
  return NULL;
}
static void *mass_cells(void *vp) {
  arg_t *w = (arg_t *)vp;
  for (int64_t c = w->start; c < w->end; c++) cell_mass(&T, Y, level, c);
  return NULL;
}
static void *walk_points(void *vp) {
  arg_t *w = (arg_t *)vp;
  double s = 0.0;                        /* local variable = private      */
  for (int64_t i = w->start; i < w->end; i++)
    s += rep_point(&T, Y, i, r.S.theta, r.Frep);
  w->partial = s;                        /* write ONLY to my own struct   */
  return NULL;
}
static void *normalize(void *vp) {
  arg_t *w = (arg_t *)vp;
  for (int64_t k = w->start; k < w->end; k++) Fnorm[k] /= Zsum;
  return NULL;
}
static void *gradient(void *vp) {
  arg_t *w = (arg_t *)vp;
  for (int64_t k = w->start; k < w->end; k++) r.grad[k] = 4 * (r.Fattr[k] - r.Frep[k]);
  return NULL;
}
static void *direct_points(void *vp) {
  arg_t *w = (arg_t *)vp;
  double s = 0.0;
  for (int64_t i = w->start; i < w->end; i++)
    s += rep_direct_point(Y, r.n, i, r.Fdir);
  w->partial = s;
  return NULL;
}

/* ---- the phases, as in seq.c ------------------------------------------ */

int main(int argc, char **argv) {
  if (run_init(&r, argc, argv)) return 1;
  const char *env = getenv("PTH_NUM_THREADS");
  p = env ? atoi(env) : (int)sysconf(_SC_NPROCESSORS_ONLN);
  if (p < 1) p = 1;
  Y = r.S.Y0;
  int64_t n = r.n, nnz = r.nnz;
  times_t t = {0};
  double t0, t1;

  /* step 1: P */
  t0 = now();
  run(n, P_rows);
  t1 = now();
  build_mirror(&r.W, r.mirror);                           /* sequential */
  t.mirror = now() - t1;
  run(nnz, P_symmetrize);
  t.P = now() - t0;

  /* step 2: attraction */
  t0 = now();
  run(n, attr_rows);
  t.attr = now() - t0;

  /* step 3a: build the quadtree */
  int64_t leaves = (int64_t)1 << (2 * r.L);
  t0 = now();
  tree_init(&T, Y, n, r.L);
  run(n, leaf_count);
  for (int64_t c = 0; c < leaves; c++) T.start[c + 1] += T.start[c];   /* sequential */
  run(leaves, next_copy);
  run(n, scatter);
  t.build = now() - t0;

  /* step 3b: centers of mass, one level at a time */
  t0 = now();
  int64_t cells = leaves;                                 /* 4^l cells at level l */
  for (level = r.L; level >= 0; level--, cells /= 4)
    run(cells, mass_cells);
  t.mass = now() - t0;

  /* step 3c: the walk, Z = sum of the threads' partials, normalization */
  t0 = now();
  r.Z = run(n, walk_points);
  Zsum = r.Z; Fnorm = r.Frep;
  run(2 * n, normalize);
  t.walk = now() - t0;
  tree_free(&T);

  /* step 4: the gradient */
  t0 = now();
  run(2 * n, gradient);
  t.grad = now() - t0;

  /* direct O(n^2) repulsion */
  if (r.direct) {
    t0 = now();
    r.Zdir = run(n, direct_points);
    Zsum = r.Zdir; Fnorm = r.Fdir;
    run(2 * n, normalize);
    t.direct = now() - t0;
  }

  run_finish(&r, "pth", p, &t);
  return 0;
}
