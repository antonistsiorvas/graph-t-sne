/* block_nnz.c -- why the rows are scheduled in chunks, not in p blocks.
 * If thread t got the rows [t*n/p, (t+1)*n/p), its work in the attraction
 * would be the number of nonzeros in that block (the cost of a row of the
 * sparse product is proportional to its degree). Prints, for each p, the
 * heaviest and the lightest block against the mean nnz / p. An exact count,
 * no timing.
 *
 *   ./block_nnz data/<graph>                                               */
#include <stdio.h>
#include "tsne.h"

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s data/<graph>\n", argv[0]); return 1; }
  graph_t W;
  if (read_graph(argv[1], &W)) return 1;
  int64_t n = W.n, nnz = W.colptr[n];

  int64_t dmax = 0;
  for (int64_t i = 0; i < n; i++)
    if (W.colptr[i + 1] - W.colptr[i] > dmax) dmax = W.colptr[i + 1] - W.colptr[i];
  printf("%s n=%ld nnz=%ld max degree=%ld\n", argv[1], (long)n, (long)nnz, (long)dmax);

  int ps[] = {2, 4, 8, 12};
  for (int k = 0; k < 4; k++) {
    int p = ps[k];
    int64_t bmax = 0, bmin = nnz;
    for (int t = 0; t < p; t++) {
      int64_t start = (int64_t)t * n / p, end = (int64_t)(t + 1) * n / p;
      int64_t b = W.colptr[end] - W.colptr[start];      /* nonzeros of the block */
      if (b > bmax) bmax = b;
      if (b < bmin) bmin = b;
    }
    double mean = (double)nnz / p;
    printf("  p=%2d  heaviest block %.2fx the mean, lightest %.2fx"
           "  (p equal blocks of rows: time >= heaviest; ideal 1.00x)\n",
           p, bmax / mean, bmin / mean);
  }
  return 0;
}
