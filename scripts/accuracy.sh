#!/usr/bin/env bash
# The data behind the accuracy table of the report: the sequential version on
# every graph, with its errors against <graph>-ref.mat (max|beta - ref|,
# Fattr err, Frep err, Z err), saved to results/accuracy.txt.
# For k49_norm_10NN the direct O(n^2) repulsion is also checked.
#
#   bash scripts/accuracy.sh
set -eu
cd "$(dirname "$0")/.."
make -s seq

OUT=results/accuracy.txt
echo "# $(date -Iseconds) ./seq on every graph; errors against <graph>-ref.mat" > "$OUT"
./seq data/k49_norm_10NN 0 direct >> "$OUT"
./seq data/com-Amazon             >> "$OUT"
./seq data/coPapersDBLP           >> "$OUT"
cat "$OUT"
