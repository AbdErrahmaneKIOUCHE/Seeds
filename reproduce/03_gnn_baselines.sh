#!/usr/bin/env bash
# Neural baselines at a budget matched to the kernels: the same 3 repeats x 10
# outer folds, an 18-point (width, learning rate, depth) grid -- wider than the
# grid any single kernel receives -- 300 epochs, patience 50, with selection and
# early stopping on an inner split of the training block only.
#
# A CUDA GPU is strongly recommended. On CPU this takes days, and the table
# generator REFUSES any neural result whose stored protocol is not matched to
# the kernels', so a shortened run renders as a missing cell rather than a
# misleadingly weak baseline.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/bin/python; [ -x "$PY" ] || PY=python3
$PY -c "import torch; print('cuda:', torch.cuda.is_available())"

for DS in MUTAG MSRC_21C ENZYMES AIDS PROTEINS_full IMDB-BINARY IMDB-MULTI; do
  $PY scripts/run_gnn_baselines.py --dataset "$DS" --models GCN GIN SAGE GAT \
      --preset fair --repeats 3 --device auto --batch-size 64
done
$PY scripts/run_gnn_baselines.py --dataset COLLAB --version original --models GCN GIN SAGE GAT --preset fair --repeats 3 --device auto
$PY scripts/run_gnn_baselines.py --dataset REDDIT-BINARY --version clean --models GCN GIN SAGE GAT --preset fair --repeats 3 --device auto
