#!/usr/bin/env bash
# Recompute every result from the raw data. Long: the full matrix took roughly
# three days across a 2-core container and a 12-core/RTX-4060-Ti workstation.
#
#   SEEDS_WORKERS=12 SEEDS_MEMORY_GB=64 bash reproduce/02_rerun_from_scratch.sh
#
# Results already present in results/raw/ are SKIPPED. To recompute one, delete
# its file; to recompute everything, empty the directory first. Fold indices in
# results/processed/splits/ are reused, so the splits are identical to ours even
# on a different machine -- delete them only if you intend to change the
# protocol, in which case every method must be re-run.
set -uo pipefail
cd "$(dirname "$0")/.."
: "${SEEDS_WORKERS:=$(nproc)}"; export SEEDS_WORKERS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=./.venv/bin/python; [ -x "$PY" ] || PY=python3

MAIN="MUTAG ENZYMES MSRC_21C PROTEINS_full AIDS IMDB-BINARY IMDB-MULTI"
BASE="majority size_features degree_hist attr_mean VH WL-1 WL-3 WL-5 WL-OA-3 SP GS NH NSPD wwl heads heads_paper"
ABL="seeds_fixed seeds_entropy seeds_strata seeds_attrmean seeds_weighted \
seeds_no_entropy seeds_no_strata seeds_no_attrmean seeds_no_weighted seeds_cosnorm"

for DS in $MAIN; do
  echo "### $DS"
  $PY scripts/run_experiments.py --dataset "$DS" --repeats 3 --methods seeds $BASE $ABL
done

# Large social datasets, reported separately (no node attributes).
$PY scripts/run_experiments.py --dataset COLLAB        --version original --repeats 3 --methods seeds $BASE
$PY scripts/run_experiments.py --dataset REDDIT-BINARY --version clean    --repeats 3 --methods seeds $BASE

# Property measurements quoted in the paper.
$PY scripts/measure_seeds_properties.py
$PY scripts/measure_seeds_scaling.py
$PY scripts/measure_seeds_scale_properties.py
$PY scripts/time_collab_profiles.py

bash reproduce/01_tables_from_published_results.sh
