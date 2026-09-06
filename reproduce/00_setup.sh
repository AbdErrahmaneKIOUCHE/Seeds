#!/usr/bin/env bash
# One-time setup. Run from the repository root:  bash reproduce/00_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
./.venv/bin/pip install -q --upgrade pip
./.venv/bin/pip install -q -e ".[dev]"

# GraKeL ships a compiled extension built against NumPy 1.x, so it cannot share
# an interpreter with the main environment. The driver calls it as a subprocess.
python3 -m venv .venv-grakel
./.venv-grakel/bin/pip install -q --upgrade pip
./.venv-grakel/bin/pip install -q "numpy<2" "scipy<1.14" scikit-learn cython grakel

./.venv/bin/python scripts/download_data.py
./.venv/bin/python -m pytest tests/ -q

cat <<'MSG'

Setup complete.

  bash reproduce/01_tables_from_published_results.sh   # minutes, no training
  bash reproduce/02_rerun_from_scratch.sh              # hours to days

MSG
