#!/usr/bin/env bash
# Rebuild every table, macro and the PDF from the result files committed to this
# repository. Trains nothing. This is the fastest way to check that the numbers
# printed in the paper are the numbers in results/raw/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/bin/python; [ -x "$PY" ] || PY=python3

$PY scripts/aggregate_results.py
$PY scripts/make_seeds_tables.py

if command -v pdflatex >/dev/null; then
  cd paper
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  bibtex main >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  cd ..
  echo "rebuilt paper/main.pdf"
else
  echo "pdflatex not found; tables regenerated, PDF skipped"
fi

$PY scripts/verify_paper_numbers.py
