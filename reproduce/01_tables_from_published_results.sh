#!/usr/bin/env bash
# Rebuild every table and macro from the result files committed to this
# repository (and the PDF when the manuscript sources are present). Trains
# nothing. This is the fastest way to check that the reported numbers are the
# numbers in results/raw/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/bin/python; [ -x "$PY" ] || PY=python3

$PY scripts/aggregate_results.py
$PY scripts/make_seeds_tables.py

if [ -f paper/main.tex ] && command -v pdflatex >/dev/null; then
  cd paper
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  bibtex main >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  cd ..
  echo "rebuilt paper/main.pdf"
else
  echo "tables regenerated in results/tables/ (no manuscript sources or no pdflatex: PDF skipped)"
fi

$PY scripts/verify_paper_numbers.py
