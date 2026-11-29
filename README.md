# SEEDS — Entropy-Stratified Explicit Feature Maps for Attributed Graph Classification

[![CI](https://github.com/AbdErrahmaneKIOUCHE/Seeds/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdErrahmaneKIOUCHE/Seeds/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Code, data pipeline and raw results for *SEEDS: Entropy-Stratified Explicit
Feature Maps for Attributed Graph Classification*. The weighted-aggregate
reference method, HEADS, is also available as a standalone package:
[AbdErrahmaneKIOUCHE/HEADS](https://github.com/AbdErrahmaneKIOUCHE/HEADS).

---

## What the method does

A graph is represented by pooling its node attributes **inside strata defined by
a local structural score**, rather than by a single weighted aggregate over all
vertices. Three ingredients:

- **Canonical multi-scale neighbourhoods.** Balls $`B_h(v)`$ of increasing radius $h$,
  with a back-off rule that reduces the radius when a ball exceeds a cost cap.
  Balls are canonical, $`B_h(\pi(v)) = \pi(B_h(v))`$ for every permutation $\pi$,
  unlike size-capped samplers, which must break ties and so depend on the vertex
  numbering.
- **A multi-channel entropy profile.** The von Neumann entropy
  $`-\mathrm{tr}(\rho \log \rho)`$ of the density matrix $`\rho = L / \mathrm{tr}(L)`$,
  the Rényi-2 entropy $`-\log \mathrm{tr}(\rho^2)`$ (closed form, no
  eigendecomposition), and the Shannon entropy of the local degree distribution.
- **Entropy-stratified pooling.** Vertices are partitioned by within-graph
  quantiles of the profile and attributes are pooled inside each stratum, giving
  $`Q \times D`$ coordinates ($Q$ strata, $D$ attribute dimensions) that escape the
  rank ceiling $D$ of a single aggregate.

The map is explicit and finite-dimensional, so the induced kernel is positive
semidefinite with no spectral correction, and every feature is a sum, mean or
quantile over vertices, so it is exactly rather than approximately isomorphism
invariant.

---

## Results

Accuracy (%), mean over the same nested cross-validation folds for every method.
**Bold** is SEEDS; _italic_ is the best competing entry on that dataset.

| Method | MUTAG | ENZYMES | MSRC_21C | PROTEINS | AIDS | IMDB-BINARY | IMDB-MULTI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority class | 66.5 | 16.7 | 13.9 | 59.6 | 80.0 | 50.0 | 33.3 |
| Graph-size vector | 87.3 | 29.6 | 22.8 | 72.9 | _99.8_ | 71.1 | 47.6 |
| Degree histogram | 81.6 | 28.9 | 12.5 | 66.6 | 94.5 | 71.5 | 48.3 |
| Mean node feature | 75.2 | 64.8 | _85.3_ | 76.5 | 96.4 | 71.5 | 48.3 |
| WL (h=1) | _88.0_ | 41.8 | 81.0 | 73.3 | 94.7 | 73.6 | 50.1 |
| WL (h=3) | 87.6 | 54.6 | 82.9 | 75.1 | 97.8 | 72.1 | 51.2 |
| WL (h=5) | 84.3 | 53.7 | 82.8 | 75.9 | 98.3 | 72.0 | 51.9 |
| WL-OA (h=3) | 85.2 | 59.8 | 82.1 | 74.7 | 99.4 | 73.2 | _52.1_ |
| Shortest path | 82.6 | 42.7 | 84.4 | _76.5_ | 99.5 | 58.1 | 38.2 |
| Graphlet sampling | 80.9 | 24.2 | 14.8 | 71.5 | 98.8 | 65.6 | 39.9 |
| Neighbourhood hash | 85.5 | 42.1 | 78.8 | 75.5 | 99.2 | 63.0 | 46.5 |
| NSPD | 85.0 | 40.5 | 78.8 | 74.8 | 97.5 | 73.3 | 50.5 |
| WWL | 81.8 | _70.5_ | 84.4 | 73.9 | 99.3 | _74.3_ | 50.9 |
| GCN | 69.8 | 49.3 | 80.6 | 73.8 | 98.5 | 73.6 | 50.6 |
| GIN | 81.8 | 44.2 | 83.1 | 73.5 | 99.1 | 72.4 | 49.8 |
| GraphSAGE | 71.5 | 61.7 | 80.7 | 74.1 | 98.3 | 72.6 | 50.9 |
| GAT | 69.3 | 51.7 | 84.4 | 75.1 | 98.3 | 72.0 | 49.6 |
| Weighted aggregate (tuned) | 83.7 | 45.2 | 81.5 | 75.2 | 99.6 | 71.4 | 50.3 |
| **SEEDS** | **88.3** | **64.9** | **86.1** | **77.5** | **99.7** | **73.2** | **51.3** |

Average rank over 21 methods × 7 datasets: **SEEDS 2.29**, WWL 5.93, WL-OA 6.00.
Friedman $`\chi^2 = 76.83`$, Iman–Davenport $F = 7.30$, $`p < 10^{-4}`$.
Every table (ablations, sensitivity, cost, scale study, paired tests) is in
[`results/tables/seeds_results.md`](results/tables/seeds_results.md), regenerated
from the result files by the fast path below.

### What we do not claim

Please read this section before the one above.

- **SEEDS is not best everywhere.** WWL is ahead by 5.6 points on ENZYMES — the
  dataset with the richest continuous attributes, which is precisely the regime
  the method targets — and by 1.1 on IMDB-BINARY. The graph-size vector is ahead
  by 0.1 on AIDS, WL-OA by 0.9 on IMDB-MULTI. A transport distance keeps the
  full node distribution; any fixed-dimensional summary discards part of it, and
  on rich attributes that loss is measurable.
- **On the large social datasets the picture is mixed.** SEEDS leads on
  REDDIT-BINARY (89.5 vs 88.9 for WL-OA — a margin we would not defend as a
  difference) and is *behind* on COLLAB (76.2 vs 77.7 for WL at h=3).
- **Containment does not imply an advantage.** The weighted aggregate lies in the
  span of our map; the ablation shows this does not stop a strict subset of the
  blocks from outperforming the full one.
- **The inner-CV block selection costs accuracy on this benchmark.** A fixed
  subset ends above the selected configuration on 6 of 7 datasets. We keep the
  selected configuration as the headline because it is what was pre-registered;
  promoting the fixed variant after seeing test scores would be post-hoc
  selection. See the block ablation in
  [`results/tables/seeds_results.md`](results/tables/seeds_results.md).
- **One dataset is not a regime.** Exactly one benchmark here has rich continuous
  attributes, and it is the one we lose. That is the main limitation of the work.

What the experiments *do* support: stratified pooling improves on
single-aggregate pooling of the same node scores on **7 of 7** datasets (exact
sign test *p* = 0.0156, mean +4.89 points, 3 significant after Holm), and it
does so as an explicit, exactly invariant, positive-semidefinite map.

---

## Reproducing

### Fast path — rebuild the paper from the committed results (minutes)

```bash
bash reproduce/00_setup.sh
bash reproduce/01_tables_from_published_results.sh
```

This trains nothing. It aggregates `results/raw/*.json` into
`results/processed/`, regenerates every LaTeX table and macro in
`results/tables/` (with a Markdown mirror, `seeds_results.md`), and runs
`scripts/verify_paper_numbers.py`, which fails loudly if any generated number
disagrees with its result file. The manuscript sources are not distributed; when
they are present in `paper/`, the tables go to `paper/generated/` and the PDF is
rebuilt. Without the setup script, `pip install -e ".[dev]"` is enough for this
path.

### Full path — recompute everything (days)

```bash
SEEDS_WORKERS=12 SEEDS_MEMORY_GB=64 bash reproduce/02_rerun_from_scratch.sh
bash reproduce/03_gnn_baselines.sh     # needs a CUDA GPU
```

Results already present are skipped; delete a file to recompute it. The
synthetic diagnostics (`SYN-*`) are generated by `scripts/make_synthetic.py`.

| variable | default | meaning |
| --- | --- | --- |
| `SEEDS_WORKERS` | CPU count | worker processes for the descriptors |
| `SEEDS_MEMORY_GB` | 7 | memory budget recorded with each baseline status |
| `SEEDS_WWL_MAX_PAIRS` | 1 000 000 | above this many graph pairs, WWL is recorded as not run |
| `GRAKEL_PYTHON` | `.venv-grakel/bin/python` | interpreter of the GraKeL environment |
| `GRAKEL_TIMEOUT_SECONDS` | 3600 | wall-clock cap per GraKeL kernel |
| `SEEDS_LOGLEVEL` | `INFO` | logging level |

### Classical kernel baselines

GraKeL ships a compiled extension built against NumPy 1.x, while the rest of the
code runs on NumPy 2.x, so the two cannot share an interpreter.
`reproduce/00_setup.sh` creates a second virtual environment, `.venv-grakel`,
pinned to `numpy<2`, and `scripts/run_grakel_baselines.py` is executed with that
interpreter as a subprocess (another interpreter can be given with
`GRAKEL_PYTHON`). Nothing else in the repository depends on it: if
you only want to rebuild the paper from the committed results, the main
environment is enough.



## Protocol

- **Nested stratified cross-validation**, 10 outer folds × 3 repeats, 5 inner
  folds. Every method sees the **same outer folds**; the exact indices are
  committed under `results/processed/splits/` so a re-run reproduces our splits
  on any machine.
- **The test fold never influences anything** — not preprocessing, not model
  selection, not early stopping, not the kernel bandwidth. The Gaussian bandwidth
  is set by the median heuristic on training rows only.
- **A compute-budget rule** trims the hyperparameter grid above 1000 graphs,
  above 3000 graphs, and above 200 000 vertices. It is a function of dataset size
  alone, is applied identically to every method on a given dataset, and is
  recorded in each result file under `extra.compute_budget`. **If you widen it,
  re-run every method on that dataset** — otherwise the proposed method receives
  a larger search budget than the baselines it is compared against.
- **Statistics**: paired sign-flip permutation tests with Nadeau–Bengio variance
  correction and Holm correction across datasets; Friedman with Iman–Davenport
  over the complete matrix. Following Benavoli et al. we do not convert the
  omnibus rejection into a post-hoc pairwise procedure.
- **Failures are recorded, not omitted.** A run that hit an out-of-memory kill or
  a wall-clock cap writes a `*__not_run.json` describing why, and renders as an
  explained blank cell rather than an ambiguous one.

### Neural baselines

GCN, GIN, GraphSAGE and GAT run on the same folds and features, searching an
18-point (width, learning rate, depth) grid — wider than the grid any single
kernel receives — for up to 300 epochs with early stopping on an inner split.
`make_seeds_tables.py` **refuses** any neural result whose stored protocol is not
matched to the kernels', so an under-trained run cannot reach a table by
accident. An earlier reduced-budget version of these runs had three of four
models collapsing to the majority class on MUTAG; reporting that as a baseline
would have flattered our method, which is why the gate exists.

---

## Layout

```
src/seeds/            the method and the evaluation machinery
  seeds.py            the feature map
  kernels.py          Gram matrices, including seeds_kernel
  splits.py           nested CV plan; writes the fold indices
  evaluation.py       nested_cv, fold bookkeeping
  parallel.py         worker processes (bit-identical to serial)
  statistics.py       permutation tests, Nadeau–Bengio, Holm
  heads.py            the weighted-aggregate reference (HEADS)
scripts/              experiment driver, baselines, table generation, verifier,
                      synthetic diagnostics (make_synthetic.py)
tests/                pytest suite, including invariance and no-leakage tests
results/raw/          one JSON per (dataset, method) — the source of every number
results/processed/    fold indices, paired tests, property measurements
results/tables/       LaTeX tables, macros and their Markdown mirror (generated)
reproduce/            the entrypoints described above
```


## Data

`scripts/download_data.py` fetches the TU Dortmund datasets from public mirrors
and records a SHA-256 for every file in `data/raw/MANIFEST.json`. Raw data is not
committed (COLLAB alone is 84 MB).

Two provenance notes that affect comparability:

- **REDDIT-BINARY** was only reachable in the isomorphism-deduplicated release
  (1998 graphs, not the original 2000). It is loaded as `version="clean"` and its
  numbers are **not** comparable to published results on the original release.
- Some mirrors list each undirected edge twice in the *same* orientation. The
  reader canonicalises and deduplicates; `tests/test_data.py` pins this, because
  the naive `u < v` filter doubles every degree on those files.


## Citing

See `CITATION.cff`. The weighted-aggregate reference method is HEADS
(Kiouche, Seba & Ourdjini, *Pattern Recognition Letters* 191:89–95, 2025,
[doi:10.1016/j.patrec.2025.02.031](https://doi.org/10.1016/j.patrec.2025.02.031));
its standalone implementation is
[AbdErrahmaneKIOUCHE/HEADS](https://github.com/AbdErrahmaneKIOUCHE/HEADS).

## Licence

MIT, see `LICENSE`.
