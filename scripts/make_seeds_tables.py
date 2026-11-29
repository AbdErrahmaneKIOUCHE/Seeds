"""Tables and macros for the SEEDS manuscript.

Reads ``results/raw/*.json`` and writes the LaTeX tables and macros into
``results/tables/`` (``paper/generated/`` when the manuscript sources are
present) plus a Markdown mirror in ``results/tables/seeds_results.md``.

Three rules are enforced here rather than left to the prose:

* **Published competitors only.**  The comparison table contains methods with a
  citation and a DOI; our own unpublished kernels are refused outright.
* **Nothing is computed here.**  This script formats measurements.  Every cell is
  traceable to a named JSON file; a missing run renders as ``--`` in a table and
  as a visible ``??`` placeholder in a macro, never as a plausible number.
* **Wins are counted, not asserted.**  The head-to-head counts and the best-rival
  comparison are derived from the files, so the manuscript cannot claim a win the
  data does not support.
"""

from __future__ import annotations

import csv
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seeds.utils import UNPUBLISHED_METHOD_PREFIXES  # noqa: E402

RAW = ROOT / "results" / "raw"
#: The manuscript sources are not distributed with the code; without them the
#: LaTeX goes next to the Markdown mirror.
TABLES = ROOT / "results" / "tables"
GEN = ROOT / "paper" / "generated" if (ROOT / "paper" / "main.tex").exists() else TABLES
REPORTS = TABLES

DATASETS = ["MUTAG", "ENZYMES", "MSRC_21C", "PROTEINS_full", "AIDS",
            "IMDB-BINARY", "IMDB-MULTI"]

#: Large social datasets added for the cost study.  They are reported in their
#: own table rather than merged into the main one, because they were added after
#: the main results were frozen and for a different purpose; merging them would
#: silently change every aggregate count in the paper.  Nothing is hidden: the
#: accuracies are reported in full, including where SEEDS is behind.
#: ``REDDIT-BINARY`` is only reachable in the isomorphism-deduplicated release,
#: so it is run and labelled as ``clean`` and is not comparable to published
#: numbers on the original 2000-graph release.
SCALE_DATASETS = [("COLLAB", "original"), ("REDDIT-BINARY", "clean")]

#: The comparison table admits only methods with a citation and a DOI.  These
#: prefixes belong to unpublished work by the same authors, developed alongside
#: this paper but not part of it; including them would turn a comparison against
#: the literature into a comparison against ourselves.  Their code is not part of
#: this repository; any result file under these names is refused rather than
#: tabulated (the same guard applies in ``aggregate_results.py``).
EXCLUDED_PREFIXES = UNPUBLISHED_METHOD_PREFIXES

CONTROLS = [
    ("majority", "Majority class"),
    ("size_features", "Graph-size vector"),
    ("degree_hist", "Degree histogram"),
    ("attr_mean", "Mean node feature"),
]
KERNELS = [
    ("VH", "Vertex histogram"),
    ("WL-1", "WL ($h{=}1$)"),
    ("WL-3", "WL ($h{=}3$)"),
    ("WL-5", "WL ($h{=}5$)"),
    ("WL-OA-3", "WL-OA ($h{=}3$)"),
    ("SP", "Shortest path"),
    ("GS", "Graphlet sampling"),
    ("NH", "Neighbourhood hash"),
    ("NSPD", "NSPD"),
    ("wwl", "WWL"),
]
REFERENCE = [
    ("heads_paper", "Weighted aggregate (published setting)"),
    ("heads", "Weighted aggregate (tuned grid)"),
]
#: Neural baselines.  They enter the table only when their result files declare
#: ``protocol_matched_to_kernels``; a run made under the reduced CPU protocol is
#: refused rather than printed, because a half-trained neural row alongside fully
#: tuned kernels is misleading in the direction that flatters our own method.
GNNS = [
    ("GNN-GCN", "GCN"),
    ("GNN-GIN", "GIN"),
    ("GNN-SAGE", "GraphSAGE"),
    ("GNN-GAT", "GAT"),
]

OURS = [("seeds", "\\textbf{SEEDS}")]

METHODS = ([(k, v, "control") for k, v in CONTROLS]
           + [(k, v, "kernel") for k, v in KERNELS]
           + [(k, v, "gnn") for k, v in GNNS]
           + [(k, v, "reference") for k, v in REFERENCE]
           + [(k, v, "ours") for k, v in OURS])

GROUP_TITLE = {
    "control": "Structure-free controls",
    "kernel": "Published graph kernels",
    "gnn": "Graph neural networks (protocol matched to the kernels)",
    "reference": "Weighted-aggregate reference",
    "ours": "Proposed",
}

ABLATIONS = [
    ("seeds", "\\textbf{SEEDS} (block subset selected)"),
    ("seeds_fixed", "\\quad full library, no selection"),
    ("seeds_entropy", "\\quad entropy profile only"),
    ("seeds_strata", "\\quad entropy strata only"),
    ("seeds_attrmean", "\\quad attribute composition only"),
    ("seeds_weighted", "\\quad weighted aggregate only"),
    ("seeds_no_entropy", "\\quad without entropy profile"),
    ("seeds_no_strata", "\\quad without strata"),
    ("seeds_no_attrmean", "\\quad without composition"),
    ("seeds_no_weighted", "\\quad without weighted aggregate"),
]


def read(ds: str, method: str, version: str = "original") -> dict | None:
    assert not method.startswith(EXCLUDED_PREFIXES), method
    p = RAW / f"{ds}__{version}__{method}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if method.startswith("GNN-") and not d.get("info", {}).get(
            "protocol_matched_to_kernels", False):
        # Present on disk but produced under the reduced protocol: treat as not
        # measured.  scripts/run_gnn_baselines.py --preset fair produces the
        # matched runs; anything else is a development artefact.
        return None
    return d["summary"]


def acc(ds: str, method: str) -> float | None:
    s = read(ds, method)
    return None if s is None else 100 * s["accuracy_mean"]


def esc(s: str) -> str:
    return s.replace("_", "\\_")


def cell(s: dict | None, best: float | None) -> str:
    if s is None:
        return "--"
    v = 100 * s["accuracy_mean"]
    txt = f"{v:.1f}\\,\\tiny$\\pm${100 * s['accuracy_std']:.1f}"
    return f"\\underline{{{txt}}}" if best is not None and abs(v - best) < 1e-9 else txt


def table_main() -> str:
    present = [d for d in DATASETS if any(read(d, m) for m, _, _ in METHODS)]
    best = {}
    for d in present:
        vals = [a for m, _, _ in METHODS if (a := acc(d, m)) is not None]
        best[d] = max(vals) if vals else None
    lines = [
        "\\begin{table}[t]",
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Classification accuracy (\\%), mean and standard deviation over "
        "the shared outer folds of one nested cross-validation protocol. Identical "
        "folds for every method; all hyperparameters selected on inner validation "
        "only. Every competing method is published and identifiable by a DOI; the "
        "controls are reported because omitting them is known to overstate what "
        "graph methods achieve. The best entry per dataset is underlined. Empty "
        "cells did not complete within the compute budget and are reported as "
        "missing rather than imputed.}",
        "\\label{tab:main}",
        "\\begin{tabular}{l" + "c" * len(present) + "}",
        "\\toprule",
        "Method & " + " & ".join(esc(d) for d in present) + " \\\\",
    ]
    last = None
    for m, label, group in METHODS:
        row = [read(d, m) for d in present]
        if all(r is None for r in row):
            continue
        if group != last:
            lines.append("\\midrule")
            lines.append(f"\\multicolumn{{{len(present) + 1}}}{{l}}"
                         f"{{\\itshape {GROUP_TITLE[group]}}} \\\\")
            last = group
        lines.append(f"{label} & "
                     + " & ".join(cell(r, best[d]) for r, d in zip(row, present))
                     + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def table_ablation() -> str:
    present = [d for d in ["MUTAG", "ENZYMES", "MSRC_21C", "PROTEINS_full", "AIDS"]
               if any(read(d, m) for m, _ in ABLATIONS)]
    if not present:
        return ("\\begin{table}[t]\\centering\\small\n"
                "\\caption{Block ablation (pending).}\\label{tab:ablation}\n"
                "\\begin{tabular}{l}\\toprule \\emph{pending} \\\\\\bottomrule"
                "\\end{tabular}\\end{table}\n")
    lines = [
        "\\begin{table}[t]",
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\caption{Block ablation: accuracy (\\%) when the representation is "
        "restricted to, or deprived of, one family of coordinates. The first row "
        "selects the block subset on inner-validation folds; the second uses the "
        "full library with no selection. Same folds, same configuration grid and "
        "same protocol throughout.}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{l" + "c" * len(present) + "}",
        "\\toprule",
        "Variant & " + " & ".join(esc(d) for d in present) + " \\\\",
        "\\midrule",
    ]
    for m, label in ABLATIONS:
        row = [read(d, m) for d in present]
        if all(r is None for r in row):
            continue
        lines.append(f"{label} & " + " & ".join(cell(r, None) for r in row) + " \\\\")
        if m == "seeds_fixed":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def table_stats() -> str:
    src = ROOT / "results" / "processed" / "pairwise_tests.csv"
    if not src.exists():
        return "% pairwise tests not yet generated\n"
    # Scope: the seven main benchmarks only.  The two large social datasets are
    # analysed in Section "Behaviour at Scale" and must not leak into the
    # aggregate head-to-head, or the table would disagree with the counts the
    # abstract quotes.  Filtering on the version string alone would silently
    # drop REDDIT-BINARY (a `clean` release) while admitting COLLAB, which is
    # exactly the kind of inconsistency that makes a table untrustworthy.
    main = {d for d in DATASETS}
    rows = []
    with src.open() as fh:
        for r in csv.DictReader(fh):
            # the deduplicated ("clean") releases carry the same dataset names
            if r["dataset"] not in main or r.get("version") != "original":
                continue
            if {r["method_a"], r["method_b"]} != {"seeds", "heads"}:
                continue
            sign = 1.0 if r["method_a"] == "seeds" else -1.0
            rows.append({
                "dataset": r["dataset"],
                "diff": sign * float(r["mean_diff"]) * 100,
                "lo": sign * float(r["nb_corrected_ci_low"]) * 100,
                "hi": sign * float(r["nb_corrected_ci_high"]) * 100,
                "p": float(r["permutation_p"]),
                "sig": r["significant_holm_0.05"].lower() == "true",
            })
    if not rows:
        return "% no SEEDS/reference pair found\n"
    rows.sort(key=lambda r: -r["diff"])
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{Paired comparison of SEEDS against the tuned weighted-aggregate "
        "reference on the shared outer folds. $\\Delta$ is the mean accuracy "
        "difference in points with the Nadeau--Bengio variance-corrected interval; "
        "$p$ is a paired sign-flip permutation test; the last column applies Holm "
        "correction across datasets.}",
        "\\label{tab:stats}",
        "\\begin{tabular}{lrrrc}\\toprule",
        "Dataset & $\\Delta$ & \\multicolumn{1}{c}{NB interval} & $p$ & Holm $<0.05$ \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(f"{esc(r['dataset'])} & ${r['diff']:+.2f}$ & "
                     f"$[{r['lo']:+.2f}, {r['hi']:+.2f}]$ & "
                     f"{r['p']:.3f} & {'yes' if r['sig'] else 'no'} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def table_rivals() -> str:
    """Where SEEDS stands against the strongest published alternative per dataset.

    This table exists so that the manuscript cannot present a head-to-head win
    against one reference method as if it were a win against the literature.
    """
    present = [d for d in DATASETS if acc(d, "seeds") is not None]
    if not present:
        return "% no SEEDS results yet\n"
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{SEEDS against the strongest alternative measured on each "
        "dataset, including the structure-free controls. A negative gap means a "
        "published method or a control is ahead. We report this comparison "
        "separately so that the head-to-head result of Table~\\ref{tab:stats} is "
        "not read as a claim about the literature as a whole.}",
        "\\label{tab:rivals}",
        "\\begin{tabular}{lrlrr}\\toprule",
        "Dataset & SEEDS & Strongest alternative & Acc. & Gap \\\\\\midrule",
    ]
    for d in present:
        s = acc(d, "seeds")
        rivals = {m: a for m, _, g in METHODS if g != "ours"
                  and (a := acc(d, m)) is not None}
        if not rivals:
            continue
        b = max(rivals, key=rivals.get)
        label = dict((m, l) for m, l, _ in METHODS)[b]
        lines.append(f"{esc(d)} & {s:.1f} & {label} & {rivals[b]:.1f} & "
                     f"${s - rivals[b]:+.1f}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


SENSITIVITY = [
    ("radii", "Ball radii $\\Rad$", [
        ("seeds_sens_radii1", "$\\{1\\}$"),
        ("seeds_sens_radii2", "$\\{1,2\\}$"),
        ("seeds_sens_radii3", "$\\{1,2,3\\}$"),
        ("seeds_sens_radii4", "$\\{1,2,3,4\\}$")]),
    ("strata", "Number of strata $Q$", [
        ("seeds_sens_Q2", "2"), ("seeds_sens_Q3", "3"), ("seeds_sens_Q4", "4"),
        ("seeds_sens_Q5", "5"), ("seeds_sens_Q6", "6"), ("seeds_sens_Q8", "8")]),
    ("kappa", "Region cap $\\kappa$", [
        ("seeds_sens_kappa20", "20"), ("seeds_sens_kappa40", "40"),
        ("seeds_sens_kappa60", "60"), ("seeds_sens_kappa100", "100")]),
    ("channels", "Entropy channels $\\Chan$", [
        ("seeds_sens_ch_vn", "vN only"),
        ("seeds_sens_ch_ren", "R\\'enyi-2 only"),
        ("seeds_sens_ch_deg", "degree only"),
        ("seeds_sens_ch_vn+ren", "vN + R\\'enyi-2"),
        ("seeds_sens_ch_vn+ren+deg", "all three")]),
]

#: The reference cell of the sweep: the configuration every factor is varied
#: around.  Named here so the caption can state it rather than leaving the
#: reader to infer it.
SENS_REFERENCE = {"radii": "seeds_sens_radii2", "strata": "seeds_sens_Q4",
                  "kappa": "seeds_sens_kappa60",
                  "channels": "seeds_sens_ch_vn+ren+deg"}

SENS_DATASETS = ["MUTAG", "MSRC_21C", "ENZYMES"]


def table_sensitivity() -> str:
    """One-factor-at-a-time sweep, reported as a diagnostic.

    Every row is a single fixed configuration on the same outer folds; only the
    SVM regularisation is selected inside.  None of these numbers is used to
    choose the operating point of the main table -- that choice is made by the
    inner loop on training folds -- and the sweep was run after the main results
    were frozen.
    """
    present = [d for d in SENS_DATASETS
               if any(acc(d, tag) is not None
                      for _, _, rows in SENSITIVITY for tag, _ in rows)]
    if not present:
        return "% sensitivity sweep not yet run\n"
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{One-factor-at-a-time sensitivity of SEEDS. Each row is a "
        "single fixed configuration evaluated on the same outer folds, with the "
        "full block library and no inner selection over configurations; the "
        "reference cell (marked $\\dagger$) is "
        "$\\Rad=\\{1,2\\}$, $Q=4$, $\\kappa=60$, all three channels. These "
        "numbers are diagnostic: they were produced after the main results were "
        "frozen and are not used to select the operating point reported in "
        "Table~\\ref{tab:main}.}",
        "\\label{tab:sensitivity}",
        "\\begin{tabular}{ll" + "r" * len(present) + "}\\toprule",
        "Factor & Value & " + " & ".join(esc(d) for d in present) + " \\\\\\midrule",
    ]
    for fi, (fac, flabel, rows) in enumerate(SENSITIVITY):
        avail = [(tag, lab) for tag, lab in rows
                 if any(acc(d, tag) is not None for d in present)]
        if not avail:
            continue
        if fi:
            lines.append("\\midrule")
        for j, (tag, lab) in enumerate(avail):
            mark = "$^\\dagger$" if SENS_REFERENCE.get(fac) == tag else ""
            head = flabel if j == 0 else ""
            cells = []
            for d in present:
                a = acc(d, tag)
                cells.append("--" if a is None else f"{a:.1f}")
            lines.append(f"{head} & {lab}{mark} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def table_cosnorm() -> str:
    """Cosine normalisation of node attributes: measured, not asserted."""
    present = [d for d in DATASETS if acc(d, "seeds_cosnorm") is not None
               and acc(d, "seeds") is not None]
    if not present:
        return "% cosine-normalisation ablation not yet run\n"
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{Effect of cosine-normalising the node attributes. Both rows "
        "use the identical pipeline, grid and outer folds; they differ only in "
        "\\texttt{normalize\\_attrs}. A negative $\\Delta$ means the "
        "normalisation costs accuracy.}",
        "\\label{tab:cosnorm}",
        "\\begin{tabular}{l" + "r" * len(present) + "}\\toprule",
        "Attribute scaling & " + " & ".join(esc(d) for d in present) + " \\\\\\midrule",
    ]
    raw = [acc(d, "seeds") for d in present]
    cos = [acc(d, "seeds_cosnorm") for d in present]
    lines.append("Raw attributes (default) & "
                 + " & ".join(f"{v:.1f}" for v in raw) + " \\\\")
    lines.append("Cosine normalised & "
                 + " & ".join(f"{v:.1f}" for v in cos) + " \\\\\\midrule")
    lines.append("$\\Delta$ (normalised $-$ raw) & "
                 + " & ".join(f"${c - r:+.1f}$" for r, c in zip(raw, cos)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def friedman() -> dict | None:
    """Friedman test with the Iman--Davenport correction, complete cases only.

    Methods measured on every dataset are ranked per dataset (rank 1 = best,
    average ranks on ties).  Reported with the caveat that with this many
    datasets the test has little power; it is not evidence of equivalence.
    """
    from scipy import stats

    present = [d for d in DATASETS if acc(d, "seeds") is not None]
    cand = [m for m, _, _ in METHODS
            if all(acc(d, m) is not None for d in present)]
    n, k = len(present), len(cand)
    if n < 3 or k < 3:
        return None
    ranks = {m: [] for m in cand}
    for d in present:
        vals = [(-acc(d, m), m) for m in cand]          # higher accuracy = rank 1
        order = sorted(vals)
        # average ranks over ties
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and abs(order[j + 1][0] - order[i][0]) < 1e-9:
                j += 1
            r = (i + j) / 2 + 1
            for _, m in order[i:j + 1]:
                ranks[m].append(r)
            i = j + 1
    avg = {m: sum(v) / n for m, v in ranks.items()}
    s = sum(r * r for r in avg.values())
    chi2 = 12 * n / (k * (k + 1)) * (s - k * (k + 1) ** 2 / 4)
    denom = n * (k - 1) - chi2
    if denom <= 0:
        ff, p = float("inf"), 0.0
    else:
        ff = (n - 1) * chi2 / denom
        p = float(stats.f.sf(ff, k - 1, (k - 1) * (n - 1)))
    return {"datasets": present, "methods": cand, "avg_rank": avg,
            "chi2": chi2, "F": ff, "p": p, "n": n, "k": k}


def _pfmt(p: float) -> str:
    """Format a p-value without ever printing a misleading exact zero."""
    return "< 10^{-4}" if p < 1e-4 else f"= {p:.4f}"


def table_friedman() -> str:
    fr = friedman()
    if fr is None:
        return "% Friedman test: not enough complete cases\n"
    order = sorted(fr["avg_rank"], key=fr["avg_rank"].get)
    label = dict((m, l) for m, l, _ in METHODS)
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{Average rank over the "
        f"{fr['n']} datasets on which every listed method was measured "
        f"({fr['k']} methods, complete cases only; rank 1 is best, ties averaged). "
        "Friedman $\\chi^2_F = " + f"{fr['chi2']:.2f}$, Iman--Davenport "
        f"$F_F = {fr['F']:.2f}$ on $({fr['k'] - 1}, {(fr['k'] - 1) * (fr['n'] - 1)})$ "
        f"degrees of freedom, $p {_pfmt(fr['p'])}$. "
        "With this many datasets the test has little power, and a rank ordering "
        "is not a per-dataset guarantee; we report it because it is standard, "
        "not because it settles the comparison.}",
        "\\label{tab:friedman}",
        "\\begin{tabular}{lr}\\toprule",
        "Method & Average rank \\\\\\midrule",
    ]
    for m in order:
        lines.append(f"{label[m]} & {fr['avg_rank'][m]:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


CACHE = ROOT / "results" / "cache" / "grakel"
#: ``results/cache/`` is a derived artefact and is not committed, so a fresh
#: clone has no cached status file to read. The driver also writes a copy of
#: each status file to ``results/status/``, which is committed; the two carry
#: the same records, so the table can be rebuilt from either. The cache is
#: preferred when present because a local re-run updates it first.
STATUS = ROOT / "results" / "status"


def status_file(dataset: str, version: str) -> Path | None:
    """Locate the recorded kernel statuses for one dataset release.

    Returns the cached file when a run has produced one, otherwise the
    committed copy, otherwise ``None`` so the caller reports nothing rather
    than inventing a status.
    """
    for candidate in (CACHE / f"{dataset}__{version}" / "grakel_status.json",
                      STATUS / f"{dataset}__{version}.json"):
        if candidate.exists():
            return candidate
    return None


def table_scale_status() -> str:
    """Why each missing cell of Table~ref{tab:scale} is missing.

    A blank cell in a comparison table is ambiguous: it can mean the method was
    not tried, was tried and failed, or was omitted because it did badly.  This
    table removes the ambiguity by recording the machine-readable status of every
    run that did not produce a number.
    """
    rows = []
    label = dict((m, l) for m, l, _ in METHODS)
    for ds, ver in SCALE_DATASETS:
        st = status_file(ds, ver)
        if st is not None:
            for k, v in json.loads(st.read_text()).items():
                if v.get("status") == "ok":
                    continue
                # A cached failure is a missing cell only if the cell is still
                # missing. A later run under a larger budget writes a result
                # file without clearing the cache, and the ledger would then
                # deny an accuracy that the scale table prints.
                if read(ds, k, ver) is not None:
                    continue
                rows.append((ds, label.get(k, k), v.get("status"),
                             v.get("memory_budget_gb"), v.get("limit_seconds")))
        for m in ("wwl", "seeds", "heads", "heads_paper"):
            nr = RAW / f"{ds}__{ver}__{m}__not_run.json"
            if nr.exists() and read(ds, m, ver) is None:
                d = json.loads(nr.read_text())
                rows.append((ds, label.get(m, m), d.get("reason", "not run"),
                             d.get("memory_budget_gb"), None))
        # A method that is neither measured nor accounted for is itself a
        # finding: an unexplained blank is what this table exists to prevent.
        accounted = {r[1] for r in rows if r[0] == ds}
        for k, lab, grp in METHODS:
            if grp in ("control", "ours") or lab in accounted:
                continue
            if read(ds, k, ver) is None:
                rows.append((ds, lab, "no status recorded -- verify", None, None))
    if not rows:
        return "% no missing cells to explain\n"
    pretty = {"out_of_memory": "out of memory",
              "descriptor_stage_exceeded_wall_clock_budget":
                  "descriptor stage beyond budget",
              "timeout": "wall-clock cap exceeded",
              "failed": "failed",
              "infeasible_pair_count": "pair count beyond budget",
              "exceeded_wall_clock_budget": "wall-clock budget exceeded",
              "descriptor_stage_exceeded_wall_clock_budget":
                  "descriptor stage beyond budget"}
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{Every entry missing from Table~\\ref{tab:scale}, and why. "
        "Statuses are recorded by the experiment driver, not written by hand. "
        "An out-of-memory result is a statement about a specific implementation "
        "on a machine with a fixed memory budget, not about the method: the "
        "Weisfeiler--Lehman family admits far leaner implementations than the "
        "one we ran, and we make no claim about those.}",
        "\\label{tab:scalestatus}",
        "\\begin{tabular}{llp{5.2cm}}\\toprule",
        "Dataset & Method & Status \\\\\\midrule",
    ]
    for ds, m, s, mem, lim in rows:
        extra = ""
        if s == "out_of_memory" and mem:
            extra = f" ({mem}\\,GB budget)"
        elif s == "timeout" and lim:
            extra = f" ({lim:.0f}\\,s cap)"
        lines.append(f"{esc(ds)} & {m} & {pretty.get(s, esc(str(s)))}{extra} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


SCALE_PROPS = ROOT / "results" / "processed" / "seeds_scale_properties.json"


def scale_props() -> dict | None:
    return json.loads(SCALE_PROPS.read_text()) if SCALE_PROPS.exists() else None


def table_scale_cost() -> str:
    """Cold-cache kernel construction on the large datasets, SEEDS versus WWL."""
    pr = scale_props()
    if not pr:
        return "% scale cost measurement not yet run\n"
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{Wall-clock seconds to build one kernel matrix from scratch on "
        "the first $N$ graphs of each large dataset, same process, same machine, "
        "nothing cached. The ratio grows with $N$ because SEEDS computes one "
        "descriptor per graph while the transport baseline solves one "
        "optimal-transport problem per pair.}",
        "\\label{tab:scalecost}",
        "\\begin{tabular}{lrrrr}\\toprule",
        "Dataset & $N$ & SEEDS (s) & WWL (s) & ratio \\\\\\midrule",
    ]
    first = True
    for ds, rec in pr.items():
        rows = rec.get("cost_comparison", [])
        if not rows:
            continue
        if not first:
            lines.append("\\midrule")
        first = False
        for j, r in enumerate(rows):
            head = esc(ds) if j == 0 else ""
            lines.append(f"{head} & {r['n_graphs']} & {r['seeds_seconds']:.2f} & "
                         f"{r['wwl_seconds']:.2f} & $\\times{r['ratio']:.1f}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


COLLAB_TIMING = ROOT / "results" / "processed" / "collab_profile_timing.json"


def scale_accuracy_macros() -> str:
    """SEEDS accuracy on the large datasets, as macros."""
    out = []
    for ds, ver, name in (("COLLAB", "original", "sdColSeedsAcc"),
                          ("REDDIT-BINARY", "clean", "sdRedSeedsAcc")):
        s = read(ds, "seeds", version=ver)
        val = "??" if s is None else format(100 * s["accuracy_mean"], ".1f")
        out.append("\\newcommand{\\" + name + "}{" + val + "}")
    return "\n".join(out) + "\n"


def collab_timing_macros() -> str:
    names = ["sdColTotalMin", "sdColMedianMs", "sdColMeanMs", "sdColMaxMs",
             "sdColTailShare", "sdColCorrEdges"]
    if not COLLAB_TIMING.exists():
        return "\n".join(f"\\newcommand{{\\{n}}}{{??}}" for n in names) + "\n"
    d = json.loads(COLLAB_TIMING.read_text())
    return "\n".join([
        f"\\newcommand{{\\sdColTotalMin}}{{{d['total_seconds'] / 60:.0f}}}",
        f"\\newcommand{{\\sdColMedianMs}}{{{d['ms_per_graph_median']:.0f}}}",
        f"\\newcommand{{\\sdColMeanMs}}{{{d['ms_per_graph_mean']:.0f}}}",
        f"\\newcommand{{\\sdColMaxMs}}{{{d['ms_per_graph_max'] / 1000:.1f}}}",
        f"\\newcommand{{\\sdColTailShare}}{{{100 * d['share_of_time_in_slowest_5pct']:.0f}}}",
        f"\\newcommand{{\\sdColCorrEdges}}{{{d['corr_time_vs_edges']:.3f}}}",
    ]) + "\n"


def scale_headtohead_macros() -> str:
    """SEEDS against the weighted-aggregate reference on the two large datasets.

    Reported separately from the main head-to-head so that the counts quoted in
    the abstract keep their stated scope.
    """
    out = []
    for ds, ver, tag in (("COLLAB", "original", "Col"),
                         ("REDDIT-BINARY", "clean", "Red")):
        a = read(ds, "seeds", version=ver)
        b = read(ds, "heads", version=ver)
        val = "??" if (a is None or b is None) else format(
            100 * (a["accuracy_mean"] - b["accuracy_mean"]), "+.1f")
        out.append("\\newcommand{\\sdScaleRefGap" + tag + "}{" + val + "}")
        rb = "??" if b is None else format(100 * b["accuracy_mean"], ".1f")
        out.append("\\newcommand{\\sdScaleRef" + tag + "}{" + rb + "}")
    return "\n".join(out) + "\n"


def scale_macros() -> str:
    pr = scale_props()
    names = ["sdScaleBackoffRed", "sdScaleBackoffCol", "sdScaleInvMax",
             "sdScaleDescRed", "sdScaleDescCol", "sdScalePeak",
             "sdScaleRatioMax", "sdScaleNmax", "sdScalePsdMin"]
    if not pr:
        return "\n".join(f"\\newcommand{{\\{n}}}{{??}}" for n in names) + "\n"
    out = []
    tag = {"REDDIT-BINARY": "Red", "COLLAB": "Col"}
    for ds, rec in pr.items():
        if ds in tag:
            out.append(f"\\newcommand{{\\sdScaleBackoff{tag[ds]}}}"
                       f"{{{100 * rec['backoff']['fraction_any_backoff']:.0f}}}")
            out.append(f"\\newcommand{{\\sdScaleDesc{tag[ds]}}}"
                       f"{{{rec['descriptor']['ms_per_graph']:.0f}}}")
    inv = max(r["invariance_relative_gram_change"] for r in pr.values())
    out.append(f"\\newcommand{{\\sdScaleInvMax}}{{{_sci(inv)}}}")
    mn = min(r["min_eigenvalue"] for r in pr.values())
    out.append(f"\\newcommand{{\\sdScalePsdMin}}{{{_sci(abs(mn))}}}")
    out.append(f"\\newcommand{{\\sdScalePeak}}"
               f"{{{max(r['descriptor']['peak_rss_mb'] for r in pr.values()):.0f}}}")
    allrows = [r for rec in pr.values() for r in rec.get("cost_comparison", [])]
    if allrows:
        out.append(f"\\newcommand{{\\sdScaleRatioMax}}"
                   f"{{{max(r['ratio'] for r in allrows):.0f}}}")
        out.append(f"\\newcommand{{\\sdScaleNmax}}"
                   f"{{{max(r['n_graphs'] for r in allrows)}}}")
    have = {x.split("{")[1].split("}")[0].lstrip("\\") for x in out}
    for n in names:
        if n not in have:
            out.append(f"\\newcommand{{\\{n}}}{{??}}")
    return "\n".join(out) + "\n"


def table_scale() -> str:
    """Accuracy on the two large social datasets, reported separately."""
    rows = []
    for m, label, grp in METHODS:
        cells = []
        for ds, ver in SCALE_DATASETS:
            s = read(ds, m, version=ver)
            cells.append(None if s is None else 100 * s["accuracy_mean"])
        if all(c is None for c in cells):
            continue
        rows.append((label, grp, cells))
    if not rows:
        return "% scale datasets not yet run\n"
    best = [max((c[i] for _, g, c in rows if g != "ours" and c[i] is not None),
                default=None) for i in range(len(SCALE_DATASETS))]
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{Accuracy on two large social datasets, added after the main "
        "results were frozen to measure how the construction behaves when graphs "
        "are large (REDDIT-BINARY: 430 vertices per graph on average) or dense "
        "(COLLAB: 2457 edges per graph on average). Neither carries node "
        "attributes, so both lie outside the regime the method targets and we do "
        "not fold them into the aggregate counts of Section~\\ref{sec:results}. "
        "An empty cell is a kernel that exceeded the wall-clock cap; we report "
        "the cap rather than a number obtained under different conditions. "
        "REDDIT-BINARY is the isomorphism-deduplicated release, the only one "
        "reachable to us, and is therefore not comparable to published numbers "
        "on the original release.}",
        "\\label{tab:scale}",
        "\\begin{tabular}{l" + "r" * len(SCALE_DATASETS) + "}\\toprule",
        "Method & " + " & ".join(f"{esc(d)} ({v})" for d, v in SCALE_DATASETS)
        + " \\\\\\midrule",
    ]
    for label, grp, cells in rows:
        cs = []
        for i, c in enumerate(cells):
            if c is None:
                cs.append("--")
            elif best[i] is not None and abs(c - best[i]) < 1e-9:
                cs.append(f"\\underline{{{c:.1f}}}")
            else:
                cs.append(f"{c:.1f}")
        lines.append(f"{label} & " + " & ".join(cs) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


MACROS: dict[str, tuple[str, str]] = {}
for _ds, _tag in [("MUTAG", "Mutag"), ("ENZYMES", "Enz"), ("MSRC_21C", "Msrc"),
                  ("PROTEINS_full", "Prot"), ("AIDS", "Aids"),
                  ("IMDB-BINARY", "Imdbb"), ("IMDB-MULTI", "Imdbm")]:
    for _m, _mt in [("seeds", "Seeds"), ("heads", "Ref"), ("heads_paper", "RefPub"),
                    ("seeds_fixed", "Fixed"), ("seeds_weighted", "Wgt"),
                    ("seeds_attrmean", "Comp"), ("seeds_strata", "Str"),
                    ("seeds_entropy", "Ent"), ("wwl", "Wwl"),
                    ("seeds_cosnorm", "Cos"), ("attr_mean", "AttrCtl"),
                    ("seeds_no_entropy", "NoEnt"), ("seeds_no_strata", "NoStr"),
                    ("seeds_no_attrmean", "NoComp"),
                    ("seeds_no_weighted", "NoWgt")]:
        MACROS[f"sd{_tag}{_mt}"] = (_ds, _m)


def macros() -> str:
    out = ["% auto-generated by scripts/make_seeds_tables.py -- do not edit"]
    for name, (ds, m) in MACROS.items():
        a = acc(ds, m)
        out.append(f"\\newcommand{{\\{name}}}{{{'??' if a is None else f'{a:.1f}'}}}")

    # head-to-head counts against each form of the reference method
    diffs = []
    for tag, key in (("Tuned", "heads"), ("Pub", "heads_paper")):
        w = t = 0
        for d in DATASETS:
            a, b = acc(d, "seeds"), acc(d, key)
            if a is None or b is None:
                continue
            t += 1
            w += a > b
            if key == "heads":
                diffs.append(a - b)
        out.append(f"\\newcommand{{\\sdWins{tag}}}{{{w}}}")
        out.append(f"\\newcommand{{\\sdTotal{tag}}}{{{t}}}")
    if diffs:
        n = len(diffs)
        w = sum(d > 0 for d in diffs)
        p = min(1.0, 2 * sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n)
        out.append(f"\\newcommand{{\\sdSignP}}{{{p:.4f}}}")
        out.append(f"\\newcommand{{\\sdMeanGain}}{{{sum(diffs) / n:.2f}}}")

    # how often SEEDS is the best entry in the table, and where it is not
    bestcnt = tot = 0
    behind = []
    for d in DATASETS:
        s = acc(d, "seeds")
        if s is None:
            continue
        rivals = {m: a for m, _, g in METHODS if g != "ours"
                  and (a := acc(d, m)) is not None}
        if not rivals:
            continue
        tot += 1
        if s >= max(rivals.values()) - 1e-9:
            bestcnt += 1
        else:
            behind.append(d)
    out.append(f"\\newcommand{{\\sdBestCount}}{{{bestcnt}}}")
    out.append(f"\\newcommand{{\\sdBestTotal}}{{{tot}}}")
    out.append("\\newcommand{\\sdBehindList}{"
               + (", ".join(esc(d) for d in behind) if behind else "none") + "}")

    # How many of the seven main datasets carry a difference that survives Holm
    # correction.  The dataset must be checked as well as the version: COLLAB
    # also carries the ``original`` version string but belongs to the scale
    # study, and counting it here would report a figure drawn from eight
    # datasets under a heading that says seven.  The direction is fixed too, so
    # that a mirrored row cannot be counted a second time.
    nsig = 0
    src = ROOT / "results" / "processed" / "pairwise_tests.csv"
    if src.exists():
        with src.open() as fh:
            for r in csv.DictReader(fh):
                if (r["dataset"] in DATASETS
                        and r.get("version") == "original"
                        and r["method_a"] == "seeds" and r["method_b"] == "heads"
                        and r["significant_holm_0.05"].lower() == "true"):
                    nsig += 1
    out.append(f"\\newcommand{{\\sdNSig}}{{{nsig}}}")

    # How the inner-CV block selection compares with fixed variants, measured.
    # These are post-hoc observations: the fixed variants were run as ablations,
    # not pre-registered as the headline configuration, so they are reported and
    # not promoted.
    FIXED = ["seeds_fixed", "seeds_no_entropy", "seeds_no_strata",
             "seeds_no_attrmean", "seeds_no_weighted", "seeds_entropy",
             "seeds_strata", "seeds_attrmean", "seeds_weighted"]
    gaps, worse = [], []
    for d in DATASETS:
        s = acc(d, "seeds")
        alt = [a for m in FIXED if (a := acc(d, m)) is not None]
        if s is None or not alt:
            continue
        gaps.append(max(alt) - s)
        if max(alt) > s + 1e-9:
            worse.append(d)
    if gaps:
        out.append(f"\\newcommand{{\\sdSelWorseCount}}{{{len(worse)}}}")
        out.append(f"\\newcommand{{\\sdSelTotal}}{{{len(gaps)}}}")
        out.append(f"\\newcommand{{\\sdSelMaxGap}}{{{max(gaps):.1f}}}")
        out.append("\\newcommand{\\sdSelWorseList}{"
                   + (", ".join(esc(d) for d in worse) if worse else "none") + "}")

    # datasets where a published method or control beats SEEDS, with the winner
    beaten = []
    for d in DATASETS:
        s = acc(d, "seeds")
        if s is None:
            continue
        rivals = {m: a for m, _, g in METHODS if g != "ours"
                  and (a := acc(d, m)) is not None}
        if rivals and max(rivals.values()) > s + 1e-9:
            b = max(rivals, key=rivals.get)
            lbl = dict((m, l) for m, l, _ in METHODS)[b]
            beaten.append(f"{esc(d)} ({lbl}, {rivals[b] - s:+.1f})")
    out.append("\\newcommand{\\sdBehindDetail}{"
               + ("; ".join(beaten) if beaten else "none") + "}")

    # cosine-normalisation deltas, in both directions
    dl = {}
    for d in DATASETS:
        a, b = acc(d, "seeds"), acc(d, "seeds_cosnorm")
        if a is not None and b is not None:
            dl[d] = b - a
    if dl:
        worst = min(dl, key=dl.get)
        best = max(dl, key=dl.get)
        out.append(f"\\newcommand{{\\sdCosWorstName}}{{{esc(worst)}}}")
        out.append(f"\\newcommand{{\\sdCosWorst}}{{{abs(dl[worst]):.1f}}}")
        out.append(f"\\newcommand{{\\sdCosBestName}}{{{esc(best)}}}")
        out.append(f"\\newcommand{{\\sdCosBest}}{{{dl[best]:+.1f}}}")
        out.append(f"\\newcommand{{\\sdCosNZero}}{{{sum(abs(v) < 0.05 for v in dl.values())}}}")
        out.append(f"\\newcommand{{\\sdCosNTotal}}{{{len(dl)}}}")

    fr = friedman()
    if fr is not None:
        rk = fr["avg_rank"]
        best = min(rk, key=rk.get)
        lbl = dict((m, l) for m, l, _ in METHODS)[best]
        lbl = lbl.replace("\\textbf{", "").replace("}", "")
        out += [
            f"\\newcommand{{\\sdFriedChi}}{{{fr['chi2']:.2f}}}",
            f"\\newcommand{{\\sdFriedF}}{{{fr['F']:.2f}}}",
            f"\\newcommand{{\\sdFriedP}}{{{'<10^{-4}' if fr['p'] < 1e-4 else format(fr['p'], '.4f')}}}",
            f"\\newcommand{{\\sdFriedN}}{{{fr['n']}}}",
            f"\\newcommand{{\\sdFriedK}}{{{fr['k']}}}",
            f"\\newcommand{{\\sdRankSeeds}}{{{rk.get('seeds', float('nan')):.2f}}}",
            f"\\newcommand{{\\sdRankBestName}}{{{lbl}}}",
            f"\\newcommand{{\\sdRankBest}}{{{rk[best]:.2f}}}",
        ]
    else:
        for nm in ("sdFriedChi", "sdFriedF", "sdFriedP", "sdFriedN", "sdFriedK",
                   "sdRankSeeds", "sdRankBestName", "sdRankBest"):
            out.append(f"\\newcommand{{\\{nm}}}{{??}}")
    return "\n".join(out) + "\n"


def markdown() -> str:
    out = ["# SEEDS: measured results", "",
           "Identical outer folds for every method; hyperparameters selected on",
           "inner validation only. Accuracy in percent, mean +- std.", ""]
    present = [d for d in DATASETS if any(read(d, m) for m, _, _ in METHODS)]
    out.append("| method | " + " | ".join(present) + " |")
    out.append("| --- | " + " | ".join("---" for _ in present) + " |")
    for m, label, _ in METHODS:
        row = [acc(d, m) for d in present]
        if all(r is None for r in row):
            continue
        plain = (label.replace("\\textbf{", "").replace("}", "")
                      .replace("{", "").replace("$", "").replace("\\", ""))
        out.append(f"| {plain} | "
                   + " | ".join("--" if r is None else f"{r:.1f}" for r in row) + " |")
    out += ["", "## Block ablation", "",
            "| variant | " + " | ".join(present) + " |",
            "| --- | " + " | ".join("---" for _ in present) + " |"]
    for m, label in ABLATIONS:
        row = [acc(d, m) for d in present]
        if all(r is None for r in row):
            continue
        plain = (label.replace("\\quad ", "  ").replace("\\textbf{", "")
                      .replace("}", "").replace("{", "").replace("\\", ""))
        out.append(f"| {plain} | "
                   + " | ".join("--" if r is None else f"{r:.1f}" for r in row) + " |")
    missing = [(d, m) for d in present for m, _, _ in METHODS if read(d, m) is None]
    if missing:
        out += ["", "## Not measured", ""] + [f"- {d} / {m}" for d, m in missing]
    return "\n".join(out) + "\n"


PROPS = ROOT / "results" / "processed" / "seeds_properties.json"


def properties() -> dict | None:
    return json.loads(PROPS.read_text()) if PROPS.exists() else None


def table_cost() -> str:
    """Cold-cache wall-clock for one kernel matrix: SEEDS versus the transport
    baseline, same machine, same graphs, nothing cached."""
    pr = properties()
    if not pr or "cost_comparison" not in pr:
        return "% cost comparison not yet measured\n"
    cc = pr["cost_comparison"]
    rows = cc["rows"]
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{Wall-clock seconds to build one kernel matrix from scratch on "
        f"the first $N$ graphs of {esc(cc['dataset'])}, measured in the same "
        "process on the same machine with no cached descriptor or distance "
        "matrix. SEEDS builds one descriptor per graph and forms the Gram matrix "
        "by inner products; WWL solves one exact optimal-transport problem per "
        "pair of graphs. Doubling $N$ multiplies the SEEDS time by about two and "
        "the WWL time by about four, which is the difference between a linear "
        "and a quadratic number of graph-level operations.}",
        "\\label{tab:cost}",
        "\\begin{tabular}{rrrr}\\toprule",
        "$N$ & SEEDS (s) & WWL (s) & ratio \\\\\\midrule",
    ]
    for r in rows:
        lines.append(f"{r['n_graphs']} & {r['seeds_seconds']:.2f} & "
                     f"{r['wwl_seconds']:.2f} & $\\times{r['ratio']:.1f}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def property_macros() -> str:
    pr = properties()
    out = ["% auto-generated from results/processed/seeds_properties.json"]
    if not pr:
        for nm in ("sdInvMax", "sdInvMaxTight", "sdInvDatasets", "sdPsdN",
                   "sdPsdMin", "sdCostMs", "sdCostDim", "sdBackoffNote",
                   "sdCostRatioMax", "sdCostNmax"):
            out.append(f"\\newcommand{{\\{nm}}}{{??}}")
        return "\n".join(out) + "\n"
    inv = pr["invariance"]
    dflt = max(v["default"] for v in inv.values())
    tight = max(v["tight_budget"] for v in inv.values())
    out.append(f"\\newcommand{{\\sdInvMax}}{{{dflt:.1e}}}".replace("e-", "\\cdot 10^{-") + "")
    out[-1] = f"\\newcommand{{\\sdInvMax}}{{{_sci(dflt)}}}"
    out.append(f"\\newcommand{{\\sdInvMaxTight}}{{{_sci(tight)}}}")
    out.append(f"\\newcommand{{\\sdInvDatasets}}{{{len(inv)}}}")
    ps = pr["psd"]
    out.append(f"\\newcommand{{\\sdPsdN}}{{{ps['n_gram_matrices']}}}")
    out.append(f"\\newcommand{{\\sdPsdMin}}{{{_sci(abs(ps['min_eigenvalue_overall']))}}}")
    cost = pr["cost"]
    ms = [v["ms_per_graph"] for v in cost.values()]
    dims = [v["feature_dim"] for v in cost.values()]
    out.append(f"\\newcommand{{\\sdCostMs}}{{{min(ms):.0f}--{max(ms):.0f}}}")
    out.append(f"\\newcommand{{\\sdCostDim}}{{{min(dims)}--{max(dims)}}}")
    # did the radius back-off ever fire at the default configuration?
    fired = any(int(k) < max(int(x) for x in v["effective_radius_counts"])
                and False for v in cost.values() for k in v["effective_radius_counts"])
    nominal = {1, 2}
    ever = any(set(int(k) for k in v["effective_radius_counts"]) - nominal
               or len(set(int(k) for k in v["effective_radius_counts"])) < 2
               for v in cost.values())
    out.append("\\newcommand{\\sdBackoffNote}{"
               + ("the back-off fires on at least one vertex" if ever else
                  "the back-off never fires: every vertex is described at its "
                  "nominal radius") + "}")
    if "cost_comparison" in pr and pr["cost_comparison"]["rows"]:
        rr = pr["cost_comparison"]["rows"]
        out.append(f"\\newcommand{{\\sdCostRatioMax}}{{{max(r['ratio'] for r in rr):.0f}}}")
        out.append(f"\\newcommand{{\\sdCostNmax}}{{{max(r['n_graphs'] for r in rr)}}}")
    else:
        out += ["\\newcommand{\\sdCostRatioMax}{??}",
                "\\newcommand{\\sdCostNmax}{??}"]
    return "\n".join(out) + "\n"


def _sci(x: float) -> str:
    """LaTeX scientific notation, e.g. 2.4\\cdot 10^{-15}."""
    if x == 0:
        return "0"
    e = 0
    while abs(x) < 1:
        x *= 10
        e -= 1
    while abs(x) >= 10:
        x /= 10
        e += 1
    return f"{x:.1f}\\cdot 10^{{{e}}}"


SCALING = ROOT / "results" / "processed" / "seeds_scaling.json"


def scaling() -> dict | None:
    return json.loads(SCALING.read_text()) if SCALING.exists() else None


def table_scaling() -> str:
    sc = scaling()
    if not sc or not sc.get("vertex_scaling"):
        return "% vertex-scaling measurement not yet run\n"
    lines = [
        "\\begin{table}[t]\\centering\\small",
        "\\caption{Descriptor time per graph as a function of the number of "
        "vertices, on Erd\\H{o}s--R\\'enyi graphs of constant average degree, with "
        "the von Neumann channel enabled and disabled. Doubling $n$ roughly "
        "doubles the time in both settings, as Proposition~\\ref{prop:cost} "
        "predicts: the per-vertex work is bounded by the region cap and does not "
        "grow with $n$. The last column is the fraction of the time attributable "
        "to the eigendecomposition, which the closed-form R\\'enyi-2 and degree "
        "channels avoid entirely.}",
        "\\label{tab:scaling}",
        "\\begin{tabular}{rrrr}\\toprule",
        "$n$ & with vN (ms) & without vN (ms) & vN share \\\\\\midrule",
    ]
    for r in sc["vertex_scaling"]:
        lines.append(f"{r['n_vertices']} & {r['with_vn_ms_per_graph']:.1f} & "
                     f"{r['without_vn_ms_per_graph']:.1f} & "
                     f"{100 * r['vn_share']:.0f}\\% \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def scaling_macros() -> str:
    sc = scaling()
    out = []
    if not sc:
        for nm in ("sdPeakMb", "sdDescMb", "sdVnShare"):
            out.append(f"\\newcommand{{\\{nm}}}{{??}}")
        return "\n".join(out) + "\n"
    pm = [v for v in sc.get("peak_memory", {}).values() if "peak_rss_mb" in v]
    if pm:
        out.append(f"\\newcommand{{\\sdPeakMb}}{{{max(v['peak_rss_mb'] for v in pm):.0f}}}")
        out.append(f"\\newcommand{{\\sdDescMb}}{{{max(v['descriptor_mb'] for v in pm):.1f}}}")
    else:
        out += ["\\newcommand{\\sdPeakMb}{??}", "\\newcommand{\\sdDescMb}{??}"]
    vs = sc.get("vertex_scaling", [])
    if vs:
        shares = [100 * r["vn_share"] for r in vs]
        out.append(f"\\newcommand{{\\sdVnShare}}{{{min(shares):.0f}--{max(shares):.0f}}}")
    else:
        out.append("\\newcommand{\\sdVnShare}{??}")
    return "\n".join(out) + "\n"


def main() -> int:
    GEN.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (GEN / "tab_main.tex").write_text(table_main() + "\n")
    (GEN / "tab_ablation.tex").write_text(table_ablation() + "\n")
    (GEN / "tab_stats.tex").write_text(table_stats() + "\n")
    (GEN / "tab_rivals.tex").write_text(table_rivals() + "\n")
    (GEN / "tab_sensitivity.tex").write_text(table_sensitivity() + "\n")
    (GEN / "tab_cosnorm.tex").write_text(table_cosnorm() + "\n")
    (GEN / "tab_friedman.tex").write_text(table_friedman() + "\n")
    (GEN / "tab_cost.tex").write_text(table_cost() + "\n")
    (GEN / "tab_scaling.tex").write_text(table_scaling() + "\n")
    (GEN / "tab_scale.tex").write_text(table_scale() + "\n")
    (GEN / "tab_scalecost.tex").write_text(table_scale_cost() + "\n")
    (GEN / "tab_scalestatus.tex").write_text(table_scale_status() + "\n")
    (GEN / "macros_seeds.tex").write_text(macros() + property_macros()
                                          + scaling_macros() + scale_macros()
                                          + collab_timing_macros() + scale_headtohead_macros()
                                          + scale_accuracy_macros())
    (REPORTS / "seeds_results.md").write_text(markdown())
    print(f"wrote the LaTeX tables and macros_seeds.tex to {GEN.relative_to(ROOT)}/")
    print(f"wrote {(REPORTS / 'seeds_results.md').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
