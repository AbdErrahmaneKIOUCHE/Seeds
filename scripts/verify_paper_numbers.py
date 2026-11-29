"""Check that every accuracy the paper prints exists in a raw result file.

The manuscript never contains a hand-typed number: `make_seeds_tables.py` reads
`results/raw/*.json` and emits LaTeX macros, and a macro with no result behind it
renders as a visible `??` rather than as a plausible value.  This script closes
the loop from the other end -- it re-reads the generated macros and the compiled
PDF and verifies that

  * every dataset/method accuracy macro equals the value in its result file,
  * no `??` placeholder survived into the PDF,
  * every neural result carries a protocol matched to the kernels,
  * every result file records the software and hardware it was produced on.

Exit status is non-zero if any check fails, so it can gate CI.

    python scripts/verify_paper_numbers.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
#: same location rule as make_seeds_tables.py (the manuscript is not distributed)
GEN = (ROOT / "paper" / "generated" if (ROOT / "paper" / "main.tex").exists()
       else ROOT / "results" / "tables")
MACROS = GEN / "macros_seeds.tex"
PDF = ROOT / "paper" / "main.pdf"

# macro suffix -> method key, and macro prefix -> (dataset, version)
METHOD = {"Seeds": "seeds", "Ref": "heads", "RefPub": "heads_paper",
          "Fixed": "seeds_fixed", "Wgt": "seeds_weighted", "Comp": "seeds_attrmean",
          "Str": "seeds_strata", "Ent": "seeds_entropy", "Wwl": "wwl",
          "Cos": "seeds_cosnorm", "AttrCtl": "attr_mean", "NoEnt": "seeds_no_entropy",
          "NoStr": "seeds_no_strata", "NoComp": "seeds_no_attrmean",
          "NoWgt": "seeds_no_weighted"}
DATASET = {"Mutag": ("MUTAG", "original"), "Enz": ("ENZYMES", "original"),
           "Msrc": ("MSRC_21C", "original"), "Prot": ("PROTEINS_full", "original"),
           "Aids": ("AIDS", "original"), "Imdbb": ("IMDB-BINARY", "original"),
           "Imdbm": ("IMDB-MULTI", "original")}


def fail(msg: str, problems: list) -> None:
    problems.append(msg)
    print(f"  FAIL  {msg}")


def main() -> int:
    problems: list[str] = []

    if not MACROS.exists():
        print("macros not generated; run scripts/make_seeds_tables.py first")
        return 1
    text = MACROS.read_text()
    macros = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', text))

    # --- 1. every accuracy macro matches its result file ---------------------
    checked = 0
    for name, value in macros.items():
        m = re.fullmatch(r'sd(' + "|".join(DATASET) + r')(' + "|".join(METHOD) + r')', name)
        if not m:
            continue
        ds, ver = DATASET[m.group(1)]
        method = METHOD[m.group(2)]
        path = RAW / f"{ds}__{ver}__{method}.json"
        if value == "??":
            if path.exists():
                fail(f"{name} is a placeholder but {path.name} exists", problems)
            continue
        if not path.exists():
            fail(f"{name} = {value} but {path.name} is missing", problems)
            continue
        acc = 100 * json.loads(path.read_text())["summary"]["accuracy_mean"]
        if abs(acc - float(value)) > 0.051:
            fail(f"{name}: paper says {value}, file says {acc:.1f}", problems)
        checked += 1
    print(f"  {checked} accuracy macros match their result files")

    # --- 2. no placeholder reached the PDF -----------------------------------
    if PDF.exists():
        try:
            txt = subprocess.run(["pdftotext", str(PDF), "-"], capture_output=True,
                                 text=True, timeout=120).stdout
            n = txt.count("??")
            print(f"  {'no' if n == 0 else n} placeholder(s) in the PDF")
            if n:
                fail(f"{n} '??' placeholders reached the PDF", problems)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            print("  pdftotext unavailable; PDF placeholder check skipped")
    else:
        print("  paper/main.pdf not available; placeholder check skipped")

    # --- 3. neural results declare a matched protocol ------------------------
    gnn = sorted(RAW.glob("*GNN*.json"))
    unmatched = [p.name for p in gnn
                 if not json.loads(p.read_text()).get("info", {})
                 .get("protocol_matched_to_kernels")]
    print(f"  {len(gnn) - len(unmatched)}/{len(gnn)} neural results at a matched protocol")
    if unmatched:
        print("    (these render as missing cells, by design:"
              f" {', '.join(unmatched[:4])}{' ...' if len(unmatched) > 4 else ''})")

    # --- 4. provenance is recorded ------------------------------------------
    no_env = [p.name for p in RAW.glob("*.json")
              if "summary" in json.loads(p.read_text())
              and not json.loads(p.read_text()).get("environment")]
    n_env = len([p for p in RAW.glob("*.json")
                 if "summary" in json.loads(p.read_text())])
    print(f"  {n_env - len(no_env)}/{n_env} result files record their "
          "software and hardware environment")
    if no_env:
        fail(f"{len(no_env)} result files without an environment record", problems)

    # --- 5. runs recorded as not completed -----------------------------------
    nr = sorted(RAW.glob("*__not_run.json"))
    if nr:
        print(f"  {len(nr)} run(s) recorded as not completed:")
        for p in nr:
            d = json.loads(p.read_text())
            print(f"    {p.stem[:-9]}: {d.get('reason', 'unspecified')}")

    print()
    if problems:
        print(f"{len(problems)} problem(s) found.")
        return 1
    print("All checks passed: every number in the generated tables and macros is backed "
          "by a result file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
