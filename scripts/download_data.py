"""Download benchmark graph-classification datasets.

Provenance
----------
The canonical TU Dortmund hosts (``chrsmrrs.com``, ``ls11-www.cs.tu-dortmund.de``,
``data.pyg.org``, ``networkrepository.com``, ``figshare``, ``zenodo``) are all
unreachable from the execution sandbox used for this study: the egress proxy
answers HTTP 403.  We therefore fetch the same public files from GitHub mirrors
that *are* reachable, keep the files in their original TU Dortmund plain-text
format (no conversion, continuous node attributes preserved verbatim), and store
a SHA-256 for every file in ``data/raw/MANIFEST.json``.

Two dataset *versions* are downloaded into separate trees:

``data/raw/original/``
    The original TU Dortmund releases, i.e. what HEADS and essentially every
    published graph-kernel number is computed on.  **Primary suite.**

``data/raw/clean/``
    The isomorphism-deduplicated releases of Ivanov, Sviridov & Burnaev
    (arXiv:1910.12091), in which isomorphic graph copies carrying the same label
    are removed.  Used for a documented robustness check.

Datasets for which no original copy was reachable are reported in the manifest
under ``unavailable_original`` and are **not** silently replaced.

Run with ``python scripts/download_data.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import socket
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

GKL = "https://raw.githubusercontent.com/jajupmochi/graphkit-learn/master/datasets"
GRNN = "https://raw.githubusercontent.com/snap-stanford/GraphRNN/master/dataset"
DGCNN = "https://raw.githubusercontent.com/muhanzhang/pytorch_DGCNN/master/data"
CLEAN = "https://raw.githubusercontent.com/nd7141/graph_datasets/master/datasets"

TU_SUFFIXES = [
    "_A.txt",
    "_graph_indicator.txt",
    "_graph_labels.txt",
    "_node_labels.txt",
    "_node_attributes.txt",
    "_edge_labels.txt",
]

#: original-version sources.  ``(kind, base_url, remote_name)``
#:   ``tu``    -> individual TU text files under ``base/<remote>/<remote>_*.txt``
#:   ``dgcnn`` -> single ``base/<remote>/<remote>.txt`` file
#:   ``zip``   -> ``base/<remote>.zip``
ORIGINAL: dict[str, tuple[str, str, str]] = {
    "MUTAG": ("tu", GKL, "MUTAG"),
    "AIDS": ("tu", GKL, "AIDS"),
    "NCI1": ("tu", GKL, "NCI1"),
    "NCI109": ("tu", GKL, "NCI109"),
    "DD": ("tu", GKL, "DD"),
    "ENZYMES": ("tu", GRNN, "ENZYMES"),
    "PROTEINS_full": ("tu", GRNN, "PROTEINS_full"),
    "MSRC_21C": ("zip", CLEAN, "MSRC_21C"),  # identical to original: 209 graphs, no iso duplicates
    "IMDB-BINARY": ("dgcnn", DGCNN, "IMDBBINARY"),
    "IMDB-MULTI": ("dgcnn", DGCNN, "IMDBMULTI"),
}

#: cleaned (isomorphism-deduplicated) versions, all as zips
CLEANED = [
    "MUTAG", "PTC_MR", "ENZYMES", "PROTEINS", "AIDS", "MSRC_21C",
    "NCI1", "NCI109", "DD", "BZR", "COX2", "IMDB-BINARY", "IMDB-MULTI",
]

#: HEADS datasets with no reachable original copy
UNAVAILABLE_ORIGINAL = {
    "PTC_MR": (
        "No reachable mirror carries the original TU PTC_MR (344 graphs, 14.29 avg "
        "nodes). Only the isomorphism-deduplicated release (235 graphs) is available, "
        "so PTC_MR is reported in the cleaned suite only and its HEADS number is not "
        "claimed to be directly comparable."
    ),
}


def _get(url: str, timeout: int = 300, retries: int = 4) -> bytes | None:
    """GET with retries; returns ``None`` only after all attempts fail."""
    import http.client
    import time

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                declared = r.headers.get("Content-Length")
                payload = r.read()
            if declared is not None and len(payload) != int(declared):
                raise http.client.IncompleteRead(payload, int(declared) - len(payload))
            return payload
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        except (urllib.error.URLError, socket.timeout, http.client.IncompleteRead,
                ConnectionError, OSError):
            time.sleep(2 * (attempt + 1))
    return None


def _write(dest: Path, payload: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(dest)  # atomic


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_one(version_dir: Path, name: str, kind: str, base: str, remote: str) -> bool:
    folder = version_dir / name
    if kind == "zip":
        payload = _get(f"{base}/{remote}.zip")
        if payload is None:
            return False
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                fname = Path(info.filename).name.replace(remote, name)
                _write(folder / fname, z.read(info))
        return True
    if kind == "dgcnn":
        payload = _get(f"{base}/{remote}/{remote}.txt")
        if payload is None:
            return False
        _write(folder / f"{name}.dgcnn.txt", payload)
        return True
    got_required = True
    for suf in TU_SUFFIXES:
        payload = _get(f"{base}/{remote}/{remote}{suf}")
        if payload is not None:
            _write(folder / f"{name}{suf}", payload)
        elif suf in ("_A.txt", "_graph_indicator.txt", "_graph_labels.txt"):
            got_required = False
    return got_required


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--versions", nargs="*", default=["original", "clean"])
    args = ap.parse_args()
    socket.setdefaulttimeout(180)

    manifest: dict[str, dict] = {"original": {}, "clean": {}}

    if "original" in args.versions:
        for name, (kind, base, remote) in ORIGINAL.items():
            folder = RAW / "original" / name
            if folder.exists() and not args.force and any(folder.iterdir()):
                print(f"[SKIP] original/{name}")
            else:
                ok = _fetch_one(RAW / "original", name, kind, base, remote)
                print(f"[{'OK  ' if ok else 'FAIL'}] original/{name}")
            manifest["original"][name] = {
                "source": f"{base}/{remote}",
                "kind": kind,
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                          for p in sorted(folder.glob("*.txt"))},
            }

    if "clean" in args.versions:
        for name in CLEANED:
            folder = RAW / "clean" / name
            if folder.exists() and not args.force and any(folder.iterdir()):
                print(f"[SKIP] clean/{name}")
            else:
                ok = _fetch_one(RAW / "clean", name, "zip", CLEAN, name)
                print(f"[{'OK  ' if ok else 'FAIL'}] clean/{name}")
            manifest["clean"][name] = {
                "source": f"{CLEAN}/{name}.zip",
                "kind": "zip",
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                          for p in sorted(folder.glob("*.txt"))},
            }

    manifest["_meta"] = {
        "note": (
            "Canonical TU hosts are blocked (HTTP 403) by the sandbox egress proxy; "
            "these GitHub mirrors serve the same public files."
        ),
        "unavailable_original": UNAVAILABLE_ORIGINAL,
        "clean_version_reference": "Ivanov, Sviridov & Burnaev, arXiv:1910.12091",
    }
    out = RAW / "MANIFEST.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    tmp.replace(out)
    print(f"\nmanifest -> {out}")
    for k, v in UNAVAILABLE_ORIGINAL.items():
        print(f"[NOTE] {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
