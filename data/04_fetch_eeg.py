#!/usr/bin/env python3
"""
data/04_fetch_eeg.py   *** DEFERRED — TRACK B — DO NOT RUN THIS SESSION ***
--------------------------------------------------------------------------
NeuroAgent QRC | OpenNeuro resting/photic EEG (dementia: CN / AD / FTD).

Downloads two paired OpenNeuro datasets via DataLad and builds a subject index
grouped by diagnostic label. Epoch rejection, PLV (5 bands) and MMSE
normalisation are done later in data/06_preprocess_eeg.py.

  ds004504  Miltiadous et al. 2023  resting EEG, eyes closed   (CC0)
  ds006036  Ntetska et al. 2025     photic-stim EEG, eyes open (CC0, same 88 subj)

Prereqs (NOT installed in the data-stage env):
  pip install datalad mne
  git-annex   (apt-get install git-annex  OR  conda install -c conda-forge git-annex)

Heavy: multi-GB download, ~30 min. Run only once Track B is committed.

Outputs:
  ~/neuroagent_qrc/data/eeg_index.npz        (subject_id, group, dataset, path)
  ~/neuroagent_qrc/data/raw/eeg/ds004504/    (BIDS tree via DataLad)
  ~/neuroagent_qrc/data/raw/eeg/ds006036/
  Group arrays (healthy/alzheimers/ftd .npz) are produced by 06_preprocess_eeg.py
  after epoching — kept out of fetch to stay deterministic.
"""

from __future__ import annotations
import subprocess
import sys
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent      # <repo>/data (this script lives here)
EEG_RAW  = DATA_DIR / "raw" / "eeg"
OUT_PATH = DATA_DIR / "eeg_index.npz"

DATASETS = {
    "ds004504": "https://github.com/OpenNeuroDatasets/ds004504",
    "ds006036": "https://github.com/OpenNeuroDatasets/ds006036",
}
# OpenNeuro participants.tsv 'Group' field -> our canonical labels
GROUP_MAP = {"A": "alzheimers", "F": "ftd", "C": "healthy",
             "AD": "alzheimers", "FTD": "ftd", "CN": "healthy"}


def _require(cmd: str) -> None:
    from shutil import which
    if which(cmd) is None:
        sys.exit(f"[ABORT] '{cmd}' not found. Install prereqs first (see header).")


def _datalad_pull(name: str, url: str) -> Path:
    dst = EEG_RAW / name
    if not dst.exists():
        print(f"[datalad] install {name} ...")
        subprocess.run(["datalad", "install", "-s", url, str(dst)], check=True)
    print(f"[datalad] get {name} content (large) ...")
    subprocess.run(["datalad", "get", str(dst)], check=True)
    return dst


def _build_index(root: Path, name: str) -> list[dict]:
    import pandas as pd
    tsv = root / "participants.tsv"
    if not tsv.exists():
        print(f"     [warn] no participants.tsv in {name}")
        return []
    df = pd.read_csv(tsv, sep="\t")
    gcol = next((c for c in df.columns if c.lower() in ("group", "diagnosis")), None)
    rows = []
    for _, r in df.iterrows():
        sid = str(r.get("participant_id", "")).strip()
        grp = GROUP_MAP.get(str(r.get(gcol, "")).strip().upper(), "unknown") if gcol else "unknown"
        rows.append({"subject_id": sid, "group": grp, "dataset": name,
                     "path": str(root / sid)})
    return rows


def main() -> None:
    print("*** DEFERRED Track B script. Ensure prereqs are installed. ***")
    _require("datalad")
    _require("git-annex")
    EEG_RAW.mkdir(parents=True, exist_ok=True)

    index: list[dict] = []
    for name, url in DATASETS.items():
        root = _datalad_pull(name, url)
        index.extend(_build_index(root, name))

    if not index:
        sys.exit("[ABORT] empty subject index — check downloads.")

    np.savez(OUT_PATH,
             subject_id=np.array([r["subject_id"] for r in index]),
             group=np.array([r["group"] for r in index]),
             dataset=np.array([r["dataset"] for r in index]),
             path=np.array([r["path"] for r in index]))

    groups, counts = np.unique([r["group"] for r in index], return_counts=True)
    print(f"[OK] eeg_index -> {OUT_PATH}  ({len(index)} subject-records)")
    print("     by group:", dict(zip(groups.tolist(), counts.tolist())))
    print("     next: data/06_preprocess_eeg.py for epoching + PLV features.")


if __name__ == "__main__":
    main()
