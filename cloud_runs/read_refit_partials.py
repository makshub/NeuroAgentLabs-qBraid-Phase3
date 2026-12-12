#!/usr/bin/env python3
"""
cloud_runs/read_refit_partials.py
==========================================
EXPLORATORY / DIAGNOSTIC ONLY -- does not recompute or claim a QLIKE. Scans
logs/refit_partials/ for anything related to the Q=30 (six-module, 5x5x5x5x5x5) modular run,
lists what's actually there (files, sizes, structure), and attempts to read common formats
(JSON, JSONL, NPZ) to surface any result-like content -- so we know exactly what's recoverable
before deciding between reading it vs. re-running.

WHY EXPLORATORY, NOT ASSUMING A SCHEMA: I have not seen the actual checkpoint format this specific
modular run used (the script that produced it -- likely something like f_modular_ladder.py --
hasn't been read in this session). Guessing at file structure risks either missing real data or
misreporting a partial/corrupt checkpoint as a clean result. This script reports what it finds,
plainly, rather than assuming.

WHAT IT DOES:
  1. Lists every subfolder under logs/refit_partials/ matching a modular/Q30-related name pattern
     (default: anything containing "5-5-5-5-5-5" or "modular", override with --pattern).
  2. For each matching folder: lists all files (name, size, modified time).
  3. For .json / .jsonl files: parses and pretty-prints top-level keys, and specifically searches
     for any key containing "qlike", "colDSB", "feat", or "block" (case-insensitive) since those are
     the most likely result-bearing fields based on every other script's naming convention in this
     project.
  4. For .npz files: lists array names, shapes, and dtypes (does not print full array contents --
     those can be large; use --dump-arrays to also print small arrays in full).
  5. Prints a final per-folder summary table: file count, total size, whether anything that looks
     like a QLIKE/result was found.

Does NOT: recompute a QLIKE from raw features, assume a specific block-count-equals-Q30 pattern
without verifying it against what's actually in the folder names, or guess at a scoring formula.

version: 1.0.0
CHANGELOG
  1.0.0  (2026-07-14) initial: generic checkpoint-folder inventory + safe-format reader, built to
         answer "is the Q=30 modular run recoverable from partials" without guessing at an unseen
         checkpoint schema.

COMMANDS
  python cloud_runs/read_refit_partials.py
  python cloud_runs/read_refit_partials.py --dir "C:/Users/milan/code/neuroagent_qrc/logs/refit_partials"
  python cloud_runs/read_refit_partials.py --pattern "5-5-5-5-5-5"
  python cloud_runs/read_refit_partials.py --dump-arrays     # also print small (<50 element) npz arrays in full
"""
from __future__ import annotations

import sys
import json
import argparse
import datetime
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


def human_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def find_result_like_keys(obj, prefix=""):
    """Recursively search a dict/list for keys that look result-bearing."""
    hits = []
    triggers = ("qlike", "coldsb", "feat", "block", "qubit", "colds", "coln", "col1")
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if any(t in str(k).lower() for t in triggers):
                hits.append((path, v if not isinstance(v, (dict, list)) else f"<{type(v).__name__}, {len(v)} items>"))
            hits.extend(find_result_like_keys(v, path))
    elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
        for i, item in enumerate(obj[:5]):   # only sample the first few list items
            hits.extend(find_result_like_keys(item, f"{prefix}[{i}]"))
    return hits


def inspect_json(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"      [could not parse as JSON: {type(e).__name__}: {str(e)[:100]}]")
        return False
    print(f"      top-level type: {type(obj).__name__}"
          + (f", keys: {list(obj.keys())}" if isinstance(obj, dict) else f", len: {len(obj)}" if isinstance(obj, list) else ""))
    hits = find_result_like_keys(obj)
    if hits:
        print(f"      result-like fields found:")
        for path_str, val in hits[:20]:
            print(f"        {path_str} = {val}")
        if len(hits) > 20:
            print(f"        ... and {len(hits)-20} more")
    return bool(hits)


def inspect_jsonl(path):
    found_any = False
    try:
        lines = path.read_text(encoding="utf-8").strip().split("\n")
    except Exception as e:
        print(f"      [could not read: {type(e).__name__}: {str(e)[:100]}]")
        return False
    print(f"      {len(lines)} line(s)")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            print(f"      line {i}: [not valid JSON, skipping]")
            continue
        hits = find_result_like_keys(obj)
        if hits:
            found_any = True
            print(f"      line {i} result-like fields:")
            for path_str, val in hits[:10]:
                print(f"        {path_str} = {val}")
    return found_any


def inspect_npz(path, dump_arrays=False):
    if np is None:
        print("      [numpy not available, cannot inspect .npz -- pip install numpy]")
        return False
    try:
        d = np.load(path, allow_pickle=True)
    except Exception as e:
        print(f"      [could not load: {type(e).__name__}: {str(e)[:100]}]")
        return False
    print(f"      arrays: {d.files}")
    found_result = False
    for k in d.files:
        arr = d[k]
        flag = ""
        if any(t in k.lower() for t in ("qlike", "coldsb", "result", "score")):
            flag = "  <-- LOOKS LIKE A RESULT"
            found_result = True
        print(f"        {k}: shape={getattr(arr, 'shape', '?')} dtype={getattr(arr, 'dtype', '?')}{flag}")
        if dump_arrays and hasattr(arr, "size") and arr.size <= 50:
            print(f"          values: {arr}")
    return found_result


def main():
    ap = argparse.ArgumentParser(description="Inventory + safe-read logs/refit_partials checkpoint folders")
    ap.add_argument("--dir", default="logs/refit_partials", help="path to the refit_partials directory")
    ap.add_argument("--pattern", default=None,
                    help="only inspect subfolders whose name contains this substring "
                         "(default: '5-5-5-5-5-5' OR 'modular', case-insensitive)")
    ap.add_argument("--dump-arrays", action="store_true", help="also print small (<=50 element) npz arrays in full")
    ap.add_argument("--deep", action="store_true",
                    help="full detail mode: list EVERY filename (not just count) and write complete "
                         "parsed content to --out instead of just a summary -- use this once you know "
                         "which folders matter (e.g. --pattern '5-5-5-5-5-5' for the Q30 six blocks)")
    ap.add_argument("--out", default="refit_partials_detail.txt",
                    help="output text file for --deep mode (default refit_partials_detail.txt, "
                         "written next to this script)")
    a = ap.parse_args()

    root = Path(a.dir)
    if not root.exists():
        print(f"ERROR: {root} does not exist. Pass the real path with --dir \"...\"")
        sys.exit(1)

    subfolders = sorted([p for p in root.iterdir() if p.is_dir()])
    if a.pattern:
        subfolders = [p for p in subfolders if a.pattern.lower() in p.name.lower()]
    else:
        subfolders = [p for p in subfolders
                      if "5-5-5-5-5-5" in p.name or "modular" in p.name.lower()]

    print("=" * 92)
    print(f"REFIT PARTIALS INVENTORY   dir={root}")
    print(f"matching subfolders: {len(subfolders)}" + (f"  (filtered by --pattern '{a.pattern}')" if a.pattern else "  (default filter: '5-5-5-5-5-5' or 'modular')"))
    print("=" * 92)

    if not subfolders:
        print("No matching subfolders found. Listing ALL subfolders under --dir instead, so you can "
              "pick the right --pattern:")
        for p in sorted(root.iterdir()):
            if p.is_dir():
                print(f"  {p.name}")
        return

    summary = []
    out_fh = open(a.out, "w", encoding="utf-8") if a.deep else None

    def out(msg):
        print(msg)
        if out_fh:
            out_fh.write(msg + "\n")

    for folder in subfolders:
        files = sorted(folder.iterdir())
        total_size = sum(f.stat().st_size for f in files if f.is_file())
        out(f"\n--- {folder.name} ---")
        out(f"  {len(files)} file(s), {human_size(total_size)} total")
        if a.deep:
            out(f"  ALL FILENAMES (sorted): {[f.name for f in files]}")
        found_result = False
        for f in files:
            if not f.is_file():
                continue
            out(f"    {f.name}  ({human_size(f.stat().st_size)}, modified "
                f"{datetime.datetime.fromtimestamp(f.stat().st_mtime).strftime('%Y-%m-%d %H:%M')})")
            suffix = f.suffix.lower()
            if suffix == ".json":
                if a.deep:
                    try:
                        obj = json.loads(f.read_text(encoding="utf-8"))
                        out(f"      FULL CONTENT: {json.dumps(obj, indent=2, default=str)}")
                        found_result = True
                    except Exception as e:
                        out(f"      [could not parse: {type(e).__name__}: {str(e)[:100]}]")
                else:
                    found_result |= inspect_json(f)
            elif suffix == ".jsonl":
                if a.deep:
                    try:
                        lines = f.read_text(encoding="utf-8").strip().split("\n")
                        out(f"      {len(lines)} line(s), FULL CONTENT:")
                        for i, line in enumerate(lines):
                            out(f"        [{i}] {line}")
                        found_result = bool(lines and lines[0].strip())
                    except Exception as e:
                        out(f"      [could not read: {type(e).__name__}: {str(e)[:100]}]")
                else:
                    found_result |= inspect_jsonl(f)
            elif suffix == ".npz":
                found_result |= inspect_npz(f, dump_arrays=(a.dump_arrays or a.deep))
            elif suffix in (".txt", ".log"):
                preview = f.read_text(encoding="utf-8", errors="replace")[:(2000 if a.deep else 300)]
                out(f"      {'full text' if a.deep else 'preview'}: {preview!r}")
        summary.append((folder.name, len(files), total_size, found_result))

    if out_fh:
        out_fh.close()
        print(f"\n[--deep mode] full detail written to {a.out} -- share that file back, it'll be "
              f"more complete than console output for a folder this size.")

    print("\n" + "=" * 92)
    print("SUMMARY")
    print("=" * 92)
    for name, nfiles, size, found in summary:
        flag = "RESULT-LIKE DATA FOUND" if found else "no obvious result field"
        print(f"  {name:<55} {nfiles:>3} files  {human_size(size):>8}   {flag}")
    n_with_results = sum(1 for _, _, _, f in summary if f)
    print(f"\n{n_with_results}/{len(summary)} folders contain something that looks like a result.")
    print("Paste this whole output back -- next step depends entirely on what's actually in these "
          "files, not on what we expect to be there.")


if __name__ == "__main__":
    main()
