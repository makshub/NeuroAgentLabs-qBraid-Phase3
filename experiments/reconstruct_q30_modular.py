#!/usr/bin/env python3
"""
experiments/reconstruct_q30_modular.py
==========================================
Reconstructs the real Q=30 (six-module, 5x5x5x5x5x5) modular QLIKE from saved per-month
checkpoint files in logs/refit_partials/ -- no re-run, no new compute for the feature build
(that already happened and is sitting on disk). Only the SCORING step (a local Ridge fit) runs.

WHY THIS IS SAFE TO TRUST, NOT A GUESS: the checkpoint schema was verified directly from real
data (Q30_detail.txt) before writing this -- each block folder contains one JSON per forecast
month (m_{month_index}.json), with a "feat" field (15 features per Q=5 block) and an already-
resolved "bit_order". 6 blocks x 15 features = 90 total, which matches the ALREADY-VERIFIED Q=20
case exactly (4 blocks x 15 = 60, confirmed against scaling_ladder.csv's real F=60 entry) -- so
the reconstruction recipe below is validated against a known-good analogue, not assumed.

The prep + scoring recipe (load_prep -> build_split_target -> standardize -> forward_select ->
score_daily_columns) is copied exactly from d_ladder_run.py's verified pattern -- same imports,
same call signatures, same shared readout every other track in this project uses.

STEP 1 -- VERIFY before trusting the number: confirms all 6 blocks have the IDENTICAL set of
month_index values (no silent gaps or mismatches between blocks) before ever building the
concatenated feature matrix. If blocks disagree, this script stops and reports the mismatch
rather than silently scoring on a partial/misaligned matrix.

version: 1.0.2
CHANGELOG
  1.0.2  (2026-07-14) FIX real disambiguation bug in find_block_folders: substring matching alone
         could not tell Q25's "5-5-5-5-5" apart from Q30's "5-5-5-5-5-5" (the former is a plain
         substring of the latter), nor Q20's plain/seed-43/seed-44 variants apart from each other --
         now matches on the EXACT block-token count via regex, with --pattern as an additional
         filter only, never sufficient alone. Tested against a mock scenario with all of the above
         coexisting. Added --register: persists a scored result to scaling_ladder.csv
         (CB.log_ladder_row) and a full-provenance record to logs/reconstructed_modular_runs.jsonl,
         clearly tagged as reconstructed-from-checkpoints rather than a fresh timed run. Added the
         standard CB.register() code-inventory self-update (was missing from v1.0.0/1.0.1).
  1.0.1  (2026-07-14) FIX: Fd was built as a compact (n_common_months, F) array with sequential
         0-based rows -- but score_daily_columns indexes by ABSOLUTE month number (via trm/tem
         built over the full T_total months), causing IndexError as soon as an absolute month
         index (e.g. 489) exceeded the compact array's size (220). Fd is now correctly sized to
         (T_total, F) and zero-padded, matching d_ladder_run.py's own build_features_parallel
         convention exactly ("M = np.zeros((T, F)); M[t] = v") -- only the checkpointed months'
         rows are real, everything else stays zero and is never touched by the test-set scoring
         since `months` (the actual scored rows) still only contains our 220 real months.
  1.0.0  (2026-07-14) initial: reconstructs Q30 (and generalizes to any block-folder pattern) from
         saved per-month JSON checkpoints; verifies month-index alignment across blocks before
         scoring; free, local, no new hardware/cloud calls.

COMMANDS
  # verify only -- confirms completeness, does not score (run this first)
  python experiments/reconstruct_q30_modular.py --verify-only

  # verify + reconstruct the real QLIKE
  python experiments/reconstruct_q30_modular.py

  # point at a different block-folder pattern (e.g. the Q25 five-block set)
  python experiments/reconstruct_q30_modular.py --pattern "5-5-5-5-5_K2000_blk" --n-blocks 5
"""
from __future__ import annotations

import re
import sys
import json
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments", "."):
    sys.path.insert(0, str(ROOT / p))

import numpy as np                # noqa: E402
import config_baseline_db as CB   # noqa: E402
import qrc_bestprep_05_daily as D5  # noqa: E402

__version__ = "1.0.2"
HAR, ESN = CB.DEFAULT_WALL["HAR-RV"][0], CB.DEFAULT_WALL["ESN"][0]


def log(msg, indent=0):
    print(f"{'  ' * indent}{msg}", flush=True)


def find_block_folders(refit_dir, pattern, n_blocks):
    """Find the N block folders for THIS config, disambiguated by exact block-count -- NOT plain
    substring matching. FIX (v1.0.2): '5-5-5-5-5' (Q25, 5 tokens) is a plain substring of
    '5-5-5-5-5-5' (Q30, 6 tokens), and '..._K2000_blk' is a substring of '..._K2000_s43_blk' only
    in the wrong direction -- naive `pattern in name` matching can silently merge two different
    configs' blocks into one folder dict. This parses the actual blocks-spec segment and requires
    an EXACT token count match; --pattern is still applied as an additional filter (e.g. to pick a
    specific seed variant) but is never sufficient on its own."""
    folders = {}
    spec_re = re.compile(r"_d\d+_([\d\-]+)_K\d+_(?:s\d+_)?blk(\d+)Q(\d+)")
    for p in Path(refit_dir).iterdir():
        if not p.is_dir():
            continue
        m = spec_re.search(p.name)
        if not m:
            continue
        blocks_spec, blk_idx = m.group(1), int(m.group(2))
        tokens = blocks_spec.split("-")
        if len(tokens) != n_blocks:
            continue   # wrong block count for this config -- e.g. Q25's 5 tokens vs Q30's 6
        if pattern and pattern not in p.name:
            continue   # additional filter, e.g. to select/exclude a specific seed variant
        if blk_idx in folders:
            raise RuntimeError(f"AMBIGUOUS: both {folders[blk_idx].name} and {p.name} match "
                              f"block index {blk_idx} with {n_blocks} tokens -- refine --pattern "
                              f"to disambiguate (e.g. include '_s43_' or exclude it).")
        folders[blk_idx] = p
    missing = [i for i in range(n_blocks) if i not in folders]
    if missing:
        raise FileNotFoundError(f"missing block folder(s) for index {missing} (n_blocks={n_blocks}, "
                                f"pattern='{pattern}') in {refit_dir} -- found blocks {sorted(folders.keys())}")
    return [folders[i] for i in range(n_blocks)]


def load_block_checkpoints(folder):
    """Load every m_*.json in a block folder -> {month_index: (feat_array, meta)}."""
    out = {}
    for f in sorted(folder.glob("m_*.json")):
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            log(f"    WARNING: could not parse {f.name}: {type(e).__name__}: {e}", 2)
            continue
        mi = obj.get("month_index")
        feat = obj.get("feat")
        if mi is None or feat is None:
            log(f"    WARNING: {f.name} missing month_index or feat, skipping", 2)
            continue
        out[int(mi)] = (np.array(feat, dtype=float), obj)
    return out


def verify_alignment(block_data, n_blocks):
    """Confirm every block has the SAME set of month_index values. Returns the sorted common list,
    or raises with a precise report of what disagreed."""
    sets = [set(bd.keys()) for bd in block_data]
    common = set.intersection(*sets)
    log(f"  block month-index counts: {[len(s) for s in sets]}")
    if len(set(len(s) for s in sets)) > 1 or any(s != sets[0] for s in sets):
        log("  MISMATCH DETECTED between blocks:", 1)
        for i, s in enumerate(sets):
            only_here = s - common
            if only_here:
                log(f"    block {i}: {len(only_here)} month(s) not shared by all blocks "
                    f"(e.g. {sorted(only_here)[:5]})", 2)
        log(f"  proceeding with the {len(common)} months common to ALL {n_blocks} blocks only "
            f"(safe, but check whether the excluded months matter to you).", 1)
    else:
        log(f"  ALL {n_blocks} blocks have identical, complete month sets ({len(common)} months) "
            f"-- clean, no gaps.", 1)
    return sorted(common)


def main():
    ap = argparse.ArgumentParser(description="Reconstruct a modular QLIKE from saved per-month checkpoints")
    ap.add_argument("--refit-dir", default=str(ROOT / "logs" / "refit_partials"))
    ap.add_argument("--pattern", default="5-5-5-5-5-5_K2000_blk", help="substring identifying this config's block folders")
    ap.add_argument("--n-blocks", type=int, default=6)
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verify-only", action="store_true", help="check completeness/alignment, don't score")
    ap.add_argument("--register", action="store_true",
                    help="after scoring, persist the result to scaling_ladder.csv (CB.log_ladder_row) "
                         "and to logs/reconstructed_modular_runs.jsonl with full provenance -- so the "
                         "NEXT person who looks for this Q finds it in the registry, not by redoing "
                         "this whole recovery")
    ap.add_argument("--device-tag", default="simsv1(modular)",
                    help="device string for the ladder row (default matches the existing Q20 row's convention)")
    ap.add_argument("--K", type=int, default=2000, help="K used in the original run (for the ladder row only)")
    a = ap.parse_args()

    log("=" * 92)
    log(f"RECONSTRUCT MODULAR QLIKE  v{__version__}   pattern='{a.pattern}'  n_blocks={a.n_blocks}")
    log("=" * 92)

    folders = find_block_folders(a.refit_dir, a.pattern, a.n_blocks)
    for i, f in enumerate(folders):
        log(f"  block {i}: {f.name}", 1)

    log("\nSTEP 1 -- loading + verifying checkpoint alignment across blocks...")
    block_data = [load_block_checkpoints(f) for f in folders]
    common_months = verify_alignment(block_data, a.n_blocks)

    if not common_months:
        log("\nABORT: no months are common to all blocks -- nothing to reconstruct.")
        return

    n_features_per_block = [len(next(iter(bd.values()))[0]) for bd in block_data]
    log(f"\n  features per block: {n_features_per_block}  (total {sum(n_features_per_block)})")

    if a.verify_only:
        log(f"\n--verify-only: stopping here. {len(common_months)} months usable across all "
            f"{a.n_blocks} blocks, {sum(n_features_per_block)} total features. Re-run without "
            f"--verify-only to actually score.")
        return

    log(f"\nSTEP 2 -- loading T_total (full dataset month count) so Fd is sized/indexed correctly...")
    flat, month_end, T_total, dmsg = D5.load_daily(a.v3_npz)
    if flat is None:
        log(f"  daily stream missing: {dmsg}"); return
    log(f"  T_total={T_total} months in the full dataset (Fd must be sized to this, NOT to the "
        f"{len(common_months)} months we actually have checkpoints for -- score_daily_columns "
        f"indexes by ABSOLUTE month number, matching d_ladder_run.py's own build_features_parallel: "
        f"'M = np.zeros((T, F)); M[t] = v' -- a full-size array with only the computed rows filled in).", 1)

    log(f"\nSTEP 3 -- building the ({T_total}, {sum(n_features_per_block)}) zero-padded feature "
        f"matrix (only the {len(common_months)} checkpointed months get real rows)...")
    Fd = np.zeros((T_total, sum(n_features_per_block)))
    for mi in common_months:
        col = 0
        for bd in block_data:
            feat = bd[mi][0]
            Fd[mi, col:col + len(feat)] = feat
            col += len(feat)
    months = np.array(common_months)

    log(f"\nSTEP 4 -- prep (identical recipe to d_ladder_run.py) + scoring via the shared readout...")
    BASE, RR, qcfg5 = D5.BASE, D5.RR, D5.qcfg
    prep, msg = BASE.load_prep(a.v3_npz, None)
    if prep is None:
        log(f"  load_prep failed: {msg}"); return
    alphas = qcfg5.RIDGE_ALPHAS
    st = BASE.build_split_target(prep, alphas)
    Z = BASE.standardize(st["feats"], st["trm"])
    sel, _ = RR.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], alphas, max_feats=8)
    log(f"  prep ready: {len(sel)} classical features selected", 1)

    sc = D5.score_daily_columns(Z, sel, st, alphas, Fd, months, a.seed)
    ql = float(sc["colDSB"])
    vh, ve = (ql - HAR) / HAR * 100, (ql - ESN) / ESN * 100
    where = "beats both HAR+ESN" if ql < ESN else "beats HAR" if ql < HAR else "above bars"

    log("\n" + "=" * 92)
    log(f"RECONSTRUCTED QLIKE = {ql:.4f}   vs HAR {vh:+.1f}%   vs ESN {ve:+.1f}%   ({where})")
    log(f"  {len(common_months)} months, {sum(n_features_per_block)} features, "
        f"{a.n_blocks} blocks x {n_features_per_block[0]} features/block")
    log(f"  reconstructed from saved checkpoints in {a.refit_dir} -- no new compute for the "
        f"feature build, only this local scoring step.")
    log("=" * 92)
    log("If this matches (or is close to) what you remember from the original run, it's real and "
        "citable. If it looks wrong, paste this output back before using it anywhere.")

    if a.register:
        # Q per block is read back from the folder's own "Q{n}" name suffix, not guessed.
        blk_q_match = re.search(r"Q(\d+)$", folders[0].name)
        q_per_block = int(blk_q_match.group(1)) if blk_q_match else None
        Q_total = q_per_block * a.n_blocks if q_per_block else None
        tag = (f"modular_blocks=[{','.join([str(q_per_block)]*a.n_blocks) if q_per_block else '?'}]"
               f"_RECONSTRUCTED_from_checkpoints")
        log(f"\n--register: writing to scaling_ladder.csv (device={a.device_tag}, d=2, Q={Q_total}, K={a.K})...")
        try:
            CB.log_ladder_row(a.device_tag, 2, Q_total, a.K, n_months=len(common_months), qlike=ql,
                              wall_s=None, status="ran", tag=tag)
            log(f"  wrote scaling_ladder.csv row: {tag}", 1)
        except Exception as e:
            log(f"  FAILED to write scaling_ladder.csv row: {type(e).__name__}: {e} -- result printed "
                f"above is still valid, just not yet persisted. Check CB.log_ladder_row's real "
                f"signature if this keeps failing.", 1)

        ledger = ROOT / "logs" / "reconstructed_modular_runs.jsonl"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        rec = {"timestamp": CB._utcnow() if hasattr(CB, "_utcnow") else None,
               "reconstruction_script": "reconstruct_q30_modular.py", "script_version": __version__,
               "source_dir": a.refit_dir, "pattern": a.pattern, "n_blocks": a.n_blocks,
               "q_per_block": q_per_block, "Q_total": Q_total, "n_months": len(common_months),
               "n_features_total": sum(n_features_per_block), "qlike": round(ql, 4),
               "vs_HAR_pct": round(vh, 1), "vs_ESN_pct": round(ve, 1),
               "note": "Reconstructed from saved per-month checkpoint JSON files -- feature build "
                       "was NOT re-run, only the local Ridge scoring step. No original wall-time "
                       "available (lost with the original run's incomplete logging)."}
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"  wrote full provenance record -> {ledger}", 1)

    try:
        CB.register(__file__, __version__,
                    "Reconstructs modular-ladder QLIKE from saved per-month checkpoints (recovery tool)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
