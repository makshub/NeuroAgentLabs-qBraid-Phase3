#!/usr/bin/env python3
"""
config/results_registry.py
--------------------------
SINGLE SOURCE OF TRUTH for every locked result number and the split it was
measured on. Scripts WRITE their verified numbers here; the audit READS them;
the paper CITES them. No important number is ever hand-typed again.

Why this exists: HAR/persistence reproduced exactly, but the paper's split label
("609/207") and the train-mean value had drifted from the scripts, because the
baseline QLIKE values lived only in prose and memory, with no authority. This
registry is that authority.

CONTRACT
  - The SPLIT is defined once, by date, in config/data_config.py (train_end).
    Every model derives train/test from it; warmup trims the TRAIN side per model,
    but the TEST set must be identical across models (the audit enforces this).
  - Each result records: model, qlike, n_train, n_test, target, qlike_def,
    split_id (the train_end date), source_script, date_verified_utc, notes.
  - record() upserts by model name; the JSON is the durable store.

USAGE (one line in each baseline/QRC script, after it computes its test QLIKE):
    from results_registry import record
    record("HAR-RV", qlike=0.3209, n_train=598, n_test=206,
           target="rv_var", qlike_def="variance", source=__file__,
           notes="Corsi 2009; OLS on log-RV; 12-month lookback")

AUDIT (prints the whole table + guards):
    python config/results_registry.py audit
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_HERE = Path(__file__).resolve().parent
REGISTRY_JSON = _HERE / "results_registry.json"

# canonical split provenance, pulled from the one place it is defined
try:
    import data_config as _dc
    SPLIT_ID = _dc.SP500.get("train_end", "unknown")
except Exception:                                            # noqa: BLE001
    SPLIT_ID = "unknown"

FIELDS = ["model", "qlike", "n_train", "n_test", "target", "qlike_def",
          "split_id", "source_script", "date_verified_utc", "notes"]


def _load() -> dict:
    if REGISTRY_JSON.exists():
        try:
            return json.loads(REGISTRY_JSON.read_text())
        except Exception:                                    # noqa: BLE001
            return {}
    return {}


def record(model: str, qlike: float, n_train: int, n_test: int,
           target: str = "rv_var", qlike_def: str = "variance",
           source: str = "", notes: str = "", split_id: str | None = None) -> dict:
    """Upsert one verified result. Returns the stored row. Writes atomically."""
    db = _load()
    row = {
        "model": model,
        "qlike": round(float(qlike), 6),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "target": target,
        "qlike_def": qlike_def,
        "split_id": split_id or SPLIT_ID,
        "source_script": Path(source).name if source else "",
        "date_verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "notes": notes,
    }
    db[model] = row
    tmp = REGISTRY_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(db, indent=2, sort_keys=True))
    tmp.replace(REGISTRY_JSON)
    return row


def audit() -> int:
    """Print the full registry, sorted by QLIKE, with provenance + comparability guards."""
    db = _load()
    if not db:
        print("[registry] empty -- no results recorded yet. Add record(...) calls to the "
              "baseline/QRC scripts and re-run them.")
        return 0
    rows = sorted(db.values(), key=lambda r: r["qlike"])
    print("=" * 100)
    print(f"RESULTS REGISTRY  (split_id / train_end = {SPLIT_ID})   {REGISTRY_JSON}")
    print("=" * 100)
    print(f"  {'model':<16}{'QLIKE':>9}  {'n_train':>7} {'n_test':>6}  {'target':<8}"
          f"{'qlike_def':<10}{'source':<26}{'verified':<12}")
    print("  " + "-" * 96)
    for r in rows:
        print(f"  {r['model']:<16}{r['qlike']:>9.4f}  {r['n_train']:>7} {r['n_test']:>6}  "
              f"{r['target']:<8}{r['qlike_def']:<10}{r['source_script']:<26}{r['date_verified_utc']:<12}")
    print("  " + "-" * 96)

    # GUARD 1: every model must share the same TEST set size (apples-to-apples).
    test_sizes = {r["n_test"] for r in rows}
    if len(test_sizes) == 1:
        print(f"  GUARD test-set: OK -- all {len(rows)} models on n_test={test_sizes.pop()} (comparable).")
    else:
        print(f"  GUARD test-set: *** FAIL *** models use DIFFERENT n_test {sorted(test_sizes)} -- "
              "QLIKE is NOT comparable across them. Reconcile before citing.")

    # GUARD 2: every model must share the same qlike_def and target.
    defs = {(r["qlike_def"], r["target"]) for r in rows}
    if len(defs) == 1:
        d, t = defs.pop()
        print(f"  GUARD loss/target: OK -- all on qlike_def='{d}', target='{t}'.")
    else:
        print(f"  GUARD loss/target: *** FAIL *** mixed {sorted(defs)} -- numbers not on one definition.")

    # GUARD 3: split provenance consistent.
    splits = {r["split_id"] for r in rows}
    print(f"  GUARD split: {'OK -- all from ' + splits.pop() if len(splits)==1 else '*** FAIL *** ' + str(sorted(splits))}")
    print("=" * 100)
    return 0


def check_paper(claims: dict) -> int:
    """Compare registry values to the numbers a paper draft claims. claims maps
    model -> (qlike, n_test). Flags any drift so the paper can never silently disagree."""
    db = _load()
    print("PAPER vs REGISTRY drift check:")
    ok = True
    for model, (pq, pt) in claims.items():
        r = db.get(model)
        if r is None:
            print(f"  {model:<16} paper {pq:.4f}/n_test={pt}  -- NOT in registry (unverified)"); ok = False
            continue
        dq = abs(r["qlike"] - pq); dt = r["n_test"] != pt
        flag = "OK" if (dq < 5e-4 and not dt) else "*** DRIFT ***"
        if flag != "OK":
            ok = False
        print(f"  {model:<16} paper {pq:.4f}/n_test={pt}   registry {r['qlike']:.4f}/n_test={r['n_test']}   {flag}")
    print("  => " + ("all paper numbers match the registry." if ok else "fix the flagged numbers before shipping."))
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "audit"
    if cmd == "audit":
        sys.exit(audit())
    else:
        print(f"usage: python {Path(__file__).name} audit"); sys.exit(2)
