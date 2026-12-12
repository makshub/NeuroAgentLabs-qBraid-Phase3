#!/usr/bin/env python3
"""
tools/results_db.py
===================
A small, queryable SQLite VIEW over the multi-seed campaign results. The per-seed npz
files and the jsonl ledgers under runs/ remain the SOURCE OF TRUTH; this DB is a derived,
rebuildable index you can query with SQL (or canned summaries) to compare runs across
seeds, K, g, tau, d -- one query instead of a hand-rolled script.

WHY: once you have several campaigns (different K, g, tau, d, seed sets), "which cell has
the best mean QLIKE?", "every seed below 0.31?", "how does QLIKE move with K?" are SQL
questions. `ingest` walks runs/, parses each cell folder + ledger into rows; `query` runs
SQL; `summary` aggregates per cell to mean +/- 95% CI vs the HAR/ESN/Li wall.

SOURCE: experiments/perforecast_calibrate.py writes runs/<cell>/ledger.jsonl, where the
folder name encodes the cell, e.g.  qudit_d4_Q6_g1.5_tau0.3_K600_qr1 . We parse that tag
for (engine,d,Q,g,tau,K,scheme) and each ledger line for (seed,qlike,corr,k,...).

RUN
  ingest / refresh the DB from the run ledgers (idempotent, re-run anytime):
    python tools/results_db.py ingest
  per-cell leaderboard (mean +/- 95% CI vs HAR/ESN/Li):
    python tools/results_db.py summary
  arbitrary SQL (read-only):
    python tools/results_db.py query "SELECT K, COUNT(*) n, AVG(qlike) m FROM seed_results GROUP BY K"
    python tools/results_db.py query "SELECT cell_tag, seed, qlike FROM seed_results WHERE qlike < 0.31 ORDER BY qlike"

CHANGELOG
  1.1.2  (2026-06-25) WALL now LOADED from config/config_baseline_db.py (single source of
         truth) instead of hardcoded; campaign summaries compare vs the verified wall.
  1.1.1  initial: ingest runs/<cell>/ledger.jsonl into SQLite (upsert on cell_tag+seed);
         summary leaderboard with Student-t 95% CI + HAR/ESN/Li standing; read-only SQL;
         [HH:MM:SS] echo; _xai companion; selftest.
"""
from __future__ import annotations

__version__ = "1.1.2"

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_THIS = Path(__file__).resolve()
REPO_ROOT = _THIS.parents[1]
DB_DIR = _THIS.parent / "results_db"
DB_PATH = DB_DIR / "results.sqlite"

# classical wall -- now LOADED from the single source of truth (config/config_baseline_db.py),
# no longer hardcoded here. results_db keys (train_mean/HAR/ESN/Li) map to the registry rows.
sys.path.insert(0, str(REPO_ROOT / "config"))
try:
    from config_baseline_db import wall as _wall
    _w = _wall()
    WALL = {"train_mean": _w.get("train-mean", 0.9034), "persistence": _w.get("persistence", 0.3750),
            "HAR": _w.get("HAR-RV", 0.3209), "ESN": _w.get("ESN", 0.3080), "Li": _w.get("Li-QR2", 0.2198)}
except Exception:                                            # noqa: BLE001
    WALL = {"train_mean": 0.9034, "persistence": 0.3750, "HAR": 0.3209, "ESN": 0.3080, "Li": 0.2198}

# runs/<cell>/ folder tag -> cell params
TAG_RE = re.compile(r"^(?P<engine>[a-z0-9]+)_d(?P<d>\d+)_Q(?P<Q>\d+)_g(?P<g>[\d.]+)"
                    r"_tau(?P<tau>[\d.]+)_K(?P<K>\d+)_(?P<scheme>[a-z0-9]+)$")


def _ts():
    return time.strftime("%H:%M:%S")

def log(msg="", indent=0):
    print(f"[{_ts()}] {'  ' * indent}{msg}", flush=True)

def xai(msg, indent=1):
    log(f"XAI> {msg}", indent)


def _connect():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS seed_results(
        cell_tag TEXT, engine TEXT, d INT, Q INT, g REAL, tau REAL, K INT, scheme TEXT,
        seed INT, qlike REAL, corr REAL, ridge_k INT, code_version TEXT, ts TEXT,
        PRIMARY KEY (cell_tag, seed))""")
    return con


def _student_t_95(vals):
    n = len(vals)
    mean = float(sum(vals) / n)
    if n < 2:
        return mean, float("nan"), 0.0
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(var)
    tt = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,
          10:2.228,11:2.201,12:2.179,13:2.160,14:2.145,15:2.131}.get(n - 1, 1.96)
    return mean, tt * sd / math.sqrt(n), sd


def cmd_ingest(runs_dir: Path):
    log("=" * 78); log(f"RESULTS-DB INGEST  v{__version__}   runs={runs_dir}"); log("=" * 78)
    xai("reads runs/<cell>/ledger.jsonl (the source of truth), parses the cell folder name for "
        "(engine,d,Q,g,tau,K,scheme), and upserts one row per (cell,seed) into SQLite. Re-run "
        "anytime; it refreshes finished seeds and adds new ones. The ledgers stay authoritative.")
    if not runs_dir.exists():
        log(f"no runs/ folder at {runs_dir} yet -> nothing to ingest. Run a campaign first.", 1)
        return 0
    con = _connect()
    n_cells = n_rows = 0
    for ledger in sorted(runs_dir.glob("*/ledger.jsonl")):
        tag = ledger.parent.name
        m = TAG_RE.match(tag)
        if not m:
            log(f"[skip] folder '{tag}' does not match the cell-tag pattern.", 1); continue
        p = m.groupdict()
        n_cells += 1
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            con.execute("""INSERT INTO seed_results
                (cell_tag,engine,d,Q,g,tau,K,scheme,seed,qlike,corr,ridge_k,code_version,ts)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(cell_tag,seed) DO UPDATE SET
                    qlike=excluded.qlike, corr=excluded.corr, ridge_k=excluded.ridge_k,
                    code_version=excluded.code_version, ts=excluded.ts""",
                (tag, p["engine"], int(p["d"]), int(p["Q"]), float(p["g"]), float(p["tau"]),
                 int(p["K"]), p["scheme"], int(r.get("seed", -1)), float(r.get("qlike", float("nan"))),
                 float(r.get("corr", float("nan"))), int(r.get("k", 0)),
                 str(r.get("code_version", "")), str(r.get("ts", ""))))
            n_rows += 1
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM seed_results").fetchone()[0]
    con.close()
    log("-" * 78)
    log(f"ingested {n_cells} cell(s), {n_rows} ledger row(s); DB now holds {total} seed-results.", 0)
    log(f"DB: {DB_PATH}", 1)
    _write_xai(runs_dir, n_cells, total)
    return 0


def cmd_summary():
    if not DB_PATH.exists():
        log("no DB yet -> run `python tools/results_db.py ingest` first."); return 1
    con = _connect()
    cells = con.execute("SELECT DISTINCT cell_tag FROM seed_results").fetchall()
    log("=" * 78); log("CAMPAIGN SUMMARY  (per cell: mean +/- 95% CI vs the locked wall)"); log("=" * 78)
    log(f"wall: HAR={WALL['HAR']:.4f}  ESN={WALL['ESN']:.4f}  Li target={WALL['Li']:.4f}  "
        f"persistence={WALL['persistence']:.4f}", 1)
    rows = []
    for (tag,) in cells:
        qs = [r[0] for r in con.execute(
            "SELECT qlike FROM seed_results WHERE cell_tag=? AND qlike==qlike", (tag,)).fetchall()]
        if not qs:
            continue
        mean, ci, sd = _student_t_95(qs)
        rows.append((mean, ci, sd, len(qs), tag))
    con.close()
    if not rows:
        log("no finished seeds yet.", 1); return 0
    rows.sort()                                   # best (lowest mean QLIKE) first
    log(f"  {'mean QLIKE':>12} {'95% CI':>9} {'n':>3}  {'vs HAR':>8} {'vs ESN':>8}  cell", 1)
    for mean, ci, sd, n, tag in rows:
        vh = 100.0 * (WALL["HAR"] - mean) / WALL["HAR"]
        ve = 100.0 * (WALL["ESN"] - mean) / WALL["ESN"]
        ci_s = f"+/-{ci:.4f}" if ci == ci else "  (n=1)"
        log(f"  {mean:>12.4f} {ci_s:>9} {n:>3}  {vh:>+7.1f}% {ve:>+7.1f}%  {tag}", 1)
    xai("'vs HAR/ESN' positive = better than that baseline (lower QLIKE). The CI is Student-t; "
        "wider CI -> add seeds (e.g. 50-57) to tighten before claiming a win.")
    return 0


def cmd_query(sql: str):
    if not DB_PATH.exists():
        log("no DB yet -> run `python tools/results_db.py ingest` first."); return 1
    if not sql.lstrip().lower().startswith("select"):
        log("only read-only SELECT queries are allowed here."); return 1
    con = _connect()
    try:
        cur = con.execute(sql)
        cols = [c[0] for c in cur.description]
        out = cur.fetchall()
    except Exception as e:
        log(f"SQL error: {e}"); con.close(); return 1
    con.close()
    log("=" * 78); log(f"QUERY: {sql}"); log("=" * 78)
    log("  " + " | ".join(cols), 1)
    for r in out[:200]:
        log("  " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r), 1)
    log(f"({len(out)} row(s){'; showing first 200' if len(out) > 200 else ''})", 1)
    return 0


def _write_xai(runs_dir, n_cells, total):
    p = _THIS.parent / "results_db_xai.txt"
    lines = [
        "=" * 92,
        "EXPLAINABLE-AI REPORT  --  results_db.py (SQLite view over campaign run ledgers)",
        f"run at : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "=" * 92, "",
        "0. WHAT THIS IS",
        "   A queryable SQLite VIEW over the multi-seed campaign results. The per-seed npz +",
        "   runs/<cell>/ledger.jsonl remain the source of truth; this DB is derived and",
        "   rebuildable (re-run `ingest` anytime).", "",
        "1. THIS INGEST",
        f"   runs dir       : {runs_dir}",
        f"   cells ingested : {n_cells}",
        f"   seed-results   : {total}",
        f"   db path        : {DB_PATH}", "",
        "2. SCHEMA  (table seed_results, PK = cell_tag+seed)",
        "   cell_tag, engine, d, Q, g, tau, K, scheme, seed, qlike, corr, k, code_version, ts", "",
        "3. HOW TO USE",
        "   python tools/results_db.py summary",
        '   python tools/results_db.py query "SELECT K, AVG(qlike) FROM seed_results GROUP BY K"',
        "", "4. NOTES",
        "   Ingest is idempotent (upsert on cell_tag+seed). Only SELECT is allowed in `query`.",
        "   The summary CI is Student-t; the wall (HAR/ESN/Li) mirrors config/baselines.py.",
    ]
    p.write_text("\n".join(lines), encoding="utf-8")
    log(f"wrote {p.name}", 0)


def _selftest():
    import tempfile, shutil
    global DB_PATH, DB_DIR
    root = Path(tempfile.mkdtemp())
    DB_DIR = root / "db"; DB_PATH = DB_DIR / "results.sqlite"
    runs = root / "runs" / "qudit_d4_Q6_g1.5_tau0.3_K600_qr1"
    runs.mkdir(parents=True)
    with open(runs / "ledger.jsonl", "w") as fh:
        for s, q in [(42, 0.312), (43, 0.305), (44, 0.299), (45, 0.318)]:
            fh.write(json.dumps({"seed": s, "qlike": q, "corr": 0.7, "k": 24,
                                 "code_version": "1.1.7", "ts": "00:00:00"}) + "\n")
    ok = True
    def ck(c, m):
        nonlocal ok; ok = ok and bool(c); print(f"  [{'PASS' if c else 'FAIL'}] {m}")

    cmd_ingest(root / "runs")
    con = _connect()
    n = con.execute("SELECT COUNT(*) FROM seed_results").fetchone()[0]
    ck(n == 4, "ingest loads 4 seed rows from the ledger")
    g = con.execute("SELECT g,tau,K,d,Q FROM seed_results LIMIT 1").fetchone()
    ck(g == (1.5, 0.3, 600, 4, 6), "cell-tag parsed into (g,tau,K,d,Q) columns")
    con.close()
    cmd_ingest(root / "runs")                      # idempotent
    con = _connect(); n2 = con.execute("SELECT COUNT(*) FROM seed_results").fetchone()[0]; con.close()
    ck(n2 == 4, "re-ingest is idempotent (still 4 rows, not 8)")
    mean, ci, sd = _student_t_95([0.312, 0.305, 0.299, 0.318])
    ck(abs(mean - 0.3085) < 1e-6 and ci > 0, "Student-t CI computed for the cell")
    print("=" * 60); print("  SELFTEST:", "ALL PASS" if ok else "FAILURES")
    shutil.rmtree(root, ignore_errors=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="SQLite view over multi-seed campaign results.")
    sub = ap.add_subparsers(dest="cmd")
    ig = sub.add_parser("ingest", help="ingest/refresh from runs/<cell>/ledger.jsonl")
    ig.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"), help="campaign runs folder")
    sub.add_parser("summary", help="per-cell leaderboard: mean +/- 95% CI vs the wall")
    q = sub.add_parser("query", help="read-only SQL over the results")
    q.add_argument("sql", help="a SELECT statement (in quotes)")
    ap.add_argument("--selftest", action="store_true", help="mechanics self-test (temp DB)")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if args.cmd == "ingest":
        return cmd_ingest(Path(args.runs_dir).resolve())
    if args.cmd == "summary":
        return cmd_summary()
    if args.cmd == "query":
        return cmd_query(args.sql)
    ap.print_help(); return 0


if __name__ == "__main__":
    sys.exit(main())
