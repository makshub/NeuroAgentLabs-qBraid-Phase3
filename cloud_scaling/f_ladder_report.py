"""
f_ladder_report.py -- Track C combiner: assemble the staged qubit-ladder result.

WHAT: read the one authoritative registry (logs/scaling_ladder.csv) and emit the combined QLIKE-vs-Q
table + a figure. Because every stage (--q 5,10 / 15,20 / 25,30) appended to that registry, the stages
are ALREADY merged -- this script just reads, sorts, and presents. The paper cites this output.

  run:
    python cloud_scaling/f_ladder_report.py                       # cloud rows, all d
    python cloud_scaling/f_ladder_report.py --d 2 --no-figure     # text only

  changelog
  1.1.1  (2026-06-29) initial: combined table + matplotlib figure (QLIKE vs Q, HAR/ESN refs); reads the
                      registry only (stages merge there); writes a paper-ready summary.
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parent.parent
for _p in (_ROOT, _ROOT / "config"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config_baseline_db as CB                   # noqa: E402

__version__ = "1.1.1"
HAR = CB.DEFAULT_WALL["HAR-RV"][0]
ESN = CB.DEFAULT_WALL["ESN"][0]


def _is_cloud_rung(r):
    tag = (r.get("tag", "") or "")
    dev = (r.get("device", "") or "").lower()
    return tag.startswith("cloud_") or tag.startswith("full_cloud") or "qir" in dev or "cloud" in dev


def collect(d_filter=None):
    rows = []
    for r in CB.read_ladder():
        if not _is_cloud_rung(r):
            continue
        if d_filter is not None and str(r.get("d")) != str(d_filter):
            continue
        rows.append(r)
    # newest row wins per (d,Q,K); then sort by Q
    seen = {}
    for r in rows:
        seen[(r.get("d"), r.get("Q"), r.get("K"))] = r
    out = sorted(seen.values(), key=lambda r: (int(r.get("d") or 0), int(r.get("Q") or 0)))
    return out


def main():
    ap = argparse.ArgumentParser(description="Track C combiner: combined QLIKE-vs-Q from the registry")
    ap.add_argument("--d", type=int, default=None, help="filter to one qudit dimension")
    ap.add_argument("--no-figure", dest="figure", action="store_false", help="skip the PNG")
    ap.add_argument("--out-dir", dest="out_dir", default=str(_ROOT / "logs"))
    a = ap.parse_args()

    rows = collect(a.d)
    print("=" * 84)
    print(f"TRACK C -- COMBINED QUBIT LADDER (from logs/scaling_ladder.csv)   bars: HAR {HAR:.4f} ESN {ESN:.4f}")
    print("=" * 84)
    if not rows:
        print("  (no cloud rungs in the registry yet -- run f_qir_ladder.py first)")
        return
    print(f"   {'d':>2} {'Q':>3} {'qubits':>6} {'K':>5} {'n_mo':>5} {'QLIKE':>8} {'vsHAR%':>7} "
          f"{'vsESN%':>7} {'status':>14}")
    print("   " + "-" * 76)
    done = []
    for r in rows:
        ql = r.get("qlike", "")
        print(f"   {r.get('d',''):>2} {r.get('Q',''):>3} {r.get('qubits',''):>6} {r.get('K',''):>5} "
              f"{r.get('n_months',''):>5} {(ql or 'pending'):>8} {(r.get('vs_HAR_pct','') or ''):>7} "
              f"{(r.get('vs_ESN_pct','') or ''):>7} {r.get('status',''):>14}")
        if ql not in (None, "", "None"):
            done.append((int(r["Q"]), float(ql)))
    pending = [r for r in rows if (r.get("qlike", "") in (None, "", "None"))]
    if pending:
        print(f"\n   {len(pending)} rung(s) pending full-cloud refit (Q with d^Q above the local wall).")

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    # paper-ready text summary
    summ = out_dir / "track_c_ladder_summary.txt"
    with open(summ, "w", encoding="utf-8") as f:
        f.write("Track C -- combined cloud qubit ladder (QLIKE vs Q)\n")
        f.write(f"bars: HAR-RV {HAR:.4f}, ESN {ESN:.4f}\n")
        for r in rows:
            f.write(f"  d={r.get('d')} Q={r.get('Q')} qubits={r.get('qubits')} K={r.get('K')} "
                    f"QLIKE={r.get('qlike') or 'pending'} vsHAR%={r.get('vs_HAR_pct')} "
                    f"status={r.get('status')}\n")
    print(f"\n   wrote {summ}")

    if a.figure and done:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            done.sort()
            qs = [q for q, _ in done]; qls = [v for _, v in done]
            fig, ax = plt.subplots(figsize=(7.2, 4.2))
            ax.plot(qs, qls, "o-", color="#2e7d32", label="reset-free QRC (cloud qir-sv)")
            ax.axhline(HAR, ls="--", color="#b71c1c", label=f"HAR-RV {HAR:.4f}")
            ax.axhline(ESN, ls="--", color="#1565c0", label=f"ESN {ESN:.4f}")
            ax.set_xlabel("reservoir size Q (qubits)"); ax.set_ylabel("QLIKE (lower is better)")
            ax.set_title("Track C: cloud qubit ladder -- QLIKE vs reservoir size")
            ax.grid(True, ls=":", alpha=0.5); ax.legend(loc="best", fontsize=9)
            fig_path = out_dir / "track_c_ladder.png"
            fig.tight_layout(); fig.savefig(fig_path, dpi=150); plt.close(fig)
            print(f"   wrote {fig_path}")
        except Exception as e:
            print(f"   (figure skipped: {type(e).__name__}: {str(e)[:80]})")
    try:
        CB.register(str(_HERE), __version__, "Track C combiner (combined QLIKE-vs-Q table + figure)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
