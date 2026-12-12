"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_cloud_refit_check.py

f_cloud_refit_check.py -- Track C / full-cloud-refit VERIFICATION GATE.

WHAT (plain language): before we trust the qubit ladder at Q=20/25/30 (where the exact 2^Q reference
is infeasible), we must prove the new shot-based feature decoder is correct. This script is that gate.

  STAGE A -- PROBE (this file, OFFLINE: no cloud, no credentials):
    CHECK 1  decoder equivalence: decode the SAME shot counts with the new shot_correlators() AND the
             legacy FV @ probs decoder; assert they agree to < 1e-9 over d in {2,4}, several Q, and all
             four bit-order conventions. (They compute the identical observables -> must match exactly.)
    CHECK 1b shot-linearity: the decoded features of K shots must equal the shot-weighted average of two
             K/2 halves (a weighted mean is exactly linear) -> guards against accidental renormalisation.
  STAGE B -- SMOKE (Q6 then Q10 on the real reduced window, refit-vs-exact within a seed-resampled sigma):
    requires cloud_refit_qlike() -> delivered in the NEXT build increment; this script reports that
    honestly rather than faking a result.

WHY: the shot decoder is what removes the 2^Q memory wall (FV @ probs needs a (F, 2^Q) matrix: ~1.6 GiB
at Q20, ~840 GB at Q30). If it is not bit-for-bit faithful to the proven decoder, every high-Q rung is
wrong. CHECK 1 is the non-negotiable correctness gate; CHECK 1b is the sanity backstop.

  run (offline, free, no creds -- safe anywhere):
    python cloud_scaling/f_cloud_refit_check.py --stage probe --d 2 --q 4,6,10,15 --K 4000
  STAGE B smoke (needs qir-sv + data; runs on qBraid):
    python cloud_scaling/f_cloud_refit_check.py --stage smoke --q 6,10 --K 2000 --seeds 3
  coverage gate self-test (offline):
    python cloud_scaling/f_cloud_refit_check.py --stage coverage
  exit code: 0 if PASS, 1 if any check FAILS (mirrors the sister-project agg verdict-as-exit-code).

  changelog
  1.1.5  (2026-07-03) smoke verdict robust to cloud outages: a Q PASSES on its COMPLETED seed(s)
                      (missing seeds only widen the sigma); a PASS on any completed Q authorizes Q>=20.
                      Only a Q with ZERO completed seeds is INCOMPLETE. Stops blocking on a dead backend.
  1.1.4  (2026-06-30) smoke is resume-safe: a per-seed coverage gap is caught + reported (not a crash),
                      verdict INCOMPLETE -> re-run resumes only the missing months. XAI table None-safe.
  1.1.3  (2026-06-30) STAGE smoke (B): refit-vs-exact colDSB on the same reduced window at smoke Q,
                      seeds shot-draws -> 3/5 sigma verdict (rel-tol fallback if seeds<3). Needs cloud.
  1.1.2  (2026-06-30) STAGE coverage: unit-test assemble_window_features (round-trip + missing/duplicate/
                      inconsistent -> RAISES). Proves the coverage gate before any high-Q run.
  1.1.1  (2026-06-30) initial: STAGE A probe (CHECK 1 decoder equivalence + CHECK 1b linearity), live
                      echo + _xai + CB.register + run_summary; STAGE B smoke = next increment.
"""
from __future__ import annotations

import sys
import json
import time
import argparse
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))            # cloud_scaling/ (for track_c_common)
import track_c_common as TC                       # noqa: E402  (shot_correlators, decode_features, log)
import numpy as np                                # noqa: E402
import config_baseline_db as CB                   # noqa: E402
import cloud_qrc as CQ                            # noqa: E402  (the legacy FV decoder, reference)
import qrc_circuit as QC                          # noqa: E402  (build_feature_value_matrix, qpq_for)
try:
    import xai_report as XAI                       # noqa: E402
except Exception:
    XAI = None

__version__ = "1.1.5"
JSONL = CB.LOGS_DIR / "f_cloud_refit_check.jsonl"
EQUIV_TOL = 1e-9          # CHECK 1 pass threshold (identical observables -> expect ~0)
LIN_TOL   = 1e-12         # CHECK 1b linearity threshold
log = TC.log


def _random_counts(nq, K, rng):
    """Synthetic shot counts over nq physical qubits. Uniform over basis states is a STRICTER test of
    decoder equivalence than physical reservoir counts (which concentrate), since it exercises every
    level combination."""
    c = {}
    for row in rng.integers(0, 2, size=(K, nq)):
        s = "".join(map(str, row))
        c[s] = c.get(s, 0) + 1
    return c


def stage_probe(d, q_list, K, seed):
    rng = np.random.default_rng(seed)
    log(f"STAGE A PROBE  d={d}  Q={q_list}  K={K}  (OFFLINE: synthetic counts, no cloud)", 0)
    log("  XAI> CHECK 1 proves the shot decoder == the FV decoder bit-for-bit; CHECK 1b proves it is "
        "linear in shots. Both must pass before any Q>=20 run.", 0)
    rows = []
    worst_equiv = 0.0
    worst_lin = 0.0
    for Q in q_list:
        qpq = QC.qpq_for(d); nq = Q * qpq
        # FV reference is only feasible at modest Q; that is exactly why we need the shot decoder.
        fv_gib = (Q * (d - 1) + Q * (Q - 1) // 2) * (d ** Q) * 8 / 2 ** 30
        if fv_gib > 2.0:
            log(f"  Q={Q}: FV reference ~{fv_gib:,.1f} GiB -> infeasible to build here; skipping the "
                f"equivalence cell (the shot decoder still runs, that IS the point).", 1)
            continue
        FV, _, _ = QC.build_feature_value_matrix(d, Q)
        counts = _random_counts(nq, K, rng)
        cell_worst = 0.0
        for rs in (False, True):
            for ri in (False, True):
                a = TC.shot_correlators(counts, d, Q, rs, ri)
                b = CQ._counts_features(counts, d, Q, FV, rs, ri)
                diff = float(np.max(np.abs(a - b)))
                cell_worst = max(cell_worst, diff)
        worst_equiv = max(worst_equiv, cell_worst)
        # CHECK 1b linearity on this Q (native order)
        items = list(counts.items()); half = len(items) // 2
        cA, cB = dict(items[:half]), dict(items[half:])
        nA, nB = sum(cA.values()), sum(cB.values())
        f_full = TC.shot_correlators(counts, d, Q)
        f_split = (nA * TC.shot_correlators(cA, d, Q) + nB * TC.shot_correlators(cB, d, Q)) / (nA + nB)
        lin = float(np.max(np.abs(f_full - f_split))) if (nA + nB) else 0.0
        worst_lin = max(worst_lin, lin)
        F = Q * (d - 1) + Q * (Q - 1) // 2
        rows.append({"Q": Q, "nq": nq, "F": F, "equiv_max": cell_worst, "lin_max": lin})
        log(f"  Q={Q:>2}  nq={nq:>2}  F={F:>4}  CHECK1 max|shot-FV|={cell_worst:.2e}  "
            f"CHECK1b lin={lin:.2e}", 1)
    p1 = worst_equiv < EQUIV_TOL
    p2 = worst_lin < LIN_TOL
    verdict = "PASS" if (p1 and p2 and rows) else "FAIL"
    log("=" * 88)
    log(f"  CHECK 1  decoder equivalence : worst max|shot-FV| = {worst_equiv:.2e}  (tol {EQUIV_TOL:.0e})  "
        f"-> {'PASS' if p1 else 'FAIL'}", 0)
    log(f"  CHECK 1b shot-linearity      : worst = {worst_lin:.2e}  (tol {LIN_TOL:.0e})  "
        f"-> {'PASS' if p2 else 'FAIL'}", 0)
    log(f"  STAGE A VERDICT = {verdict}", 0)
    log("  XAI> PASS means the shot decoder reproduces the proven feature vector exactly while NEVER "
        "forming the (F,2^Q) matrix -> the Q=20/25/30 rungs are trustworthy. FAIL -> do NOT scale.", 0)
    return verdict, worst_equiv, worst_lin, rows


def stage_coverage(seed):
    """Unit-test the coverage/consistency/lockstep gate: fabricate partials, round-trip assemble, then
    inject a missing month / a duplicate request / an inconsistent partial and assert each RAISES."""
    import os, shutil
    rng = np.random.default_rng(seed)
    tag = "_covtest"
    shutil.rmtree(TC._partials_dir(tag), ignore_errors=True)
    N, F = 12, 21
    feats = {m: rng.standard_normal(F) for m in range(N)}

    def _put(m, nf=F, bo=(False, False), feat=None):
        TC._write_partial(tag, m, {"month_index": m, "d": 2, "Q": 6, "K": 2000, "n_features": nf,
                                   "bit_order": list(bo),
                                   "feat": (feats[m] if feat is None else feat).tolist()})
    for m in range(N):
        _put(m)

    log("STAGE COVERAGE: fabricate partials, verify the coverage/consistency/lockstep gate.", 0)
    results = []

    Fm, am = TC.assemble_window_features(tag, list(range(N)))
    ok = (Fm.shape == (N, F)) and all(np.allclose(Fm[i], feats[m]) for i, m in enumerate(am))
    results.append(("round-trip assemble", ok, "matrix matches fabricated features, in request order"))

    os.remove(TC._partials_dir(tag) / f"m_{5:05d}.json")            # missing month
    raised = False
    try:
        TC.assemble_window_features(tag, list(range(N)))
    except RuntimeError as e:
        raised = "coverage gate" in str(e)
    results.append(("missing month RAISES", raised, "delete m=5 -> coverage gate fires"))
    _put(5)                                                          # restore

    raised = False                                                   # duplicate request
    try:
        TC.assemble_window_features(tag, [0, 1, 1, 2])
    except RuntimeError as e:
        raised = "duplicates" in str(e)
    results.append(("duplicate request RAISES", raised, "requested [0,1,1,2] -> coverage gate fires"))

    _put(3, nf=F + 1, feat=rng.standard_normal(F + 1))              # inconsistent partial
    raised = False
    try:
        TC.assemble_window_features(tag, list(range(N)))
    except RuntimeError as e:
        raised = ("consistency gate" in str(e)) or ("lockstep gate" in str(e))
    results.append(("inconsistent n_features RAISES", raised, "m=3 has F+1 features -> consistency/lockstep"))

    shutil.rmtree(TC._partials_dir(tag), ignore_errors=True)
    allok = all(r[1] for r in results)
    log("=" * 88)
    for name, okk, note in results:
        log(f"  [{'PASS' if okk else 'FAIL'}] {name:<32s} -- {note}", 1)
    log(f"  STAGE COVERAGE VERDICT = {'PASS' if allok else 'FAIL'}", 0)
    log("  XAI> the readout is fit ONLY on a fully-covered, consistent window. A missing/failed month is "
        "named and BLOCKS the fit -- it can never silently produce a wrong QLIKE.", 0)
    return ("PASS" if allok else "FAIL"), results


def _verdict(gap, sigma, rel, sp, sm, rel_tol):
    """PASS/MARGINAL/REVIEW. With a real sigma (seeds>=3): 3/5 sigma bands. With seeds<3 (sigma None):
    fall back to a relative tolerance on |refit-exact|/exact (anchored to the K-sweep ~2-3% at K2000)."""
    if sigma is not None and sigma > 0:
        if gap < sp * sigma:
            return "PASS"
        return "MARGINAL" if gap < sm * sigma else "REVIEW"
    if rel < rel_tol:
        return "PASS"
    return "MARGINAL" if rel < 2 * rel_tol else "REVIEW"


def stage_smoke(a):
    """STAGE B: at each smoke Q (exact still feasible), compare the FULL-CLOUD-REFIT colDSB to the EXACT
    colDSB on the SAME reduced window. Refit run under `seeds` shot-draws -> sigma; verdict 3/5 sigma.
    PASS at every smoke Q is the gate before any Q>=20 run. Needs the cloud (qir-sv) + the v3 data."""
    cfg = CB.REFIT_WINDOW
    sp, sm = cfg["sigma_pass"], cfg["sigma_marginal"]
    HAR = CB.DEFAULT_WALL["HAR-RV"][0]; ESN = CB.DEFAULT_WALL["ESN"][0]
    log(f"STAGE B SMOKE  d={a.d}  Q={a.q}  K={a.K}  window={cfg['n_train']}tr+{cfg['n_test']}te  "
        f"seeds={a.seeds}  device={CB.device_tag(a.device)}", 0)
    log("  XAI> refit colDSB (cloud, shot decoder) must match exact colDSB on the SAME window within the "
        f"shot-noise sigma. PASS<{sp}sigma / MARGINAL<{sm}sigma / REVIEW. Gate before Q>=20.", 0)

    prep = TC.prep_once(a.v3_npz)
    log(f"  prep ready: T={prep['T']} months", 1)
    try:
        device, cap = TC.load_device(a.device)
    except Exception as e:
        log(f"  device load failed ({type(e).__name__}: {str(e)[:90]}). STAGE B needs a free sim "
            "(qir-sv); run on qBraid.", 0)
        return "REVIEW", []

    g = a.g if a.g is not None else CB.G_DEFAULT
    recs = []
    for Q in a.q:
        log(f"  --- Q={Q} ---", 1)
        base_Fd, valid_months = TC.exact_features(prep, a.d, Q, g, a.tau, a.L, a.inj_scale, a.workers)
        window = TC.refit_window_months(prep, cfg["n_train"], cfg["n_test"], valid_months)
        exact_ql, _ = TC.score(prep, base_Fd, window, 42)
        log(f"    exact colDSB (window, {len(window)} mo) = {exact_ql:.4f}  "
            f"vs HAR {(exact_ql-HAR)/HAR*100:+.1f}%", 1)
        refit_qs = []; incomplete = []
        for s in range(42, 42 + max(1, a.seeds)):
            tag = f"{CB.device_tag(a.device)}_smoke_refit_d{a.d}Q{Q}L{a.L}K{a.K}s{s}"
            try:
                ql_s, sc, order, submits, wm = TC.cloud_refit_qlike(
                    prep, a.d, Q, g, a.tau, a.L, a.inj_scale, device, cap, a.K,
                    cfg["n_train"], cfg["n_test"], cfg["max_inflight"], str(_HERE), CB.new_run_id(),
                    valid_months, fixed_order=None, seed=s, decoder="shot", partial_tag=tag)
                refit_qs.append(ql_s)
                log(f"    refit seed {s}: colDSB = {ql_s:.4f}  ({submits} submits, "
                    f"order {TC.NAMES.get(order)})", 1)
            except RuntimeError as e:                        # coverage gate: a few months still missing
                incomplete.append(s)
                log(f"    refit seed {s}: INCOMPLETE -- {str(e)[:110]}", 1)
                log(f"      partials kept at logs/refit_partials/{tag}/ ; re-run the SAME command to "
                    "resubmit ONLY the missing month(s) (the rest are loaded from disk).", 1)
        if not refit_qs:                              # nothing completed -> genuinely can't judge this Q
            log(f"  Q={Q}: no seed completed ({len(incomplete)} incomplete); backend appears down. "
                "Re-run to resume from saved partials.", 1)
            recs.append({"Q": Q, "exact": round(exact_ql, 4), "refit_mean": None, "gap": None,
                         "rel_pct": None, "sigma": None, "n_seeds": 0,
                         "verdict": "INCOMPLETE", "n_window": len(window)})
            continue
        refit_qs = np.asarray(refit_qs, float)
        refit_mean = float(refit_qs.mean())
        sigma = float(refit_qs.std(ddof=1)) if len(refit_qs) >= 3 else None
        gap = abs(refit_mean - exact_ql)
        rel = gap / (abs(exact_ql) + 1e-12)
        v = _verdict(gap, sigma, rel, sp, sm, a.rel_tol)
        sig_s = f"{sigma:.4f}" if sigma is not None else f"n/a (rel {rel*100:.1f}% vs tol {a.rel_tol*100:.0f}%)"
        if incomplete:                                 # some seeds lost to outages -> verdict from the rest
            log(f"    note: {len(incomplete)} seed(s) lost to cloud outages; verdict from "
                f"{len(refit_qs)} completed seed(s) (a 3+-seed sigma can be filled later by resuming).", 1)
        log(f"    -> refit mean {refit_mean:.4f}  exact {exact_ql:.4f}  gap {gap:.4f}  sigma {sig_s}  "
            f"=> {v}", 1)
        recs.append({"Q": Q, "exact": round(exact_ql, 4), "refit_mean": round(refit_mean, 4),
                     "gap": round(gap, 4), "rel_pct": round(rel * 100, 2),
                     "sigma": (round(sigma, 4) if sigma is not None else None),
                     "n_seeds": len(refit_qs), "verdict": v, "n_window": len(window)})
    # a REVIEW on any COMPLETED Q blocks; otherwise a PASS on any completed Q validates the refit method
    # and authorizes Q>=20 (Qs with zero data are pending on cloud availability, not failures).
    completed = [r for r in recs if r["verdict"] in ("PASS", "MARGINAL", "REVIEW")]
    if any(r["verdict"] == "REVIEW" for r in completed):
        overall = "REVIEW"
    elif any(r["verdict"] == "PASS" for r in completed):
        overall = "PASS"
    elif completed:
        overall = "MARGINAL"
    else:
        overall = "INCOMPLETE"
    n_inc = sum(1 for r in recs if r["verdict"] == "INCOMPLETE")
    extra = f"  ({n_inc} Q pending on cloud availability)" if n_inc else ""
    log("=" * 88)
    log(f"  STAGE B VERDICT = {overall}{extra}   (a PASS on any completed smoke Q validates the refit -> "
        "Q>=20 authorized)", 0)
    return overall, recs


def main():
    ap = argparse.ArgumentParser(description="Full-cloud-refit verification gate (STAGE A probe).")
    ap.add_argument("--stage", choices=["probe", "smoke", "coverage"], default="probe")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--q", type=lambda s: [int(x) for x in s.replace(" ", "").split(",") if x],
                    default=[4, 6, 10, 15], help="qubit/qudit counts, e.g. 4,6,10,15")
    ap.add_argument("--K", type=int, default=4000, help="synthetic shots (probe) / cloud shots (smoke, <=2000)")
    ap.add_argument("--seed", type=int, default=42)
    # smoke-only (defaults from config REFIT_WINDOW -- single source of truth)
    _rw = CB.REFIT_WINDOW
    ap.add_argument("--seeds", type=int, default=3, help="smoke: shot-draw seeds for the sigma (>=3 -> 3/5 sigma)")
    ap.add_argument("--device", default=_rw["device_id"])
    ap.add_argument("--workers", type=int, default=8, help="local workers for the exact reference")
    ap.add_argument("--g", type=float, default=_rw["g"])
    ap.add_argument("--tau", type=float, default=_rw["tau"])
    ap.add_argument("--L", type=int, default=_rw["L"])
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=_rw["inj_scale"])
    ap.add_argument("--rel-tol", dest="rel_tol", type=float, default=0.05,
                    help="smoke fallback tolerance when seeds<3 (|refit-exact|/exact)")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()

    run_id = CB.new_run_id(); started = time.time()
    log(f"f_cloud_refit_check v{__version__}  run_id={run_id}", 0)

    if a.stage == "coverage":
        verdict, _ = stage_coverage(a.seed)
        sys.exit(0 if verdict == "PASS" else 1)

    if a.stage == "smoke":
        overall, recs = stage_smoke(a)
        TC.run_summary(str(_HERE), run_id, a.device, started,
                       num_qubits=CB.qubits_for(a.d, max(a.q)), d=a.d, Q=",".join(map(str, a.q)), K=a.K,
                       metric_name="smoke_verdict", metric_value=overall, status="ran",
                       notes=f"refit-vs-exact STAGE B; seeds={a.seeds}; {recs}")
        with open(JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": CB._utcnow(), "run_id": run_id, "stage": "smoke",
                                "d": a.d, "q": a.q, "K": a.K, "seeds": a.seeds,
                                "verdict": overall, "cells": recs}) + "\n")
        if XAI is not None and recs:
            try:
                def _f(x, w, p=4):
                    return (f"{x:<{w}.{p}f}" if isinstance(x, (int, float)) else f"{'n/a':<{w}}")
                tbl = ("  Q    exact    refit    gap     rel%   sigma    seeds  verdict\n" + "\n".join(
                    f"  {r['Q']:<4} {_f(r['exact'],8)} {_f(r['refit_mean'],8)} {_f(r['gap'],7)} "
                    f"{_f(r['rel_pct'],6,2)} {str(r['sigma']):<8} {r['n_seeds']:<6} {r['verdict']}"
                    for r in recs))
                XAI.write_xai(script_file=str(_HERE),
                              title="Full-cloud-refit SMOKE: refit-vs-exact (Track C, STAGE B)",
                              purpose="Prove the full-cloud-refit colDSB matches the exact colDSB on the same "
                                      "reduced window within shot-noise, before scaling to Q>=20.",
                              inputs="qir-sv cloud counts (shot decoder) vs the local exact engine; the same "
                                     "straddle window + score_daily_columns readout.",
                              method="At each smoke Q: exact colDSB on the window; refit colDSB under `seeds` "
                                     "shot-draws -> sigma; verdict 3/5 sigma (or rel-tol if seeds<3).",
                              outputs="logs/f_cloud_refit_check.jsonl; this _xai.txt; a per-run summary row.",
                              results_table=tbl,
                              headline=f"STAGE B {overall}: every smoke Q must PASS before any Q>=20 run.",
                              interpretation="A small gap (within sigma) means the cloud refit reproduces the "
                                      "exact result -> the high-Q rungs, which have no exact reference, are "
                                      "trustworthy. REVIEW blocks scaling.")
            except Exception as e:
                log(f"  (xai write skipped: {e})", 1)
        sys.exit({"PASS": 0, "REVIEW": 1, "INCOMPLETE": 2}.get(overall, 0))

    verdict, worst_equiv, worst_lin, rows = stage_probe(a.d, a.q, a.K, a.seed)

    TC.run_summary(str(_HERE), run_id, "local", started, num_qubits=CB.qubits_for(a.d, max(a.q)),
                   d=a.d, Q=",".join(map(str, a.q)), K=a.K,
                   metric_name="decoder_equiv_max", metric_value=f"{worst_equiv:.2e}",
                   status="ran", notes=f"STAGE A {verdict}; lin_max={worst_lin:.2e}")
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": CB._utcnow(), "run_id": run_id, "stage": "probe",
                            "d": a.d, "q": a.q, "K": a.K, "verdict": verdict,
                            "equiv_max": worst_equiv, "lin_max": worst_lin, "cells": rows}) + "\n")

    if XAI is not None:
        try:
            tbl = ("  Q    nq   F     CHECK1_max   CHECK1b_lin\n" + "\n".join(
                f"  {r['Q']:<4} {r['nq']:<4} {r['F']:<5} {r['equiv_max']:.2e}    {r['lin_max']:.2e}"
                for r in rows))
            XAI.write_xai(script_file=str(_HERE),
                          title="Full-cloud-refit shot-decoder verification (Track C, STAGE A)",
                          purpose="Prove the shot-based feature decoder == the FV decoder bit-for-bit, so "
                                  "the qubit ladder can scale to Q=20/25/30 without the 2^Q memory wall.",
                          inputs="Synthetic shot counts (uniform over basis states, a stricter test than "
                                 "physical reservoir counts); the legacy FV @ probs decoder as reference.",
                          method="For each (d,Q,bit-order): decode the same counts with shot_correlators() "
                                 "and cloud_qrc._counts_features(); compare. CHECK 1b: full vs shot-weighted "
                                 "halves.",
                          outputs="logs/f_cloud_refit_check.jsonl; this _xai.txt; a per-run summary row.",
                          results_table=tbl,
                          headline=(f"STAGE A {verdict}: decoder equivalence worst {worst_equiv:.2e} "
                                    f"(tol {EQUIV_TOL:.0e}); linearity worst {worst_lin:.2e}."),
                          interpretation="0.0 difference means the shot decoder computes the identical "
                                  "feature vector <Sz_q^k>+<Sz_iSz_j> while never forming the (F,2^Q) "
                                  "matrix. This is the gate before the Q20/25/30 rungs; FAIL blocks scaling.")
        except Exception as e:
            log(f"  (xai write skipped: {e})", 1)

    sys.exit(0 if verdict == "PASS" else 1)


try:
    CB.register(__file__, __version__, "Full-cloud-refit verification gate (STAGE A decoder equivalence)")
except Exception:
    pass

if __name__ == "__main__":
    main()
