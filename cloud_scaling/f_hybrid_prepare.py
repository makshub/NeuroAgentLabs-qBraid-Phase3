#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_hybrid_prepare.py

f_hybrid_prepare.py -- runs on the WINDOWS laptop (repo root). Three jobs:
  1. Builds hybrid_input.npz: per-window-month injection angles + month indices + the circuit constants
     (n_input, j_coup, trotter, g, tau, L, inj_scale) so the container needs ZERO repo imports.
  2. Assembles the hybrid_package/ source_module: hybrid_entry.py + VERBATIM copies of qrc_circuit.py,
     qudit_ops.py, qudit_engine.py + requirements.txt + __init__.py (Braket needs every dir importable).
  3. EQUIVALENCE CHECKS (no-drift gate, mandatory before every submission):
       (a) bundled-builder circuit == repo reset_free_circuit (identical QASM3), and
       (b) bundled decoder == repo shot_correlators (identical features on the same counts).
     If either fails, DO NOT SUBMIT -- the bundle has drifted from the repo.

One-line run (from repo root, Windows):
  python cloud_scaling/f_hybrid_prepare.py --q 20 --n-train 160 --n-test 60

version 1.1.1  (2026-07-03)  first cut.
"""
from __future__ import annotations

import sys
import json
import time
import shutil
import argparse
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import track_c_common as TC                       # noqa: E402
import numpy as np                                # noqa: E402
import config_baseline_db as CB                   # noqa: E402
import f_cloud_check as FC                        # noqa: E402

__version__ = "1.1.1"
log = TC.log

try:
    CB.register(__file__, __version__, "Hybrid-job prepare: input npz + package assembly + no-drift checks")
except Exception:
    pass

ROOT = _HERE.parents[1]
PKG = ROOT / "hybrid_package"
REQUIREMENTS = """qiskit==1.1.0
qiskit-aer-gpu==0.14.2
numpy>=1.23,<2.0
scipy>=1.10
"""


def main():
    ap = argparse.ArgumentParser(description="Prepare the Braket Hybrid Job bundle (input npz + package + checks)")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--q", type=int, default=20, help="target rung (angles are Q-independent; used for checks)")
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=0.44)
    ap.add_argument("--n-train", dest="n_train", type=int, default=CB.REFIT_WINDOW["n_train"])
    ap.add_argument("--n-test", dest="n_test", type=int, default=CB.REFIT_WINDOW["n_test"])
    ap.add_argument("--anchor-q", dest="anchor_q", type=int, default=6, help="cheap exact Q for valid months")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()
    started = time.time(); run_id = CB.new_run_id()
    log("=" * 92)
    log(f"F HYBRID PREPARE  v{__version__}   d={a.d} target Q={a.q}  window {a.n_train}tr+{a.n_test}te")
    log("=" * 92)

    # ---- 1. window months + angles (same code path as the ladder) ----
    prep = TC.prep_once(a.v3_npz)
    log(f"  prep ready: T={prep['T']} months", 1)
    log(f"  anchor Q={a.anchor_q} exact (cheap, local) -> valid months", 1)
    base_Fd, valid_months = TC.exact_features(prep, a.d, a.anchor_q, a.g, a.tau, a.L, a.inj_scale, a.workers)
    window = TC.refit_window_months(prep, a.n_train, a.n_test, valid_months)
    me_arr = prep["month_end"]
    A = np.stack([TC._angles(prep, int(me_arr[t]), a.L, 1.0) for t in window])   # UNSCALED; inj applied in-container
    log(f"  window: {len(window)} months  angles matrix {A.shape}", 1)

    # ---- 2. assemble the package ----
    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)
    (PKG / "__init__.py").write_text("")
    for src in [(_HERE.parent / "hybrid_entry.py"),
                (ROOT / "reservoir" / "qrc_circuit.py"),
                (ROOT / "reservoir" / "qudit_ops.py"),
                (ROOT / "reservoir" / "qudit_engine.py")]:
        shutil.copy2(src, PKG / src.name)
    (PKG / "requirements.txt").write_text(REQUIREMENTS)
    (PKG / "data").mkdir()
    trotter = getattr(FC.D5.qcfg, "TROTTER", 2)
    np.savez_compressed(PKG / "data" / "hybrid_input.npz",
                        month_index=np.asarray(window, int),
                        month_end=np.asarray([int(me_arr[t]) for t in window], int),
                        angles=A, g=a.g, tau=a.tau, inj_scale=a.inj_scale, L=a.L,
                        n_input=int(FC.N_INPUT), j_coup=float(FC.J_COUP), trotter=int(trotter))
    log(f"  package assembled at {PKG}  (entry + 3 verbatim reservoir files + requirements + data)", 1)

    # ---- 3. NO-DRIFT equivalence checks (mandatory gate) ----
    sys.path.insert(0, str(PKG))
    import importlib, hybrid_entry as HE                                   # noqa: E402
    importlib.reload(HE)
    from qiskit.qasm3 import dumps
    ang = a.inj_scale * A[0]
    qc_repo = FC.reset_free_circuit(a.d, a.q, a.g, a.tau, ang, measure=True)
    qc_pkg = HE.build_circuit(a.d, a.q, a.g, a.tau, ang, int(FC.N_INPUT), float(FC.J_COUP), int(trotter))
    same_circ = dumps(qc_repo) == dumps(qc_pkg)
    log(f"  CHECK circuit  (bundled == repo QASM3): {'PASS' if same_circ else 'FAIL'}", 1)
    rng = np.random.default_rng(0)
    fake_counts = {format(int(x), f"0{a.q}b"): int(c) for x, c in
                   zip(rng.integers(0, 2 ** min(a.q, 30), size=50), rng.integers(1, 99, size=50))}
    diffs = [float(np.max(np.abs(HE.shot_correlators(fake_counts, a.d, a.q, rs, ri)
                                 - TC.shot_correlators(fake_counts, a.d, a.q, rs, ri))))
             for rs in (False, True) for ri in (False, True)]
    same_dec = max(diffs) == 0.0
    log(f"  CHECK decoder  (bundled == repo, 4 bit-orders): {'PASS' if same_dec else 'FAIL'} "
        f"(max diff {max(diffs):.2e})", 1)
    verdict = "READY" if (same_circ and same_dec) else "DRIFT -- DO NOT SUBMIT"
    log("=" * 92)
    log(f"  PREPARE VERDICT = {verdict}", 0)
    if verdict == "READY":
        log("  next (on a FREE qBraid Lab CPU pod, after `qbraid jobs enable braket`):", 0)
        log(f"    python cloud_scaling/f_hybrid_submit.py --q {a.q} --dry-run     # then without --dry-run", 0)
    TC.run_summary(str(_HERE), run_id, "local", started, d=a.d, Q=a.q,
                   status="ready" if verdict == "READY" else "drift",
                   notes=f"hybrid prepare: {len(window)}mo, circ={same_circ}, dec={same_dec}")


if __name__ == "__main__":
    main()
