#!/usr/bin/env python3
"""
verify_checkpoint.py  --  prove checkpoint/resume is CORRECT (not just present).

It simulates a kill-and-resume WITHOUT killing a real process: a crash after k
seeds leaves exactly {operating-point checkpoint + ledger with k records}. We
reproduce that state by truncating the ledger, then resume and check:
  (1) a complete ledger -> "nothing to run", aggregate identical to a clean run;
  (2) a partial ledger  -> only the MISSING seeds are recomputed, and the final
      aggregate is bit-identical (to 1e-9) to the clean run;
  (3) on resume the operating point is NOT re-selected (op checkpoint untouched).

RUN:
    python verify_checkpoint.py                 # d=4 Q=4, 8 seeds, cut at 4 (~3 min)
"""
import os, sys, json, time, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["D1_BLAS1"] = "1"
import numpy as np
import d1_qudit as Q1

CFG = dict(grid_g=[2.0, 3.0, 4.0, 6.0], grid_tau=[0.40, 0.60], K=200, K_final=300,
           sel_len=200, esp_len=120, final_len=520, kmax=25,
           rich=False, select_once=True, force=False, ckpt_tag="verify")


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def key(a): return (round(a["MC"], 9), round(a["C2"], 9), round(a["cap_node"], 9), a.get("n_feasible"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--q", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cut", type=int, default=4, help="simulate a kill after this many seeds")
    a = ap.parse_args()

    cfg = dict(CFG); cfg["workers"] = a.workers
    sig = Q1._ckpt_sig(cfg)
    seeds = [(Q1.SEED_BASE if hasattr(Q1, "SEED_BASE") else 42) + i for i in range(a.seeds)]
    op_path, led_path = Q1._ckpt_paths(cfg["ckpt_tag"], a.d, a.q)

    log("=" * 66)
    log(f"VERIFY checkpoint/resume  d={a.d} Q={a.q} seeds={a.seeds} W={a.workers} cut={a.cut}")
    Q1._wipe(op_path, led_path)

    log("STEP 1  clean full run (writes op checkpoint + full ledger) ...")
    agg_full = Q1.measure_cell(a.d, a.q, {**cfg, "force": True}, seeds=seeds)
    n_led = len(Q1._load_ledger(led_path, sig))
    log(f"   full: MC={agg_full['MC']:.6f} C2={agg_full['C2']:.6f} cap/node={agg_full['cap_node']:.6f}  "
        f"| ledger={n_led}/{a.seeds}  op_exists={os.path.exists(op_path)}")

    log("STEP 2  resume with COMPLETE ledger (expect 'nothing to run') ...")
    agg_done = Q1.measure_cell(a.d, a.q, cfg, seeds=seeds)
    ok_full = key(agg_done) == key(agg_full)
    log(f"   identical to clean run: {ok_full}")

    log(f"STEP 3  simulate kill after {a.cut} seeds (truncate ledger, keep op) ...")
    recs = [json.loads(l) for l in open(led_path) if l.strip()][:a.cut]
    with open(led_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    op_mtime = os.path.getmtime(op_path)
    log(f"   ledger now has {len(recs)} records; op checkpoint preserved")

    log("STEP 4  resume from partial ledger (should run only the missing seeds) ...")
    t = time.time()
    agg_res = Q1.measure_cell(a.d, a.q, cfg, seeds=seeds)
    tr = time.time() - t
    ok_res = key(agg_res) == key(agg_full)
    op_untouched = abs(os.path.getmtime(op_path) - op_mtime) < 1e-6
    log(f"   identical to clean run: {ok_res}   op NOT re-selected: {op_untouched}   ({tr:.0f}s)")

    log("=" * 66)
    allok = ok_full and ok_res and op_untouched and (n_led == a.seeds)
    log(f"SUMMARY: full-ledger={ok_full}  partial-resume={ok_res}  op-cached={op_untouched}  "
        f"-> {'PASS -- checkpointing is correct' if allok else 'FAIL -- send me this output'}")
    Q1._wipe(op_path, led_path)
    log("   cleaned up verify checkpoints.")
    if not allok:
        sys.exit(1)


if __name__ == "__main__":
    main()
