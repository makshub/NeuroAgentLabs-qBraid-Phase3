# save_key.py  v1.1.1  --  store/UPDATE the qBraid API key, VERIFY it, and fire ONE tiny FREE
# job so you can see it on the qBraid dashboard. Hidden input (not echoed, not in shell history);
# writes ~/.qbraid/qbraidrc which the SDK reads. Safe to re-run.
#
# CHANGELOG
#   1.1.1  save with overwrite=True (+ direct-file fallback); env-var override warning; masked key;
#          real-API verification; then submit ONE 2-qubit Bell to the FREE QIR sim (qbraid:qbraid:
#          sim:qir-sv) so a job appears on the dashboard. Free sim => costs no credits.
import os
from getpass import getpass
from pathlib import Path

QIR_FREE_ID = "qbraid:qbraid:sim:qir-sv"     # FREE qBraid QIR state-vector simulator
rc = Path.home() / ".qbraid" / "qbraidrc"

def mask(k):
    return (k[:4] + "..." + k[-4:]) if k and len(k) > 8 else "(too short / empty)"

# 0) show where the key comes from -- an env var can OVERRIDE the file and cause stale-key 401s
print(f"Config file: {rc}  (exists: {rc.exists()})")
env_key = os.environ.get("QBRAID_API_KEY")
if env_key:
    print(f"!! QBRAID_API_KEY env var is SET ({mask(env_key)}) -- it can OVERRIDE the file.")
    print("   If verification below fails, unset it and re-run:")
    print("     PowerShell:  Remove-Item Env:QBRAID_API_KEY")
    print("     bash:        unset QBRAID_API_KEY")

key = getpass("Paste your NEW qBraid API key (hidden, press Enter): ").strip()
if not key:
    raise SystemExit("No key entered.")

# 1) save -- SDK with overwrite=True, else write the file directly
saved = False
try:
    from qbraid import QbraidProvider
    QbraidProvider(api_key=key).save_config(overwrite=True)
    saved = True
    print("Saved via QbraidProvider(...).save_config(overwrite=True).")
except Exception as e:
    print(f"SDK save_config failed ({e!r}); writing the config file directly.")
if not saved:
    import configparser
    rc.parent.mkdir(parents=True, exist_ok=True)
    cfg = configparser.ConfigParser()
    if rc.exists():
        cfg.read(rc)
    if "default" not in cfg:
        cfg["default"] = {}
    cfg["default"]["api-key"] = key
    cfg["default"].setdefault("url", "https://api-v2.qbraid.com/api/v1")
    with open(rc, "w") as f:
        cfg.write(f)
    print(f"Wrote {rc} directly.")
print(f"Stored key: {mask(key)}")

# 2) VERIFY -- make a real authenticated call (this is what actually proves the key)
print("Verifying against the qBraid API ...")
try:
    from qbraid.runtime import QbraidProvider
    prov = QbraidProvider()             # reads the saved key
    devices = prov.get_devices()        # real API call -> 401 if the key is invalid
    print(f"VERIFIED: the key works. {len(devices)} devices visible.")
except Exception as e:
    print(f"REJECTED: {e}")
    print("The key was stored but the qBraid server rejected it (401 = 'API key not found').")
    print("Fix: in account.qbraid.com > Account > API Keys, copy a FRESH key (no spaces/newlines),")
    print("     re-run this script; and if the QBRAID_API_KEY env var was flagged above, unset it first.")
    raise SystemExit(1)

# 3) FIRE ONE TINY FREE JOB -- a 2-qubit Bell on the FREE QIR sim, so it shows on your dashboard
print(f"Submitting one 2-qubit Bell circuit to the FREE simulator ({QIR_FREE_ID}) ...")
bell_qasm3 = ('OPENQASM 3.0;\ninclude "stdgates.inc";\n'
              'qubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n')
try:
    dev = prov.get_device(QIR_FREE_ID)
    job = dev.run(bell_qasm3, shots=20)
    job = job[0] if isinstance(job, (list, tuple)) else job
    jid = getattr(job, "id", None) or getattr(job, "job_id", None)
    print(f"  job submitted (id={jid}); waiting for result ...")
    res = job.result()
    counts = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
    print(f"  RESULT counts = {counts}   (a Bell state is ~50/50 on '00' and '11')")
    print("  This job is now visible on your qBraid dashboard (account.qbraid.com -> Jobs).")
    print("  It used the FREE simulator, so no credits were spent.")
except Exception as e:
    print(f"  Job submit/run failed ({e!r}). The key is fine (verified above); send me this error.")

print("Done. You can delete save_key.py now.  Next:  python qbraid_discover.py")
