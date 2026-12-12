import pathlib

p = pathlib.Path("config_baseline_db.py")
s = p.read_text()

old = '"sizes":     [6, 8, 10, 12, 16, 20, 30],   # reservoir sizes Q to map'
new = '"sizes":     [6, 8, 10, 12, 16, 20, 30, 40, 50, 60, 80, 100, 102],   # extended -- Q=30 nn/ring cleared the floor comfortably (7.3%/6.6% vs 1%), true ceiling unmapped; pushed to 102 to find it'
assert old in s, "ANCHOR NOT FOUND -- paste back your RIGETTI_DISCOVERY['sweep'] block, I will re-anchor"
s = s.replace(old, new, 1)

old_ver = '__version__ = "1.2.14"'
new_ver = '__version__ = "1.2.15"'
assert old_ver in s, "VERSION ANCHOR NOT FOUND -- paste your current __version__ line"
s = s.replace(old_ver, new_ver, 1)

p.write_text(s)
print("patched OK -> config 1.2.15, sweep sizes extended to 102")