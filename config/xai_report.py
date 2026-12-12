#!/usr/bin/env python3
"""
config/xai_report.py
--------------------
Explainable-AI report writer for the NeuroAgent QRC pipeline.

THE STANDARD (blood-test panel): no metric is ever reported as a bare number.
Every value is shown the way a lab reports a blood result --

      <your value>   <reference range>   <flag>   <plain-language meaning>

so any reader (including a competition judge with no QRC background) can tell at
a glance whether a number is good, what it physically means, and how it compares
to the baselines that matter.

The module has two layers:

  1. METRICS -- a registry that KNOWS every quantity the pipeline reports
     (ESP, MC, C2, D, qubits, g, tau, QLIKE, corr, accuracy, ...): its full
     name, what it physically measures, its reference range / benchmark, which
     direction is "better", and how to convert a raw value into a verdict
     (PASS / COLLAPSED / BEATS-HAR / ...). Add a metric == add one entry here.

  2. Renderers -- turn a results row (dict) or table into an explained panel:
        explain_metrics(row)   -> per-metric "lab result" blocks
        reference_card(keys)   -> reference ranges only (a legend for tables)
     plus the original write_xai() block writer, kept backward-compatible and
     now able to auto-attach the explained panel when given metrics=...

Unknown metrics degrade gracefully (value shown + "no reference defined" note),
so nothing in the existing ~97 pipeline scripts breaks.
"""

from __future__ import annotations
import math
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

# ============================================================================
#  PROJECT REFERENCE POINTS  (the "normal ranges" -- edit here, used everywhere)
# ============================================================================
# These are the established baselines/benchmarks this project measures against.
# Centralised so a single edit updates every interpretation in every report.
BENCH = {
    "ESP_OK":          0.10,   # echo-state property is valid below this
    "MC_QUBIT":        0.59,   # linear memory of the d=2, Q=12 qubit reservoir
    "CAPNODE_QUBIT":   0.136,  # capacity-per-node of that qubit baseline
    "CAPDIM_QUBIT":    0.136,  # capacity-per-dimension of that baseline
    "CAPDIM_COLLAPSE": 0.080,  # cap/dim seen in the d>=8 memory-collapse regime
    "QLIKE_TRAINMEAN": 0.903,  # predicting the training mean (worst sane forecast)
    "QLIKE_PERSIST":   0.375,  # persistence (yesterday's value) forecast
    "QLIKE_HAR":       0.321,  # HAR-RV econometric benchmark (the bar to beat)
    "QLIKE_LI":        0.295,  # Li et al. (2025) published QRC target
    "QBRAID_QUBITS":   30,     # free qBraid device qubit ceiling
    "CPU_DIM":         1_000_000,  # ~comfortable local-CPU statevector dimension
}

# flag tokens (kept ASCII-friendly for plain-text reports)
PASS, GOOD, STRONG, OK, LOW, WEAK, FAIL, COLLAPSED, POOR, INFO, BEST = (
    "PASS", "GOOD", "STRONG", "OK", "LOW", "WEAK", "FAIL", "COLLAPSED",
    "POOR", "--", "BEST")


# ============================================================================
#  METRIC REGISTRY
# ============================================================================
@dataclass
class Metric:
    key: str
    name: str                 # full human name
    what: str                 # plain-language meaning (the "what it tells you")
    ref: str                  # reference range / benchmark text (the lab's range)
    better: str = ""          # "low" | "high" | ""  (descriptive metrics use "")
    fmt: str = "{:.3f}"       # value formatting
    classify: Optional[Callable[[float, dict], tuple]] = None  # (val,row)->(flag,note)
    section: str = "performance"   # "structural" | "performance"


def _qudit_name(d: int) -> str:
    return {2: "qubit (2-level)", 3: "qutrit (3-level)", 4: "ququart (4-level)",
            8: "ququoct (8-level)"}.get(int(d), f"{int(d)}-level qudit")


# ---- classify functions: turn a raw value (+ row context) into (flag, note) ----
def _cls_d(v, row):
    v = int(v); extra = ""
    if v == 4:   extra = " -- this model's memory-efficiency sweet spot"
    elif v >= 8: extra = " -- WARNING: d>=8 loses temporal memory in this model"
    elif v == 2: extra = " -- the standard qubit baseline"
    return (INFO, f"each node is a {_qudit_name(v)}{extra}")

def _cls_Q(v, row):
    return (INFO, f"{int(v)} qudit nodes make up the reservoir; more nodes = larger "
                  f"reservoir but more hardware and (in this model) less memory per node")

def _cls_D(v, row):
    d, Q = row.get("d"), row.get("Q")
    eq = f" = {int(d)}^{int(Q)}" if d and Q else ""
    return (INFO, f"the reservoir's quantum state is a vector of {int(v):,} complex "
                  f"amplitudes{eq}; every added node multiplies this by d, so it grows "
                  f"exponentially (local CPU is comfortable to ~{BENCH['CPU_DIM']:,})")

def _cls_qubits(v, row):
    return (INFO, f"physical qubits required on hardware = Q x log2(d); the free "
                  f"qBraid device ceiling is ~{BENCH['QBRAID_QUBITS']} qubits")

def _cls_g(v, row):
    return (INFO, "mixing strength (transverse-field ratio h/J), chosen by validation. "
                  "Too low: input never mixes (no echo-state). Too high: over-mixing "
                  "erases memory. Useful window ~1.5-6; ~1.5-2 favours memory")

def _cls_tau(v, row):
    return (INFO, "Trotter evolution time per input step. Larger = more mixing per "
                  "sample. Tuned by validation (tested ~0.3-0.6 here)")

def _cls_secs(v, row):
    return (INFO, "wall-clock compute time for this cell on the machine that ran it")

def _cls_esp(v, row):
    ok = BENCH["ESP_OK"]
    if v < ok:
        return (PASS, f"the reservoir forgets its initial state (margin {ok - v:.3f} "
                      f"below the {ok:.2f} limit) -> it has the fading memory needed to "
                      f"compute reliably")
    return (FAIL, f"at/above the {ok:.2f} limit the reservoir still remembers where it "
                  f"started: the echo-state property is violated and outputs are not "
                  f"trustworthy (cell reported as ESP-infeasible)")

def _cls_mc(v, row):
    b = BENCH["MC_QUBIT"]
    if v < 0.10:  return (COLLAPSED, "essentially no temporal memory -- the reservoir is "
                                     "memoryless (this is the failure mode seen at d>=8)")
    if v < b:     return (LOW,  f"below the qubit baseline ({b}); some memory but less than "
                                f"the standard 12-qubit reservoir")
    if v < 1.0:   return (GOOD, f"above the qubit baseline ({b}); more linear memory than the "
                                f"12-qubit reservoir")
    return (STRONG, f"more than one full timestep of recallable history; well above the "
                    f"qubit baseline ({b}) -- a memory-dense reservoir")

def _cls_c2(v, row):
    return (INFO, "nonlinear processing power: how well a linear readout of the reservoir "
                  "features reconstructs degree-2 (product) functions of past inputs. "
                  "Higher = more nonlinear expressivity; complements MC and tends to rise "
                  "as nodes (or rich cross-moment readout) increase")

def _cls_total(v, row):
    return (INFO, "total information-processing capacity = MC + C2. Roughly set by the "
                  "Hilbert dimension; the split between memory (MC) and nonlinearity (C2) "
                  "is what reservoir SHAPE controls")

def _cls_capnode(v, row):
    b = BENCH["CAPNODE_QUBIT"]; r = v / b if b else 0
    if v < b: return (LOW, f"below qubit per-node efficiency ({b})")
    flag = STRONG if r >= 2 else GOOD
    return (flag, f"{r:.1f}x the qubit baseline ({b}) -- each node delivers {r:.1f}x the "
                  f"computational power of a single qubit node (the headline efficiency number)")

def _cls_capdim(v, row):
    b, col = BENCH["CAPDIM_QUBIT"], BENCH["CAPDIM_COLLAPSE"]
    if v <= col + 1e-9: return (LOW, f"near the memory-collapse floor (~{col}); little of the "
                                     f"exponential state space is doing useful work")
    if v < b:           return (OK,  f"below the qubit baseline ({b}) but above the collapse "
                                     f"floor (~{col})")
    return (GOOD, f"at/above the qubit baseline ({b}); the dimension is being used efficiently")

def _cls_qlike(v, row):
    p, h, li, tm = (BENCH["QLIKE_PERSIST"], BENCH["QLIKE_HAR"],
                    BENCH["QLIKE_LI"], BENCH["QLIKE_TRAINMEAN"])
    if v > tm: return (POOR,   f"worse than predicting the training mean ({tm}) -- not learning")
    if v > p:  return (WEAK,   f"worse than persistence ({p}) -- weaker than 'tomorrow = today'")
    if v > h:  return (OK,     f"beats persistence ({p}) but not yet HAR-RV ({h})")
    if v > li: return (STRONG, f"BEATS HAR-RV ({h}) -- the econometric gold-standard benchmark")
    return (BEST, f"beats the Li et al. (2025) QRC target ({li}) -- state-of-the-art territory")

def _cls_corr(v, row):
    if v < 0.3:  return (WEAK, "little linear agreement between forecast and reality")
    if v < 0.7:  return (OK,   "moderate forecast skill")
    return (GOOD, "strong agreement between predicted and actual values (1.0 = perfect)")

def _cls_acc(v, row):
    nc = row.get("n_classes", 10); base = 1.0 / nc
    if v <= base + 1e-9: return (POOR, f"at/below random guessing ({base:.2f} for {nc} classes)")
    return (GOOD if v < 0.9 else STRONG,
            f"above the {base:.2f} random baseline for {nc} classes")


METRICS: dict[str, Metric] = {m.key: m for m in [
    # ---- structural / descriptive (what the configuration IS) ----------------
    Metric("d", "Local dimension (levels per node)",
           "How many energy levels each quantum node has.",
           "d=2 qubit | d=4 ququart (sweet spot) | d>=8 memory collapses",
           "", "{:.0f}", _cls_d, "structural"),
    Metric("Q", "Reservoir size (number of nodes)",
           "How many qudit nodes make up the reservoir.",
           "integer >= 2", "", "{:.0f}", _cls_Q, "structural"),
    Metric("D", "Hilbert-space dimension (d^Q)",
           "Total size of the reservoir's quantum state.",
           "= d^Q; CPU-comfortable to ~1e6", "", "{:.0f}", _cls_D, "structural"),
    Metric("qubits", "Physical qubit cost",
           "Hardware price tag of the reservoir.",
           f"= Q x log2(d); device ceiling ~{BENCH['QBRAID_QUBITS']}",
           "", "{:.0f}", _cls_qubits, "structural"),
    Metric("g", "Transverse-field ratio h/J (mixing strength)",
           "How hard the reservoir stirs information between levels.",
           "useful ~1.5-6; ~1.5-2 favours memory", "", "{:.2f}", _cls_g, "structural"),
    Metric("tau", "Trotter step (evolution time per input)",
           "How long the reservoir evolves per input sample.",
           "tuned by validation (~0.3-0.6)", "", "{:.2f}", _cls_tau, "structural"),
    Metric("secs", "Wall-clock seconds",
           "Compute time for this cell.", "machine-dependent", "", "{:.0f}",
           _cls_secs, "structural"),
    # ---- performance (how WELL it computes) ----------------------------------
    Metric("ESP", "Echo-State Property (max trajectory difference)",
           "How completely the reservoir forgets its initial condition. A reservoir "
           "MUST forget where it started to compute reliably ('fading memory'). "
           "Measured as the largest gap between two copies fed the same input from "
           "different starting states.",
           f"normal < {BENCH['ESP_OK']:.2f}  (0 = perfect)",
           "low", "{:.3f}", _cls_esp),
    Metric("MC", "Linear memory capacity",
           "How many past inputs the reservoir can linearly reconstruct -- its short-"
           "term memory length (sum over delays k of R^2 for recalling input k steps "
           "ago). MC=1.0 ~ one full timestep of history is perfectly recoverable.",
           f"qubit baseline {BENCH['MC_QUBIT']} | ~0 = collapsed | >=1 = memory-dense",
           "high", "{:.2f}", _cls_mc),
    Metric("C2", "Quadratic (nonlinear) capacity",
           "How well the reservoir reconstructs nonlinear (degree-2/product) functions "
           "of past inputs -- its nonlinear processing power, complementary to MC.",
           "0 = purely linear; higher = more nonlinear (observed ~0.4-1.1)",
           "high", "{:.2f}", _cls_c2),
    Metric("total", "Total capacity (MC + C2)",
           "Combined linear + nonlinear capacity.",
           "= MC + C2; roughly set by Hilbert dimension", "high", "{:.2f}", _cls_total),
    Metric("cap_node", "Capacity per node (efficiency)",
           "Total capacity divided by node count -- how much computational power each "
           "physical node delivers. The headline resource-efficiency number.",
           f"qubit baseline {BENCH['CAPNODE_QUBIT']}; higher = more efficient",
           "high", "{:.3f}", _cls_capnode),
    Metric("cap_dim", "Capacity per qubit-equivalent (total / log2 D)",
           "How much of the exponential state space is doing useful work.",
           f"qubit baseline {BENCH['CAPDIM_QUBIT']} | ~{BENCH['CAPDIM_COLLAPSE']} = collapse regime",
           "high", "{:.3f}", _cls_capdim),
    Metric("QLIKE", "QLIKE volatility-forecast loss",
           "The standard variance-robust scoring rule for volatility forecasts "
           "(Patton 2011); asymmetrically penalises under- and over-prediction of "
           "variance. The competition's primary finance metric.",
           f"train-mean {BENCH['QLIKE_TRAINMEAN']} > persistence {BENCH['QLIKE_PERSIST']} "
           f"> HAR-RV {BENCH['QLIKE_HAR']} > Li-target {BENCH['QLIKE_LI']}  (LOWER is better)",
           "low", "{:.3f}", _cls_qlike),
    Metric("corr", "Predicted-vs-realised correlation",
           "Linear correlation between forecast and actual values.",
           "0 = no skill, 1 = perfect", "high", "{:.3f}", _cls_corr),
    Metric("accuracy", "Classification accuracy",
           "Fraction of correctly classified items (e.g. MNIST).",
           "random = 1/num_classes; higher is better", "high", "{:.3f}", _cls_acc),
]}

# common aliases so callers can use either spelling
_ALIASES = {"cap/node": "cap_node", "cap/dim": "cap_dim", "s": "secs",
            "MC_z": "MC", "qlike": "QLIKE", "acc": "accuracy", "Corr": "corr"}


def _canon(key: str) -> str:
    return _ALIASES.get(key, key)


# ============================================================================
#  RENDERERS
# ============================================================================
def _wrap(text: str, indent: int, width: int = 92) -> str:
    pad = " " * indent
    return textwrap.fill(text, width=width, initial_indent=pad, subsequent_indent=pad)


def _field(label: str, text: str, width: int = 92) -> str:
    """One labelled field with continuation lines aligned under the text."""
    prefix = "      " + label
    return textwrap.fill(text, width=width, initial_indent=prefix,
                         subsequent_indent=" " * len(prefix))


def explain_metric(key: str, value, row: dict | None = None) -> str:
    """Return a blood-test-style block for one metric value."""
    row = row or {}
    k = _canon(key)
    m = METRICS.get(k)
    if m is None:
        return (f"  {key} = {value}\n"
                f"      (no reference defined -- add '{key}' to the METRICS registry "
                f"in xai_report.py to get a meaning + range)")
    try:
        vstr = m.fmt.format(float(value))
    except (TypeError, ValueError):
        vstr = str(value)
    flag, note = (m.classify(float(value), row) if (m.classify and _isnum(value))
                  else (INFO, m.what))
    arrow = {"low": "  (lower=better)", "high": "  (higher=better)"}.get(m.better, "")
    lines = [f"  {m.key:<9}= {vstr:<9} [{flag}]   {m.name}"]
    if m.section == "performance":
        lines.append(_field("reference : ", f"{m.ref}{arrow}"))
        lines.append(_field("what it is: ", m.what))
        if flag != INFO:        # only show a value-specific reading when there's a verdict
            lines.append(_field("your value: ", note))
    else:
        lines.append(_field("means     : ", note))
    return "\n".join(lines)


def _isnum(v) -> bool:
    try:
        float(v); return not (isinstance(v, float) and math.isnan(v))
    except (TypeError, ValueError):
        return False


# preferred display order
_ORDER = ["d", "Q", "D", "qubits", "g", "tau",
          "ESP", "MC", "C2", "total", "cap_node", "cap_dim",
          "QLIKE", "corr", "accuracy", "secs"]


def explain_metrics(row: dict, title: str = "RESULTS EXPLAINED") -> str:
    """Full lab-panel for one results row: structural config first, then a
    performance panel where each metric shows value / range / flag / meaning."""
    keys = [k for k in _ORDER if _canon(k) in {_canon(x) for x in row}]
    keys += [k for k in row if _canon(k) not in {_canon(x) for x in keys}]
    struct = [k for k in keys if (METRICS.get(_canon(k)) and
                                  METRICS[_canon(k)].section == "structural")]
    perf = [k for k in keys if k not in struct]

    out = [f"{title}  (read like a lab panel: value | reference range | flag | meaning)",
           "=" * 92, "",
           "CONFIGURATION (what this reservoir IS):", "-" * 92]
    for k in struct:
        out.append(explain_metric(k, _get(row, k), row)); out.append("")
    out += ["PERFORMANCE (how well it computes -- your value vs the reference range):",
            "-" * 92]
    for k in perf:
        out.append(explain_metric(k, _get(row, k), row)); out.append("")
    out.append("FLAG KEY:  PASS/BEST/STRONG/GOOD = good  |  OK = acceptable  |  "
               "LOW/WEAK = below benchmark  |  FAIL/COLLAPSED/POOR = failed  |  -- = informational")
    return "\n".join(out)


def reference_card(keys) -> str:
    """Reference-range legend for a set of metrics (use with multi-row tables)."""
    out = ["METRIC REFERENCE CARD (what each column means and its normal range):",
           "-" * 92]
    for key in keys:
        m = METRICS.get(_canon(key))
        if not m:
            out.append(f"  {key:<9}: (no reference defined)"); continue
        arrow = {"low": " [lower better]", "high": " [higher better]"}.get(m.better, "")
        out.append(f"  {m.key:<9}: {m.name}")
        out.append(_wrap(f"{m.what}", indent=13))
        out.append(_wrap(f"range: {m.ref}{arrow}", indent=13))
        out.append("")
    return "\n".join(out)


def _get(row, key):
    if key in row: return row[key]
    for alias, canon in _ALIASES.items():
        if canon == _canon(key) and alias in row: return row[alias]
        if alias == key and canon in row:         return row[canon]
    return row.get(_canon(key))


# ============================================================================
#  ORIGINAL BLOCK WRITER  (kept backward-compatible, now metrics-aware)
# ============================================================================
def _block(heading: str, body) -> str:
    line = "-" * 78
    if isinstance(body, (list, tuple)):
        body = "\n".join(f"  - {b}" for b in body)
    elif isinstance(body, dict):
        body = "\n".join(f"  {k:<22}: {v}" for k, v in body.items())
    return f"{line}\n{heading}\n{line}\n{body}\n"


def fmt_metrics_table(rows: dict, cols: list) -> str:
    head = f"  {'model':<26}" + "".join(f"{c:>10}" for c in cols)
    out = [head, "  " + "-" * (26 + 10 * len(cols))]
    for name, m in rows.items():
        line = f"  {name:<26}"
        for c in cols:
            v = m.get(c)
            line += f"{v:>10.4f}" if isinstance(v, (int, float)) else f"{'-':>10}"
        out.append(line)
    return "\n".join(out)


def _qa_block(qa) -> str:
    if isinstance(qa, str):
        return qa
    lines = []
    if qa.get("claim"):    lines.append(f"  CLAIM    : {qa['claim']}")
    if qa.get("evidence"): lines.append(f"  EVIDENCE : {qa['evidence']}")
    if qa.get("verdict"):  lines.append(f"  VERDICT  : {qa['verdict']}")
    return "\n".join(lines)


def write_xai(script_file: str, title: str, purpose: str,
              inputs, method, outputs, results_table: str,
              interpretation, caveats=None, glossary=None, out_path=None,
              headline=None, practical_use=None, quantum_advantage=None,
              metrics: dict | None = None, metric_keys=None) -> Path:
    """Write the companion _xai.txt.

    New, optional, recommended:
      metrics      : a results-row dict {key: value} for the headline cell. When
                     given, a blood-test-style 'RESULTS EXPLAINED' panel is
                     auto-generated (value / reference range / flag / meaning for
                     every metric), and the glossary is auto-filled if omitted.
      metric_keys  : iterable of metric keys to print a reference card for (use
                     for multi-row tables where one headline row doesn't apply).
    """
    name = Path(script_file).stem
    out_path = (Path(out_path) if out_path is not None
                else Path(script_file).resolve().parent / f"{name}_xai.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    header = (
        f"{'=' * 92}\n"
        f"EXPLAINABLE-AI REPORT  --  {title}\n"
        f"script : {name}.py\n"
        f"run at : {ts}\n"
        f"{'=' * 92}\n\n"
        "Auto-generated when the script finishes. Every result is reported like a\n"
        "blood-test panel: your value, the reference range it should fall in, a\n"
        "PASS/GOOD/COLLAPSED-style flag, and a plain-language meaning -- so the\n"
        "numbers are interpretable without reading the source.\n\n"
    )

    parts = [header]
    if headline or practical_use or quantum_advantage:
        bluf = []
        if headline:
            bluf.append(f"  BOTTOM LINE: {headline}")
        if practical_use:
            bluf += ["", "  PRACTICAL USE (why this matters in the real world):",
                     f"    {practical_use}"]
        if quantum_advantage:
            bluf += ["", "  QUANTUM ADVANTAGE (is the quantum part doing real work here?):"]
            qa = _qa_block(quantum_advantage)
            bluf.append("\n".join("    " + ln.strip() if ln.strip() else ln
                                  for ln in qa.split("\n")))
        parts.append(_block("0. COMPETITION SUMMARY (read this first)", "\n".join(bluf)))

    parts += [_block("1. WHAT THIS SCRIPT DOES", purpose),
              _block("2. INPUTS (data + parameters consumed)", inputs),
              _block("3. METHOD (how it works, step by step)", method),
              _block("4. OUTPUTS (files written)", outputs),
              _block("5. RESULTS (actual numbers from THIS run)", results_table)]

    # NEW: the blood-test panel
    if metrics:
        parts.append(_block("6. RESULTS EXPLAINED (each value vs its reference range)",
                            explain_metrics(metrics)))
        next_no = 7
    else:
        next_no = 6

    parts.append(_block(f"{next_no}. INTERPRETATION (what the results mean vs baselines)",
                        interpretation)); next_no += 1

    if metric_keys is not None:
        parts.append(_block(f"{next_no}. METRIC REFERENCE CARD", reference_card(metric_keys)))
        next_no += 1
    if glossary is None and metrics:
        glossary = reference_card([k for k in metrics if _canon(k) in METRICS])
    if glossary:
        parts.append(_block(f"{next_no}. METRIC GLOSSARY", glossary)); next_no += 1
    if caveats:
        parts.append(_block(f"{next_no}. CAVEATS & ASSUMPTIONS", caveats))

    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


# ============================================================================
#  DEMO: render the example row so you can see the panel
# ============================================================================
if __name__ == "__main__":
    example = {"d": 4, "Q": 4, "D": 256, "qubits": 8, "g": 4.0, "tau": 0.4,
               "ESP": 0.077, "MC": 0.83, "C2": 0.54, "total": 1.37,
               "cap_node": 0.342, "cap_dim": 0.171, "secs": 98}
    print(explain_metrics(example))
