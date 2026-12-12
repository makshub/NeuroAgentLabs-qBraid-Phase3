#!/usr/bin/env python3
"""
tools/rag/research_rag.py
=========================
Local, offline Retrieval-Augmented research index over the WHOLE NeuroAgent QRC repo.
Retrieval-ONLY: `ask` returns the most relevant source chunks with EXACT citations
(file + page/line/section) and similarity scores -- it never writes ungrounded prose,
so every answer is traceable back to a file you can open. Nothing leaves the machine
after the one-time embedding-model download.

WHY THIS EXISTS (vs a chat tool's PDF search): this covers the FULL local corpus
-- code, configs, _xai.txt reports, jsonl ledgers, transcripts, paper drafts -- not just
uploaded PDFs, runs offline, gives verifiable file+line citations, and is queryable from
the CLI next to your runs.

CORPUS (walked from the repo root): .pdf (per page) | .py (line ranges) | .md/.docx
(by section) | .jsonl ledgers (line ranges) | _xai.txt + transcripts + .txt (line ranges).
HARD-EXCLUDED: .git, __pycache__, runs/ and *.npz/*.npy checkpoints, raw data (*.csv),
the index folder itself, and anything matching *key*/save_key/.env (no secrets embedded).

EMBEDDINGS: local BAAI/bge-small-en-v1.5 (sentence-transformers, 384-d) -> a FAISS cosine
index. INCREMENTAL: a manifest stores each file's content hash, so `build` re-embeds only
new/changed files and reuses the rest (re-runs after a new _xai.txt take seconds).

RUN
  one-time install (qnn_env):
    pip install sentence-transformers faiss-cpu pypdf python-docx
  build (first build downloads the ~130 MB model once; offline after):
    python tools/rag/research_rag.py build
  refresh after writing new files (incremental, fast):
    python tools/rag/research_rag.py build
  full rebuild from scratch:
    python tools/rag/research_rag.py build --rebuild
  ask (retrieval-only; prints chunks + citations + scores):
    python tools/rag/research_rag.py ask "why is g around 1.5 the sweet spot?"
    python tools/rag/research_rag.py ask "ESN QLIKE vs HAR" --k 8 --type paper,pdf
    python tools/rag/research_rag.py ask "checkpoint resume logic" --type code

CHANGELOG
  1.1.2  (2026-12-13) docstring wording only; no logic changed.
  1.1.1  initial: incremental local FAISS index over the full repo; retrieval-only with
         file+page/line/section citations; bge-small embeddings; manifest-based skip +
         --rebuild; [HH:MM:SS]+ETA echo; _xai companion; selftest with a stub embedder.
"""
from __future__ import annotations

__version__ = "1.1.2"

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# --- locations ---------------------------------------------------------------
_THIS = Path(__file__).resolve()
REPO_ROOT = _THIS.parents[2]                       # tools/rag/research_rag.py -> repo root
INDEX_DIR = _THIS.parent / "index"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# include / exclude rules
INCLUDE_EXT = {".pdf", ".py", ".md", ".docx", ".jsonl", ".txt"}
EXCLUDE_DIR_PARTS = {".git", "__pycache__", "runs", "index", ".ipynb_checkpoints",
                     "node_modules", ".venv", "venv"}
EXCLUDE_EXT = {".npz", ".npy", ".csv", ".png", ".jpg", ".jpeg", ".gif", ".pdf.tmp"}
EXCLUDE_NAME_SUBSTR = ("key", "save_key", ".env", "secret", "token")   # never embed secrets

# chunking
PROSE_WORDS = 450          # ~600 tokens
PROSE_OVERLAP = 80
CODE_LINES = 60
CODE_OVERLAP = 10


# ============================================================================
#  LIVE ECHO  ([HH:MM:SS] + plain-language XAI + wave-aware ETA)
# ============================================================================
def _ts():
    return time.strftime("%H:%M:%S")

def log(msg="", indent=0):
    print(f"[{_ts()}] {'  ' * indent}{msg}", flush=True)

def xai(msg, indent=1):
    log(f"XAI> {msg}", indent)

class ETA:
    """Wave-aware ETA: 'estimating...' until the first wave finishes, then projects."""
    def __init__(self, total, label, n_waves=10):
        self.total, self.label = max(total, 1), label
        self.done, self.t0 = 0, time.perf_counter()
        self.wave = max(1, self.total // max(n_waves, 1))
    def tick(self, n=1):
        self.done += n
        if self.done % self.wave and self.done < self.total:
            return
        el = time.perf_counter() - self.t0
        if self.done < self.wave:
            log(f"[{self.label}] {self.done}/{self.total}  elapsed {el:5.1f}s  est. remaining estimating...", 1)
        else:
            rem = el / self.done * (self.total - self.done)
            log(f"[{self.label}] {self.done}/{self.total}  elapsed {el:5.1f}s  est. remaining ~{rem/60:.1f} min", 1)


# ============================================================================
#  FILE DISCOVERY
# ============================================================================
def _excluded(p: Path) -> bool:
    if any(part in EXCLUDE_DIR_PARTS for part in p.parts):
        return True
    if p.suffix.lower() in EXCLUDE_EXT:
        return True
    low = p.name.lower()
    if any(s in low for s in EXCLUDE_NAME_SUBSTR):
        return True
    return False

def discover(root: Path):
    """Yield indexable files under root, applying include/exclude rules."""
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in INCLUDE_EXT:
            continue
        if _excluded(p):
            continue
        out.append(p)
    return out

def file_hash(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(65536), b""):
            h.update(blk)
    return h.hexdigest()[:16]


# ============================================================================
#  KIND + EXTRACTION  (returns a list of "units": text + locator + kind)
# ============================================================================
def kind_of(p: Path) -> str:
    name = p.name.lower()
    if p.suffix.lower() == ".pdf":
        return "pdf"
    if p.suffix.lower() == ".py":
        return "code"
    if p.suffix.lower() in (".md", ".docx"):
        return "paper"
    if p.suffix.lower() == ".jsonl":
        return "ledger"
    if name.endswith("_xai.txt"):
        return "xai"
    if "transcript" in str(p).lower():
        return "transcript"
    return "text"

def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def extract_units(p: Path, kind: str):
    """Return [(text, locator)] units before chunking. Locator is a human citation suffix."""
    try:
        if kind == "pdf":
            from pypdf import PdfReader
            units = []
            for i, page in enumerate(PdfReader(str(p)).pages, 1):
                t = (page.extract_text() or "").strip()
                if t:
                    units.append((t, f"p.{i}"))
            return units
        if kind == "paper" and p.suffix.lower() == ".docx":
            import docx
            doc = docx.Document(str(p))
            units, sec, buf = [], "(intro)", []
            for para in doc.paragraphs:
                txt = para.text.strip()
                if not txt:
                    continue
                if (para.style and para.style.name or "").lower().startswith("heading"):
                    if buf:
                        units.append(("\n".join(buf), f"§{sec}")); buf = []
                    sec = txt[:60]
                else:
                    buf.append(txt)
            if buf:
                units.append(("\n".join(buf), f"§{sec}"))
            return units
        if kind == "paper":            # .md -> split on headers
            text = _read_text(p)
            units, sec, buf = [], "(top)", []
            for line in text.splitlines():
                if line.lstrip().startswith("#"):
                    if buf:
                        units.append(("\n".join(buf), f"§{sec}")); buf = []
                    sec = line.lstrip("#").strip().strip("*").strip()[:60] or sec
                else:
                    buf.append(line)
            if buf:
                units.append(("\n".join(buf), f"§{sec}"))
            return units
        # code / ledger / xai / transcript / text -> the whole file, line-tracked
        return [(_read_text(p), None)]
    except Exception as e:
        log(f"[warn] could not read {p.name}: {e}", 1)
        return []


# ============================================================================
#  CHUNKING
# ============================================================================
def chunk_prose(text, base_locator, path_rel):
    """Word-window chunks (~PROSE_WORDS, PROSE_OVERLAP overlap). Carries the unit locator."""
    words = text.split()
    if not words:
        return []
    chunks, i = [], 0
    while i < len(words):
        seg = words[i:i + PROSE_WORDS]
        loc = base_locator if base_locator else "chunk"
        chunks.append({"text": " ".join(seg), "cite": f"{path_rel} {loc}".strip()})
        if i + PROSE_WORDS >= len(words):
            break
        i += PROSE_WORDS - PROSE_OVERLAP
    return chunks

def chunk_lines(text, path_rel):
    """Line-window chunks with real line-range citations (code/ledger/xai/transcript/text)."""
    lines = text.splitlines()
    if not lines:
        return []
    chunks, i = [], 0
    while i < len(lines):
        a, b = i, min(i + CODE_LINES, len(lines))
        body = "\n".join(lines[a:b]).strip()
        if body:
            chunks.append({"text": body, "cite": f"{path_rel}:{a + 1}-{b}"})
        if b >= len(lines):
            break
        i += CODE_LINES - CODE_OVERLAP
    return chunks

def chunks_for_file(p: Path, root: Path):
    kind = kind_of(p)
    rel = str(p.relative_to(root))
    units = extract_units(p, kind)
    out = []
    for text, loc in units:
        if kind in ("code", "ledger", "xai", "transcript", "text"):
            new = chunk_lines(text, rel)
        else:                                   # pdf / paper -> prose with page/section
            new = chunk_prose(text, loc, rel)
        for c in new:
            c["kind"] = kind
            c["path"] = rel
        out.extend(new)
    return out


# ============================================================================
#  EMBEDDER  (local bge-small; stub for offline self-test)
# ============================================================================
class Embedder:
    def __init__(self, stub=False):
        self.stub = stub or os.environ.get("RAG_STUB_EMBED") == "1"
        self.dim = 384
        self.model = None
        if not self.stub:
            from sentence_transformers import SentenceTransformer
            log(f"loading embedding model {MODEL_NAME} (first run downloads ~130 MB, then offline)...", 1)
            self.model = SentenceTransformer(MODEL_NAME)
            self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts, eta=None):
        if self.stub:                           # deterministic hash vectors (offline tests only)
            vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
            for i, t in enumerate(texts):
                rng = np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
                vecs[i] = rng.standard_normal(self.dim)
                if eta:
                    eta.tick()
        else:
            vecs = []
            B = 64
            for s in range(0, len(texts), B):
                vecs.append(self.model.encode(texts[s:s + B], normalize_embeddings=False,
                                              show_progress_bar=False))
                if eta:
                    eta.tick(min(B, len(texts) - s))
            vecs = np.vstack(vecs).astype(np.float32)
        # L2-normalize -> inner product == cosine
        n = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(n, 1e-8, None)


# ============================================================================
#  INDEX I/O  (atomic; embeddings.npy is the cache + source of truth)
# ============================================================================
def _atomic_write_bytes(path: Path, write_fn):
    tmp = path.with_suffix(path.suffix + ".tmp")
    write_fn(tmp)
    for _ in range(6):
        try:
            os.replace(tmp, path); return
        except PermissionError:
            time.sleep(0.5)
    os.replace(tmp, path)

def save_index(emb, meta, manifest):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    def _save_npy(t):
        with open(t, "wb") as fh:               # file handle -> np.save won't append .npy
            np.save(fh, emb)
    _atomic_write_bytes(INDEX_DIR / "embeddings.npy", _save_npy)
    _atomic_write_bytes(INDEX_DIR / "meta.jsonl",
                        lambda t: t.write_text("\n".join(json.dumps(m) for m in meta), encoding="utf-8"))
    _atomic_write_bytes(INDEX_DIR / "manifest.json",
                        lambda t: t.write_text(json.dumps(manifest, indent=2), encoding="utf-8"))
    import faiss
    idx = faiss.IndexFlatIP(emb.shape[1] if emb.size else 384)
    if emb.size:
        idx.add(emb)
    faiss.write_index(idx, str(INDEX_DIR / "faiss.index"))

def load_index():
    emb = np.load(INDEX_DIR / "embeddings.npy")
    meta = [json.loads(l) for l in (INDEX_DIR / "meta.jsonl").read_text(encoding="utf-8").splitlines() if l]
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))
    return emb, meta, manifest


# ============================================================================
#  BUILD  (incremental: re-embed only changed files)
# ============================================================================
def cmd_build(root: Path, rebuild=False, stub=False):
    log("=" * 78)
    log(f"RAG BUILD  v{__version__}   root={root}")
    log("=" * 78)
    xai("walks the repo, splits files into chunks (pdf by page, code by line-range, paper by "
        "section), embeds them locally, and stores a FAISS cosine index. Only NEW/CHANGED files "
        "are re-embedded; unchanged files are reused -> fast re-runs.")

    files = discover(root)
    log(f"discovered {len(files)} indexable files (after excludes).", 1)

    old_meta, old_emb, old_manifest = [], None, {}
    if not rebuild and (INDEX_DIR / "manifest.json").exists():
        try:
            old_emb, old_meta, old_manifest = load_index()
            log(f"resuming from existing index ({len(old_meta)} chunks, "
                f"{len(old_manifest)} files).", 1)
        except Exception as e:
            log(f"[warn] could not load existing index ({e}); doing a full rebuild.", 1)
            old_meta, old_emb, old_manifest = [], None, {}

    # map old chunks by file for reuse
    old_by_file = {}
    if old_emb is not None and len(old_meta) == len(old_emb):
        for i, m in enumerate(old_meta):
            old_by_file.setdefault(m["path"], []).append((m, old_emb[i]))

    cur_hashes = {str(p.relative_to(root)): file_hash(p) for p in files}
    new_files = [p for p in files if old_manifest.get(str(p.relative_to(root))) != cur_hashes[str(p.relative_to(root))]]
    reused_files = [p for p in files if p not in new_files]
    dropped = [f for f in old_manifest if f not in cur_hashes]
    log(f"{len(new_files)} new/changed to embed | {len(reused_files)} reused | "
        f"{len(dropped)} removed.", 1)

    # chunk the new/changed files
    new_chunks = []
    for p in new_files:
        new_chunks.extend(chunks_for_file(p, root))
    log(f"chunked new/changed files -> {len(new_chunks)} chunks to embed.", 1)

    emb = Embedder(stub=stub)
    meta, vecs = [], []

    # reuse unchanged
    for p in reused_files:
        rel = str(p.relative_to(root))
        for (m, v) in old_by_file.get(rel, []):
            meta.append(m); vecs.append(v)

    # embed new/changed
    if new_chunks:
        eta = ETA(len(new_chunks), "embedding", n_waves=12)
        nv = emb.encode([c["text"] for c in new_chunks], eta=eta)
        for c, v in zip(new_chunks, nv):
            meta.append({"path": c["path"], "kind": c["kind"], "cite": c["cite"],
                         "text": c["text"][:1200]})    # store a preview for display
            vecs.append(v)

    emb_arr = np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, emb.dim), np.float32)
    save_index(emb_arr, meta, cur_hashes)
    log("-" * 78)
    by_kind = {}
    for m in meta:
        by_kind[m["kind"]] = by_kind.get(m["kind"], 0) + 1
    log(f"INDEX SAVED: {len(meta)} chunks across {len(files)} files -> {INDEX_DIR}", 0)
    log(f"  by kind: {by_kind}", 1)
    _write_xai(root, files, meta, by_kind, new_files, reused_files, dropped, stub)
    return 0


# ============================================================================
#  ASK  (retrieval-only -> ranked chunks + citations + scores)
# ============================================================================
def cmd_ask(query, k=6, types=None, path_filter=None, stub=False):
    if not (INDEX_DIR / "faiss.index").exists():
        log("no index found -> run `python tools/rag/research_rag.py build` first.")
        return 1
    import faiss
    emb_arr, meta, _ = load_index()
    idx = faiss.read_index(str(INDEX_DIR / "faiss.index"))
    embd = Embedder(stub=stub)
    qv = embd.encode([BGE_QUERY_PREFIX + query])
    # over-fetch, then filter by type/path
    D, I = idx.search(qv, min(max(k * 6, k), len(meta)) if len(meta) else 1)
    log("=" * 78)
    log(f"QUERY: {query!r}   (top {k}; retrieval-only, every hit cites a file you can open)")
    log("=" * 78)
    shown = 0
    for score, i in zip(D[0], I[0]):
        if i < 0 or i >= len(meta):
            continue
        m = meta[i]
        if types and m["kind"] not in types:
            continue
        if path_filter and path_filter.lower() not in m["path"].lower():
            continue
        shown += 1
        preview = " ".join(m["text"].split())[:320]
        log(f"[{shown}] score {float(score):.3f}  {m['kind']:<10} {m['cite']}", 1)
        log(f"      {preview}", 1)
        if shown >= k:
            break
    if not shown:
        log("no matches after filters -> loosen --type/--path or rebuild the index.", 1)
    else:
        xai("these are SOURCE chunks, not a generated answer -- open the cited file/line to verify. "
            "Add --k for more, --type pdf,code,paper,ledger,transcript,xai,text to scope.")
    return 0


# ============================================================================
#  XAI COMPANION
# ============================================================================
def _write_xai(root, files, meta, by_kind, new_files, reused, dropped, stub):
    p = _THIS.parent / "research_rag_xai.txt"
    lines = [
        "=" * 92,
        "EXPLAINABLE-AI REPORT  --  research_rag.py (local retrieval index over the QRC repo)",
        f"run at : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "=" * 92, "",
        "0. WHAT THIS IS",
        "   A local, offline search index over the WHOLE repo. `ask` returns the most relevant",
        "   source chunks with exact citations (file + page/line/section) -- retrieval only, no",
        "   generated prose, so every result is verifiable.", "",
        "1. CORPUS INDEXED",
        f"   root            : {root}",
        f"   files indexed   : {len(files)}",
        f"   chunks total    : {len(meta)}",
        f"   chunks by kind  : {by_kind}",
        f"   embedding model : {'STUB (offline test)' if stub else MODEL_NAME}", "",
        "2. THIS BUILD",
        f"   new/changed embedded : {len(new_files)}",
        f"   reused (unchanged)   : {len(reused)}",
        f"   removed from index   : {len(dropped)}", "",
        "3. EXCLUDED (never embedded)",
        "   .git, __pycache__, runs/ and *.npz/*.npy checkpoints, raw data *.csv, the index",
        "   folder, and anything matching *key*/save_key/.env (no secrets are embedded).", "",
        "4. HOW TO USE",
        '   python tools/rag/research_rag.py ask "your question" [--k N] [--type ...] [--path ...]',
        "   Re-run `build` after writing new files; it re-embeds only what changed.", "",
        "5. CAVEATS",
        "   Retrieval quality depends on the local model; the index reflects the files at build",
        "   time -- rebuild to pick up edits. Citations point to the chunk's file+location.",
    ]
    (p).write_text("\n".join(lines), encoding="utf-8")
    log(f"wrote {p.name}", 0)


# ============================================================================
#  SELFTEST  (stub embedder, tiny synthetic corpus -> mechanics only)
# ============================================================================
def _selftest():
    import tempfile, shutil
    global INDEX_DIR
    root = Path(tempfile.mkdtemp())
    (root / "config").mkdir()
    (root / "paper.md").write_text("# Intro\nThe transverse field ratio g controls the phase.\n"
                                   "## Method\nWe pick g around 1.5 as the sweet spot.\n", encoding="utf-8")
    (root / "config" / "engine.py").write_text("\n".join(f"line {i}: code here" for i in range(120)),
                                                encoding="utf-8")
    (root / "run_xai.txt").write_text("QLIKE result vs HAR baseline 0.3209 here.\n" * 5, encoding="utf-8")
    (root / "runs").mkdir(); (root / "runs" / "seed42.npz").write_bytes(b"x")     # must be excluded
    (root / "save_key.py").write_text("SECRET=123", encoding="utf-8")            # must be excluded

    ok = True
    def ck(c, m):
        nonlocal ok; ok = ok and bool(c); print(f"  [{'PASS' if c else 'FAIL'}] {m}")

    files = discover(root)
    names = {f.name for f in files}
    ck("paper.md" in names and "engine.py" in names and "run_xai.txt" in names, "discovers paper/code/xai")
    ck("seed42.npz" not in names and "save_key.py" not in names, "excludes runs/*.npz and *key*")

    ck(kind_of(root / "run_xai.txt") == "xai" and kind_of(root / "paper.md") == "paper", "kind_of routes types")
    ch = chunks_for_file(root / "config" / "engine.py", root)
    ck(all(":" in c["cite"] for c in ch), "code chunks carry line-range citations")
    chp = chunks_for_file(root / "paper.md", root)
    ck(any("§" in c["cite"] for c in chp), "paper chunks carry §section citations")

    INDEX_DIR = root / "index"
    cmd_build(root, rebuild=True, stub=True)
    ck((INDEX_DIR / "faiss.index").exists(), "build writes a faiss index")
    n1 = len(load_index()[1])
    cmd_build(root, rebuild=False, stub=True)            # re-run -> all reused, same count
    ck(len(load_index()[1]) == n1, "incremental re-build reuses unchanged files (stable chunk count)")

    print("=" * 60); print("  SELFTEST:", "ALL PASS" if ok else "FAILURES")
    shutil.rmtree(root, ignore_errors=True)
    return 0 if ok else 1


# ============================================================================
#  CLI
# ============================================================================
def main():
    ap = argparse.ArgumentParser(description="Local retrieval index over the QRC repo (retrieval-only).")
    sub = ap.add_subparsers(dest="cmd")

    b = sub.add_parser("build", help="index/refresh the corpus (incremental)")
    b.add_argument("--root", default=str(REPO_ROOT), help="repo root to index")
    b.add_argument("--rebuild", action="store_true", help="full rebuild (ignore existing index)")

    a = sub.add_parser("ask", help="retrieve top chunks + citations for a query")
    a.add_argument("query", help="your question (in quotes)")
    a.add_argument("--k", type=int, default=6, help="how many chunks to return")
    a.add_argument("--type", default="", help="comma filter: pdf,code,paper,ledger,transcript,xai,text")
    a.add_argument("--path", default="", help="only chunks whose path contains this substring")

    ap.add_argument("--selftest", action="store_true", help="mechanics self-test (stub embedder, no model)")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if args.cmd == "build":
        return cmd_build(Path(args.root).resolve(), rebuild=args.rebuild)
    if args.cmd == "ask":
        types = [t.strip() for t in args.type.split(",") if t.strip()] or None
        return cmd_ask(args.query, k=args.k, types=types, path_filter=args.path or None)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
