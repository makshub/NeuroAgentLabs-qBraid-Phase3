# RAG and Data Stores — NeuroAgent QRC Research Tooling

**Version 1.0 · June 2026 · Neuro Agent Labs**

This document explains the local Retrieval-Augmented Generation (RAG) research index
(`tools/rag/research_rag.py`), the SQLite results store (`tools/results_db.py`), and the
broader landscape of "stores" — what each one is, which ones we use, and why. It is written
to be read end-to-end once, then kept as a reference. Nothing here touches the QRC forecaster
itself; these are tools for the research and writing workflow *around* it.

---

## 1. What RAG is, and what it is for here

Retrieval-Augmented Generation is a pattern from large-language-model systems: instead of
relying on a model's memory, you **retrieve** relevant source text first and ground the answer
in it. The retrieval half is the valuable, reusable part, and that is exactly what we built.

Our tool is **retrieval-only**: you ask a question, it returns the most relevant chunks of your
own corpus with **exact citations** (file + page, line range, or section) and a similarity
score. It never invents prose. You form the answer from the chunks, and every
claim traces back to a file you can open. This is deliberate: for research and paper-writing,
a traceable source beats a fluent-but-unverifiable summary.

**Why not just use a chat tool's PDF search?** It retrieves over uploaded PDFs,
which is great for literature. Our tool earns its place by covering the **whole local corpus** —
code, configs, `_xai.txt` reports, `jsonl` ledgers, transcripts, paper drafts — running
**offline** (nothing leaves your machine after setup), giving **verifiable file+line citations**,
and being **queryable from the CLI** next to your runs.

---

## 2. How the RAG pipeline works

The flow has five stages, all local:

1. **Discover.** Walk the repo from `C:\Users\milan\code\neuroagent_qrc`, collecting indexable
   files and applying exclusion rules (see §6).
2. **Extract + chunk.** Turn each file into text and split it into overlapping pieces small
   enough to embed, with a citation attached to each piece:
   - PDFs → per page → cite `Li2026.pdf p.4`
   - `.py` code → ~60-line windows → cite `cloud_qrc.py:301-360`
   - `.md` / `.docx` paper drafts → by section heading → cite `NeuroAgent_QRC_Finance_v1_6.md §2.2`
   - `.jsonl` ledgers, `_xai.txt`, transcripts, `.txt` → line-range windows → cite `ledger.jsonl:1-40`
3. **Embed (vectorize).** Each chunk is passed through a local embedding model
   (`BAAI/bge-small-en-v1.5`) that turns text into a **384-dimensional vector** capturing its
   meaning. Similar text lands at nearby points in this 384-D space. This is the "vectorization"
   step — the heart of RAG.
4. **Index.** All vectors go into a **FAISS** cosine index. Your query is embedded the same way,
   and retrieval is a nearest-neighbour search: which chunk vectors point most nearly the same
   direction as the query vector.
5. **Retrieve + cite.** Return the top-k chunks with their citations and scores, optionally
   filtered by type or path.

The embeddings are **cached** (`embeddings.npy` + a hash manifest), so re-running `build` after
writing one new `_xai.txt` re-embeds only that file and reuses the rest — seconds, not minutes.

---

## 3. The landscape of "stores"

"Store" is overloaded. The crucial split: **retrieval stores** serve a search/RAG system;
**feature stores** serve a model's input columns. They solve different problems. Below is each
store, what it does, and whether it benefits *this* project.

### 3.1 Vector store — *we use this*

Holds the embeddings and does similarity search. It is the engine of RAG. The real distinction
is **library vs service**:

- **Lightweight (a library, in-process):** FAISS (ours), or Chroma-local, LanceDB, sqlite-vss.
  Runs inside your Python process over a few files; no server. Ours is a **flat** index
  (`IndexFlatIP`) — it compares your query against *every* chunk exactly.
  *Benefits:* zero infrastructure, fully offline, reproducible, backed up by copying a folder,
  and **exact** (best possible recall). At a few thousand chunks it is instant.
  *Limits:* single process, no concurrency, whole index in RAM; exact search would eventually
  slow down at very large scale.

- **"Proper" (a vector database service):** Qdrant, Weaviate, Milvus, Pinecone, or `pgvector`.
  Run as a server you talk to over a network.
  *Benefits:* **scale** (millions–billions of vectors via *approximate* search like HNSW/IVF),
  **concurrency** (many users/processes), **server-side metadata filtering and hybrid
  keyword+vector search**, and **operations** (persistence, backups, replication, sharding).
  *Cost:* a service to run, secure, and maintain — and approximate search trades a little recall
  for speed.

**For us:** thousands of chunks, one user, one offline machine. Flat FAISS is exact and instant;
a vector DB would be pure overhead. The honest trigger to revisit is only if the corpus passes
~100k–1M chunks (it will not, from papers + code) or several people need concurrent access.

### 3.2 Document / metadata store — *we use this (inline)*

The vector index finds *which* chunks match; something must hold the actual **text + citation**
for those chunks. Large systems use a separate document DB (Elasticsearch, MongoDB). Ours keeps
it inline in `meta.jsonl` beside the index — same job, no server. Correct at our scale; you would
only split it out if the stored text grew too large to sit alongside the vectors.

### 3.3 Embedding cache — *we use this*

Stores computed embeddings so unchanged content is not re-embedded. Ours is `embeddings.npy`
plus the hash manifest. This is why incremental `build` is fast. A genuine, already-present
benefit.

### 3.4 Feature store — *we do NOT use this (correctly)*

A feature store (Feast, Tecton, Hopsworks) is **model-serving** infrastructure, not retrieval.
It manages the engineered numeric **features** that go *into* a predictor. Its headline benefits:

- **Train/serve consistency (no skew):** the same feature code feeds both training and live
  prediction, so the model never sees differently-computed inputs in production.
- **Point-in-time correctness:** joining a feature to a historical event returns only what was
  knowable *at that timestamp* — the anti-leakage guarantee.
- **Feature reuse, versioning, lineage:** define a feature once, share it across models, record
  how it was computed.
- **Online serving:** low-latency fetch of the latest feature values for real-time inference.

**For us:** the QRC forecaster does not need one. Its "features" are the reservoir readout moments
and three RV lags, computed deterministically inside the pipeline, for one model, offline, with
no online serving. A feature store would add a serving layer for problems (many models, real-time
features, shared catalogs) we do not have.

**The one real connection:** the feature store's *core idea* — point-in-time correctness — is
exactly the make-or-break concern for the **parked exogenous-feature track** (RAG/LLM → market
news / macro features → the reservoir, the RCX-style extension). If we ever build that, every
retrieved feature for month *t* must contain only information available *before* month *t*, or the
result is leakage-inflated fiction. We would not need Feast for it — a disciplined point-in-time
join in our own code suffices at our scale — but the *principle* a feature store sells is precisely
what would protect that future track. Principle yes; tool no.

### 3.5 SQLite results store — *we now use this (`tools/results_db.py`)*

A small relational store for **querying experiment results across runs**. The per-seed `.npz`
files and `runs/<cell>/ledger.jsonl` remain the source of truth; the SQLite DB is a derived,
rebuildable view. Once you have several campaigns (different K, g, tau, d, seed sets), questions
like "which cell has the best mean QLIKE?", "every seed below 0.31?", or "how does QLIKE move with
K?" become one SQL query instead of a hand-rolled script. This is separate from RAG — it indexes
*results*, not *documents* — but it is a genuinely useful store for the experiment-tracking side,
so we added it.

### 3.6 Other stores (for completeness, not used)

- **Object / blob store** (S3): holds raw files. For us the local filesystem is this — fine.
- **Key-value cache** (Redis): caches results/sessions for high-traffic apps. No benefit for a
  single local user.
- **Graph store** (GraphRAG: entities + relationships): powerful for "how do these concepts
  connect" questions, but heavy to build and overkill for our corpus.

### 3.7 Summary table

| Store | What it does | In our tooling? | Upgrade worth it for us? |
|---|---|---|---|
| Vector store (FAISS, lightweight) | embed + similarity search | **yes** | right size as-is |
| Vector DB (Qdrant/Weaviate/…) | scale, concurrency, hybrid search | no | only if >100k chunks or multi-user |
| Document / metadata store | holds chunk text + citations | **yes** (`meta.jsonl`) | inline is fine |
| Embedding cache | skip re-embedding unchanged files | **yes** (`embeddings.npy` + manifest) | already in |
| Feature store (Feast/Tecton) | serve model features, point-in-time | no | no for RAG; *principle* matters for the exogenous track |
| SQLite results store | query campaign results with SQL | **yes** (`results_db.py`) | added |
| Object / KV / graph | raw files / caching / entity graphs | filesystem only | no |

---

## 4. Using the RAG index (`tools/rag/research_rag.py`)

**One-time install** (in `qnn_env`):

```
pip install sentence-transformers faiss-cpu pypdf python-docx
```

**Build the index** (first run downloads the ~130 MB embedding model once, then fully offline;
indexes the whole repo):

```
python tools/rag/research_rag.py build
```

**Refresh after writing new files** (a new `_xai.txt`, ledger, or paper version) — re-embeds only
what changed, in seconds:

```
python tools/rag/research_rag.py build
```

**Full rebuild from scratch:**

```
python tools/rag/research_rag.py build --rebuild
```

**Ask** (retrieval-only; returns cited source chunks, never invented prose):

```
python tools/rag/research_rag.py ask "why is g around 1.5 the sweet spot?"
python tools/rag/research_rag.py ask "ESN QLIKE vs HAR" --k 8 --type paper,pdf
python tools/rag/research_rag.py ask "checkpoint resume logic" --type code
python tools/rag/research_rag.py ask "reset channel faithfulness" --path cloud_qrc
```

Flags: `--k N` (how many chunks), `--type pdf,code,paper,ledger,transcript,xai,text` (scope by
kind), `--path substr` (scope by file path).

The index is written to `tools/rag/index/` (`faiss.index`, `embeddings.npy`, `meta.jsonl`,
`manifest.json`), plus a `research_rag_xai.txt` companion explaining the build.

---

## 5. Using the results store (`tools/results_db.py`)

No extra install (SQLite ships with Python).

**Ingest / refresh** the DB from the campaign ledgers (idempotent — re-run anytime):

```
python tools/results_db.py ingest
```

**Per-cell leaderboard** — mean ± 95% CI vs the HAR / ESN / Li wall, best first:

```
python tools/results_db.py summary
```

**Arbitrary read-only SQL** over the results:

```
python tools/results_db.py query "SELECT K, COUNT(*) n, AVG(qlike) m FROM seed_results GROUP BY K"
python tools/results_db.py query "SELECT cell_tag, seed, qlike FROM seed_results WHERE qlike < 0.31 ORDER BY qlike"
python tools/results_db.py query "SELECT g, tau, AVG(qlike) m FROM seed_results GROUP BY g, tau ORDER BY m"
```

Schema (table `seed_results`, primary key `cell_tag + seed`):
`cell_tag, engine, d, Q, g, tau, K, scheme, seed, qlike, corr, ridge_k, code_version, ts`.

The DB lives at `tools/results_db/results.sqlite` with a `results_db_xai.txt` companion. It is
rebuilt from the ledgers, so it is always safe to delete and re-`ingest`.

---

## 6. What is excluded (and why secrets are safe)

The RAG `build` walks the repo but **never** embeds:

- `.git`, `__pycache__`, `node_modules`, virtualenvs, and the `index/` folder itself;
- `runs/` and `*.npz` / `*.npy` checkpoints (large, binary, not searchable text);
- raw data files (`*.csv`) and images (`*.png`, `*.jpg`, …);
- **anything whose name matches `key` / `save_key` / `.env` / `secret` / `token`** — so API keys
  and credentials are never read into the index.

This keeps the index focused on searchable research text and guarantees no secret material is
embedded.

---

## 7. Design decisions, stated plainly

- **Local embeddings, not an API.** No data leaves the machine, no per-call cost, fully
  reproducible — fits the local-spine ethos and a competition corpus you do not want leaving your
  box. The trade-off (slightly lower retrieval quality than a large API embedder) is immaterial
  for a personal corpus.
- **Retrieval-only, not generation.** Every result is a verifiable source chunk. This is the right
  default for research integrity; a generated answer can be added later behind an explicit flag.
- **Flat FAISS, not a vector DB.** Exact search, zero infrastructure, instant at our scale.
- **Inline metadata + embedding cache, not separate services.** Right-sized; no servers to run.
- **SQLite as a derived view, not the source of truth.** The ledgers remain authoritative; the DB
  is rebuildable, so it can never silently disagree with the runs.

---

## 8. Future upgrades (optional, none required now)

- **`--synthesize` flag** on the RAG tool: write a *cited* answer from the retrieved
  chunks (still grounded, but with prose). Adds an API dependency; off by default.
- **Approximate index (HNSW)**: only if the corpus ever exceeds ~100k chunks.
- **Point-in-time discipline** (feature-store *thinking*, not the tool): mandatory **if** we ever
  build the exogenous-feature track, to prevent look-ahead leakage in market/macro features.
- **GraphRAG**: entity-relationship retrieval, only if "how do these concepts connect" questions
  become central.

---

*End of document. Both tools carry an internal version, a changelog, live timestamped console
output, a self-test (`--selftest`), and an auto-written `_xai.txt` companion, consistent with the
rest of the repo.*
