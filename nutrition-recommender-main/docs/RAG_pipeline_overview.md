# RAG Pipeline Overview

Iteration 2 adds a Retrieval-Augmented Generation (RAG) layer between the patient input and the LLM call. Instead of relying on GPT's training knowledge alone, the system retrieves relevant clinical guideline chunks from a pre-built vector store and injects them into the prompt. This document explains how the vector store was built and how retrieval works at every step, using patient P001 as a concrete example throughout.

---
# How to run it 

1. Install dependencies

pip install -r requirements.txt

2. Build the vector store from the chunks
This is the one step that doesn't exist in iteration 1. It reads data/chunks/, downloads BAAI/bge-base-en-v1.5 on first run (~440 MB), embeds all 456 chunks, and writes data/vector_store/chroma.sqlite3.


python scripts/build_index.py
Expected output:


INFO build_index: Loaded 456 chunks
INFO build_index: By domain: {'pregnancy': 12, 'glycemic': 72, 'nutrition': 235, ...}
INFO build_index: Indexed 456 chunks in 38.2s -> collection 'guidelines'

3. Verify the vector store (optional, no LLM call)

python scripts/test_vector_store.py --level 1


4. Run iteration 2

python scripts/run_recommend_iter2.py
On first run this also downloads BAAI/bge-reranker-v2-m3 (~570 MB). After that everything runs from local cache.
## Components

| Component | Model / Technology | Purpose |
|---|---|---|
| Embedder | `BAAI/bge-base-en-v1.5` | Converts query text and guideline chunks to 768-dim vectors |
| Reranker | `BAAI/bge-reranker-v2-m3` | Cross-encoder that re-scores the 20 Chroma candidates to find the top-5 most relevant |
| Vector store | **ChromaDB** (persistent, cosine distance) | Stores all 456 guideline chunks as vectors; supports hard domain filtering |
| Collection name | `guidelines` | The single Chroma collection used at runtime |
| Location on disk | `data/vector_store/chroma.sqlite3` | Gitignored — must be built locally on every machine (see below) |

---

## Part 1 — Building the Vector Store

`data/vector_store/` is gitignored — the built index is **not** committed to the
repository, so `python scripts/build_index.py` must be run once per machine after
cloning or pulling, and again after any change to `data/chunks/*.jsonl` or to
`build_embedding_text()` in `src/rag/embedder.py`.

### Source: JSONL chunk files

Clinical guideline PDFs (ADA Standards of Care 2026, etc.) were chunked and saved to:

```
data/chunks/ALL_T2DM_Nutrition_RAG_chunks_MERGED_FINAL.jsonl
```

Each line is one chunk. A real example from the file:

```json
{
  "chunk_id": "ADA2026_PREG_0001",
  "text": "The prevalence of diabetes in pregnancy has been increasing in the U.S. in parallel with the worldwide epidemic of obesity...",
  "document_title": "Management of Diabetes in Pregnancy: Standards of Care in Diabetes—2026",
  "organization": "ADA",
  "year": 2026,
  "section_title": "Diabetes in Pregnancy",
  "recommendation_id": null,
  "domain": "pregnancy",
  "chunk_type": "prose"
}
```

The `domain` field is the most important — it controls which patient profiles can retrieve each chunk.

### Build process — `scripts/build_index.py`

```
data/chunks/*.jsonl
        │
        ▼  chunk_loader.load_chunks()
456 chunk dicts validated (chunk_id, text, domain, chunk_type required)
        │
        ▼  Embedder("BAAI/bge-base-en-v1.5")
           For each chunk: domain + condition/nutrition/glucose/meal-type tags +
           fixed/variable signals, then title + section heading, prepended to text,
           then encoded as a 768-dim cosine-normalized vector (batch size 64)
        │
        ▼  ChromaDB PersistentClient
           Each chunk upserted with:
             - id       : chunk_id
             - embedding: 768-dim float vector
             - document : chunk text
             - metadata : all fields (domain, organization, rec_id, grade, …)
           Distance metric: cosine
        │
        ▼  data/vector_store/chroma.sqlite3
           collection "guidelines", 456 chunks
```

### Domain breakdown in the store

| Domain | Chunks | Activated by |
|---|---|---|
| `nutrition` | 235 | Always (Layer 1) |
| `glycemic` | 72 | Always (Layer 1) |
| `lifestyle_prevention` | 68 | Never — not wired to any signal layer |
| `obesity` | 38 | BMI ≥ 30 (Layer 2) |
| `ckd` | 17 | condition = `chronic_kidney_disease` (Layer 3) |
| `pregnancy` | 12 | condition = `pregnancy` (Layer 3) |
| `cvd` | 9 | condition = `cardiovascular_disease` or `hypertension` (Layer 3) |
| `hypertension` | 5 | condition = `cardiovascular_disease` or `hypertension` (Layer 3) |

---

## Part 2 — Retrieval at Runtime

Every time `recommend_meal_iter2()` is called, the retrieval pipeline runs through 7 steps. The example below uses **P001**: age 52, male, hypertension, glucose 145 mg/dL, BMI 29.4, lunch.

### Step 1 — PatientProfile → PatientState

**File:** `src/rag/recommend.py` — `_to_patient_state()`

The full patient record is compressed into 4 fields that drive retrieval:

```
PatientProfile (full)                   PatientState (retrieval view)
──────────────────────────────────────────────────────────────────────
LSTM glucose trend from CGM readings  → glucose_trend = "stable"
requested_meal_type = "lunch"         → meal_type     = "lunch"
conditions = ["hypertension"]         → conditions    = ["cvd"]   ← maps via _COND_MAP
bmi = 29.4  (<30)                     → bmi_high      = False
```

The condition mapping (`_COND_MAP`) collapses `hypertension` into `cvd` because both conditions share the same guideline domains (`cvd` and `hypertension`) in the vector store.

---

### Step 2 — Build the Retrieval Query

**File:** `src/rag/query_builder.py` — `build_query()`  
**Config:** `config/signals.yaml`

The query is assembled by applying 3 signal layers in order. Each layer adds text signals to the query string and unlocks additional Chroma domains.

#### Layer 1 — Glucose (always active)

```
glucose_trend = "stable"
  fixed signals  : "glycemic stability", "balanced macronutrients"
  variable signal: "higher fiber"    ← call_index=0 selects index 0 from the variable list
  domains added  : [nutrition, glycemic]
```

#### Layer 2 — Weight (skipped for P001)

```
bmi_high = False  →  Layer 2 does not fire
```

If `bmi_high` were True, domains `[obesity]` and signals `["calorie control", "satiety support"]` would be added.

#### Layer 3 — Clinical condition (cvd active)

```
conditions = ["cvd"]
  fixed signals  : "sodium reduction"
  variable signal: "heart-healthy fat quality"   ← call_index=0
  domains added  : [cvd, hypertension]
```

**Variable signal rotation:** The `variable_signal` chosen from each layer rotates by `call_index % len(options)`. At `call_index=1` the glucose signal becomes `"healthy eating patterns"` and at `call_index=2` it becomes `"sustained satiety"`. This prevents the same 5 chunks from being retrieved on every call.

#### Final QuerySpec for P001

```
query_text     : "Type 2 diabetes lunch meal guidance, glycemic stability,
                  balanced macronutrients, higher fiber, sodium reduction,
                  heart-healthy fat quality"

active_domains : ["cvd", "glycemic", "hypertension", "nutrition"]

signals_used   : {
                   "glucose": "higher fiber",
                   "cvd":     "heart-healthy fat quality"
                 }
```

---

### Step 3 — Embed the Query

**File:** `src/rag/embed_query.py`  
**Model:** `BAAI/bge-base-en-v1.5`

BGE requires a fixed instruction prefix on query text (not on passages):

```
input : "Represent this sentence for searching relevant passages:
          Type 2 diabetes lunch meal guidance, glycemic stability, ..."
                    │
                    ▼
         BAAI/bge-base-en-v1.5
                    │
                    ▼
output: [0.0312, -0.0187, 0.0445, ..., 0.0219]   ← 768 floats, L2 norm = 1.0
```

The same model (without the instruction prefix) was used to embed all 456 chunks when the index was built. Both the query vector and the chunk vectors live in the same 768-dim space, so cosine similarity between them is meaningful.

---

### Step 4 — Chroma Search with Domain-Quota Retrieval

**File:** `src/rag/retrieve.py` (orchestration), `src/rag/vector_store.py` — `query()`  
**Store:** ChromaDB, collection `guidelines`, `data/vector_store/chroma.sqlite3`

A single pooled query across all active domains used to let the huge `nutrition` (235
chunks) and `glycemic` (72 chunks) domains crowd out thin clinical domains like
`hypertension` (5 chunks) before reranking even ran. To prevent that, each domain
outside the always-on general layer (`nutrition`, `glycemic`) is queried **separately**
with its own reserved slice, so a small domain can never be outweighed by a large one
in the same ANN search:

```python
# specific domains — one call each, own reserved quota
vs_query(collection, vec, ["cvd"], n_results=3)
vs_query(collection, vec, ["hypertension"], n_results=3)
# general domains — fill whatever budget remains
vs_query(collection, vec, ["nutrition", "glycemic"], n_results=14)
```

For P001 (conditions → `cvd`, `hypertension`; general → `nutrition`, `glycemic`), this
guarantees ≥3 `cvd` and ≥3 `hypertension` candidates make it into the 20-item pool,
regardless of how the much larger nutrition/glycemic domains score by cosine distance.

---

### Step 5 — Rerank with Cross-Encoder

**File:** `src/rag/reranker.py` — `Reranker.rerank()`  
**Model:** `BAAI/bge-reranker-v2-m3`

The embedder encodes query and chunks independently into vectors — it cannot reason about their relationship. The cross-encoder fixes this by reading both texts together in one forward pass:

```
input pairs (20 total):
  ("Type 2 diabetes lunch ... sodium reduction", chunk_1_text)  → score: +7.2
  ("Type 2 diabetes lunch ... sodium reduction", chunk_2_text)  → score: +4.8
  ("Type 2 diabetes lunch ... sodium reduction", chunk_3_text)  → score: +2.1
  ...
  ("Type 2 diabetes lunch ... sodium reduction", chunk_20_text) → score: -1.4

sorted descending → top-5 returned
```

Scores are in (−∞, +∞). Positive means the chunk is relevant to the query; negative means it is not. The reranker is more accurate than cosine distance but slower — which is why Chroma narrows the field to 20 first.

---

### Step 6 — Clinical Safety Floor

**File:** `src/rag/retrieve.py`

After reranking, the code checks — for **every** active specific domain, not just the
single highest-priority one — whether it's represented in the top-5:

```
For P001 — active specific domains: "cvd", "hypertension"

For each domain, in config/signals.yaml's condition_priority order (ckd, pregnancy,
cvd, hypertension, obesity):
  Is there a chunk with this domain in the top-5?
    YES → nothing changes, this domain's slot is now protected
    NO  → swap the best available chunk for this domain into the worst-scoring
          slot that isn't already protecting a different domain
```

This guarantees the LLM sees guidance for every condition the patient actually has
(hypertension, pregnancy, CKD, obesity) — not just one — even if general glycemic
chunks happened to score higher. Protecting already-satisfied domains before swapping
in the next one prevents a later swap from evicting an earlier guarantee.

---

### Step 7 — Format for the Prompt

**File:** `src/rag/prompt_builder.py` — `format_guidelines()`  
**Injected into:** `src/generation/prompt_builder.py`, section `## Relevant Clinical Guidelines`

Each of the 5 chunks is formatted as an attributed string:

```
If the chunk has a recommendation_id:
  "[ADA — Standards of Care 2026 — Rec 9.3, Grade A] Reduce sodium intake
   to <2,300 mg/day for individuals with hypertension and T2DM..."

If the chunk is prose (no recommendation_id):
  "[ADA — Standards of Care 2026 — Dietary Patterns and Sodium] Emphasis
   on non-starchy vegetables, whole grains, lean proteins..."
```

These 5 strings are injected into the `## Relevant Clinical Guidelines` section of the prompt. The LLM reads them alongside the patient data and is expected to reference them in the `explanation` field of each meal.

---

## Complete Flow for P001

```
PatientProfile
  patient_id = P001
  conditions = ["hypertension"]
  glucose    = 145 mg/dL
  bmi        = 29.4
  meal_type  = "lunch"
        │
        ▼  validate + LSTM prediction
glucose_trend = "stable"
        │
        ▼  _to_patient_state()
PatientState: trend=stable, meal_type=lunch, conditions=[cvd], bmi_high=False
        │
        ▼  build_query()  [signals.yaml — 3 layers]
query_text     = "Type 2 diabetes lunch meal guidance, glycemic stability,
                  balanced macronutrients, higher fiber, sodium reduction,
                  heart-healthy fat quality"
active_domains = [cvd, glycemic, hypertension, nutrition]
        │
        ▼  BAAI/bge-base-en-v1.5
768-dim cosine-normalized query vector
        │
        ▼  ChromaDB  —  collection "guidelines"
           domain-quota retrieval: cvd + hypertension each get a reserved slice,
           nutrition + glycemic fill the remaining budget → 20 candidates
        │
        ▼  BAAI/bge-reranker-v2-m3  (cross-encoder)
20 candidates  →  top-5 by relevance score
        │
        ▼  Safety floor
guarantee ≥1 chunk per active specific domain (cvd, hypertension) in top-5
        │
        ▼  format_guidelines()
5 attributed strings  →  ## Relevant Clinical Guidelines in the prompt
        │
        ▼  GPT  (same prompt template as Iteration 1)
3 meal candidates whose explanations cite the retrieved guidelines
```

---

## Key Design Decisions

**Why BGE-base-en-v1.5 for embedding?**
BGE (BAAI General Embedding) models are trained specifically for retrieval tasks and consistently outperform general-purpose models like `all-MiniLM-L6-v2` on medical and scientific text. The 768-dim size balances accuracy against index size and query latency.

**Why a cross-encoder reranker after Chroma?**
Cosine similarity in embedding space is fast but lossy — two chunks with similar embeddings may differ greatly in actual relevance to the query. The cross-encoder reads both texts jointly and is far more accurate, but too slow to score all 456 chunks. The two-stage design (Chroma filters to 20 → cross-encoder scores 20) gives the accuracy of a cross-encoder at practical latency.

**Why hard domain filtering instead of searching all chunks?**
A CKD patient must see renal guidance; a pregnancy patient must see maternal guidance. Without domain filtering, high-volume domains (nutrition: 235 chunks) would crowd out low-volume clinical domains (cvd: 9 chunks, pregnancy: 12 chunks) in every retrieval.

**Why does each specific domain get its own reserved query instead of one combined domain filter?**
A combined `WHERE domain IN [...]` filter across all active domains was tried first and wasn't enough — nutrition/glycemic still statistically dominated the single ANN search purely on chunk volume, so thin domains like `hypertension` (5 chunks) could still be starved out of the 20-candidate pool despite being an "allowed" domain. Querying each specific domain separately with its own reserved slice, then filling the remainder from the general domains, is what actually guarantees representation — see `docs/changes.md` for the fix.

**Why variable signals that rotate?**
Using only fixed signals would return nearly identical chunks on every call. The variable signals (one per layer, rotated by `call_index`) change the query text just enough to surface different chunks across the three meals generated in one session, producing more diverse meal candidates.
