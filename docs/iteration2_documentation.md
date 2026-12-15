# Iteration 2 — Full Pipeline Documentation

**What this iteration adds:** Retrieval-Augmented Generation (RAG).
The LLM no longer works from its training knowledge alone — it receives
real, attributed clinical guidelines retrieved from the vector store and
injected into the prompt.

---

## Pipeline Overview

```
PatientProfile (full clinical data)
        │
        ▼
   input_validator.validate()          ← checks conditions, meal type, CGM length
        │
        ▼
   glucose_predictor.predict()         ← Bidirectional-LSTM → trend (rising/stable/falling/severe)
        │
        ▼
   _to_patient_state()                 ← converts PatientProfile → PatientState (compact retrieval view)
        │
        ▼
┌────────────────── RETRIEVAL ──────────────────────────────┐
│  query_builder.build_query()                              │
│     reads signals.yaml → builds QuerySpec                 │
│     (query_text, active_domains, signals_used)            │
│          │                                                │
│  embed_query()                                            │
│     BGE-base-en-v1.5 → 768-dim vector                    │
│          │                                                │
│  vector_store.query()  (domain-quota retrieval)            │
│     each specific domain queried separately with its own   │
│     reserved slice; general domains fill the remainder     │
│     returns 20 candidate chunks                           │
│          │                                                │
│  Reranker.rerank()                                        │
│     cross-encoder scores each (query, chunk) pair         │
│     returns top-5 by score                               │
│          │                                                │
│  safety floor                                             │
│     guarantees ≥1 chunk from EVERY active condition domain │
└───────────────────────────────────────────────────────────┘
        │
        ▼
   format_guidelines()                 ← chunks → attributed strings "[ADA — Rec 10.5] text…"
        │
        ▼
   build_prompt()                      ← SAME template as iter1, guidelines slot now filled
        │
        ▼
   generate_meals()                    ← OpenAI API → 3 candidate Meal objects
        │
        ▼
   _log_run()                          ← consolidated record → logs/iter2_runs.jsonl
        │
        ▼
   dict with: candidates, glucose_context, retrieval, metadata
```

---

## File-by-File Reference

---

### `config/signals.yaml`

**What it does:** Encodes the 3-layer signal taxonomy as configuration.
No signal logic is hard-coded in Python — everything lives here.

**Structure:**
```
base_query          → template string with {meal_type} placeholder
layer_domains       → maps each layer to the Chroma domains it unlocks
condition_priority  → order in which clinical conditions take precedence
glucose_cases       → fixed + variable signals per glucose trend
weight_case         → fixed + variable signals when bmi_high=True
override_cases      → fixed + variable signals per clinical condition
```

**The 3 layers:**

| Layer | Trigger | Domains unlocked |
|---|---|---|
| 1 — glucose | always active | nutrition, glycemic |
| 2 — weight | bmi_high = True | obesity |
| 3 — clinical | per condition | ckd / cvd + hypertension / pregnancy |

**Variable signals** rotate by `call_index` (round-robin) so different
chunks surface across consecutive meals in the same session. This is what
prevents the system from returning the same 5 chunks every time.

---

### `src/rag/models.py`

**What it does:** Defines the three Pydantic models used throughout the
retrieval pipeline.

**`PatientState`**
A compact, retrieval-focused view of the patient. Derived from
`PatientProfile` + `GlucosePrediction` inside `recommend.py`.

| Field | Type | Description |
|---|---|---|
| `glucose_trend` | str | rising / falling / stable / severe_hyperglycemia |
| `meal_type` | str | breakfast / lunch / dinner / snack |
| `conditions` | list[str] | subset of {ckd, cvd, pregnancy} |
| `bmi_high` | bool | True when BMI ≥ 30 |

**`QuerySpec`**
Output of `query_builder.build_query()`. Carries everything needed for
retrieval and logging.

| Field | Description |
|---|---|
| `query_text` | the full comma-joined query string sent to the embedder |
| `active_domains` | sorted list of Chroma domains to hard-filter on |
| `condition_priority` | active conditions in priority order (ckd → pregnancy → cvd) |
| `signals_used` | {layer: variable_signal} dict for reproducibility logging |

**`RetrievedChunk`**
One chunk returned from the vector store and scored by the reranker.

| Field | Description |
|---|---|
| `chunk_id` | unique ID, e.g. `ADA2026_CKD_0005` |
| `text` | raw guideline text |
| `domain` | e.g. `ckd`, `nutrition`, `glycemic` |
| `distance` | cosine distance from Chroma (lower = more similar) |
| `rerank_score` | cross-encoder score (higher = more relevant); None before reranking |
| `metadata` | full Chroma metadata dict (organization, document_title, recommendation_id, grade, …) |

---

### `src/rag/query_builder.py`

**What it does:** Translates a `PatientState` into a `QuerySpec` by
reading `signals.yaml` and applying the 3-layer signal logic.

**Key function:**
```python
build_query(state: PatientState, call_index: int = 0) -> QuerySpec
```

**How it works step by step:**

1. **Base query** — `"Type 2 diabetes {meal_type} meal guidance"` with
   meal type filled in. Domains start as `[nutrition, glycemic]` (always active).

2. **Layer 1 — glucose** — looks up `glucose_cases[state.glucose_trend]`.
   Appends all `fixed` signals + one `variable` signal chosen by
   `call_index % len(variable)`.

3. **Layer 2 — weight** — only if `state.bmi_high`. Adds `[obesity]`
   domain and appends weight signals.

4. **Layer 3 — conditions** — for each condition in priority order
   (`ckd → pregnancy → cvd`), adds that condition's domains and signals.

5. Returns `QuerySpec` with `query_text = ", ".join(all_parts)` and
   `active_domains = sorted(unique domains)`.

**Example output for a CKD + obese + rising glucose patient:**
```
query_text     : "Type 2 diabetes lunch meal guidance, postprandial glucose
                  control, avoid glucose spikes, lower glycemic impact,
                  calorie control, satiety support, renal-safe nutrition,
                  sodium control"
active_domains : ['ckd', 'glycemic', 'nutrition', 'obesity']
signals_used   : {'glucose': 'lower glycemic impact',
                  'weight':  'satiety support',
                  'ckd':     'sodium control'}
```

---

### `src/rag/embed_query.py`

**What it does:** Converts the query text into a 768-dimensional vector
using the BGE embedding model.

**Key function:**
```python
embed_query(query_text: str, embedder: Embedder) -> list[float]
```

**BGE instruction prepend:** BGE-base requires a specific instruction
prefix on the **query side only** — passages are embedded without it.
```
"Represent this sentence for searching relevant passages: <query_text>"
```
This is defined as `BGE_QUERY_INSTRUCTION` in `src/rag/embedder.py`.

The output is a cosine-normalized 768-dim vector (L2 norm = 1.0).

---

### `src/rag/vector_store.py`

**What it does:** Manages the ChromaDB persistent collection.
Provides two operations: build the index (offline, done once) and query it (online, every retrieval).

**`build_index(chunks, embedder, persist_dir, collection_name)`**
One-time indexing. Embeds all chunks with BGE and upserts them into
Chroma with cosine distance. Used by `scripts/index_guidelines.py`.

**`get_collection(persist_dir, collection_name)`**
Loads the existing Chroma collection from disk. Called once at startup
and passed around as `collection`.

**`query(collection, query_vector, active_domains, n_results=20)`**
The retrieval call. The critical parameter is the **hard domain filter**:
```python
where={"domain": {"$in": active_domains}}
```
This means Chroma will only consider chunks whose `domain` field is in
the active set — chunks from other domains cannot appear in the results,
regardless of how similar they are. This is the enforcement of the
3-layer signal policy.

Returns a list of `RetrievedChunk` objects, unsorted (Chroma returns
them by cosine distance, closest first).

**Vector store on disk (`data/vector_store/`):**
- `chroma.sqlite3` — 7.7 MB, 456 chunks
- Embedding dim: 768 (BAAI/bge-base-en-v1.5)
- Distance metric: cosine

**Domain breakdown in the store:**

| Domain | Chunks | Active when |
|---|---|---|
| nutrition | 235 | always |
| glycemic | 72 | always |
| lifestyle_prevention | 68 | never — not in any layer |
| obesity | 38 | bmi_high = True |
| ckd | 17 | condition = ckd |
| pregnancy | 12 | condition = pregnancy |
| cvd | 9 | condition = cvd or hypertension |
| hypertension | 5 | condition = cvd or hypertension |

---

### `src/rag/reranker.py`

**What it does:** Re-orders the 20 Chroma candidates by relevance using
a cross-encoder model and returns the top-k.

**Class:**
```python
class Reranker:
    def __init__(self, model_name="BAAI/bge-reranker-v2-m3")
    def rerank(query_text, candidates, top_k=5) -> list[RetrievedChunk]
```

**Why reranking matters:**
Chroma's vector search finds chunks whose *embedding* is close to the
query embedding. But embeddings are compressed representations — two
chunks may have similar embeddings but one may be far more relevant to
the actual query phrasing. The cross-encoder reads both the query and
the chunk text together (not as separate vectors) and scores their
relevance as a unit. This is slower but much more accurate.

**How it works:**
1. Calls `model.predict([(query, chunk.text) for chunk in candidates])`
   — one forward pass per (query, chunk) pair.
2. Writes the score back into `chunk.rerank_score`.
3. Sorts descending by score and returns the top `top_k`.

Rerank scores are roughly in (-∞, +∞) with positive values meaning
the chunk is relevant to the query.

---

### `src/rag/retrieve.py`

**What it does:** The retrieval orchestrator. Runs domain-quota retrieval,
reranks, applies the clinical safety floor across every active condition
domain, and optionally logs the result.

**Key function:**
```python
retrieve(state, collection, embedder, reranker,
         call_index=0, n_candidates=20, top_k=5,
         safety_floor=True, specific_domain_floor=3, log=True,
         log_path="logs/iter2_runs.jsonl") -> list[RetrievedChunk]
```

**Flow:**
```
build_query → embed_query → domain-quota vs_query (20 candidates) → reranker (top-5)
                                                                          │
                                                  clinical safety floor check
                                                  (every active specific domain)
                                                                          │
                                                          optional log → return
```

**Domain-quota retrieval:** Instead of one pooled Chroma query across every
active domain, each active domain outside the always-on general layer
(`nutrition`, `glycemic`) — i.e. `ckd`, `pregnancy`, `cvd`, `hypertension`,
`obesity` — is queried separately with its own reserved slice
(`min(specific_domain_floor, n_candidates // (n_specific_domains + 1))`).
This prevents a thin domain like `hypertension` (5 chunks) from being
crowded out of the 20-candidate pool by a much larger one like `nutrition`
(235 chunks) in the same ANN search. Remaining budget fills from the
general domains as before.

**Clinical safety floor:**
After reranking, for **every** active specific domain (not just the single
highest-priority condition), the system checks whether it's represented in
the top-5. If not, it swaps in the best available candidate from that
domain, replacing the worst-scoring slot that isn't already protecting a
different domain's guarantee (so satisfying one condition's floor can't
accidentally evict another's). This guarantees the LLM always sees
renal/pregnancy/CVD/hypertension/obesity guidance for every condition the
patient actually has — even if glycemic chunks dominated the similarity
scores. Priority order (used when protection demand exceeds `top_k`) comes
from `condition_priority` in `config/signals.yaml`.

**`log` parameter:**
- `log=True` (default) — writes a standalone retrieval record to the
  JSONL log. Used when calling `retrieve()` directly (e.g. from the
  smoke test).
- `log=False` — skips the retrieval log. Used when called from
  `recommend_meal_iter2()`, which writes its own consolidated record
  containing both retrieval and generation data.

---

### `src/rag/prompt_builder.py`

**What it does:** Converts `RetrievedChunk` objects into attributed
guideline strings ready to be injected into the prompt.

**Key function:**
```python
format_guidelines(chunks: list[RetrievedChunk]) -> list[str]
```

**Output format per chunk:**
- If the chunk has a `recommendation_id`:
  `"[ADA — Standards of Care 2026 — Rec 10.5, Grade B] <chunk text>"`
- If it is prose (no recommendation_id):
  `"[ADA — Standards of Care 2026 — Management of CKD] <chunk text>"`

The attribution tells the LLM where the guideline comes from and what
evidence grade it carries. It also makes the evaluation logs auditable —
you can trace every LLM decision back to a specific guideline.

---

### `src/rag/recommend.py`

**What it does:** The top-level Iteration 2 orchestrator. Combines the
full patient pipeline (validation → glucose → retrieval) with generation,
and writes one consolidated log record per call.

**Key function:**
```python
recommend_meal_iter2(patient, collection, embedder, reranker,
                     call_index=0, top_k=5,
                     log_path="logs/iter2_runs.jsonl") -> dict
```

**`_to_patient_state(patient, glucose_pred)`**
Internal helper that converts the full `PatientProfile` into the compact
`PatientState` needed for retrieval:

| PatientProfile condition | PatientState condition |
|---|---|
| `chronic_kidney_disease` | `ckd` |
| `cardiovascular_disease` | `cvd` |
| `hypertension` | `cvd` (folds in — same domain) |
| `pregnancy` | `pregnancy` |
| `obesity` | *(not a condition — handled via bmi_high = BMI ≥ 30)* |

**Return value** is a dict with:
```
iteration         "2_llm_rag"
run_id            UUID for this specific call
patient_id        from PatientProfile
requested_meal_type
candidates        list of 3 Meal dicts (meal_id A/B/C, full nutrition)
glucose_context   current + t+30/60/90 predictions + trend
retrieval         query_text, active_domains, signals_used, chunk list
metadata          model, latency_ms, tokens_total
```

**What is logged to `logs/iter2_runs.jsonl`:**
One JSON line per call containing: timestamp, run_id, call_index,
patient_id, patient_state, glucose_prediction, query_text,
active_domains, signals_used, retrieved chunks (with rerank scores),
full prompt text, raw LLM output, parsed meals, latency, token counts.

---

### `src/pipeline.py`

**What it does:** The single entry point for the whole system.
Exposes both iterations under one import path.

```python
from src.pipeline import recommend_meal_iter1   # LLM only
from src.pipeline import recommend_meal_iter2   # LLM + RAG
```

`recommend_meal_iter1` is implemented directly here.
`recommend_meal_iter2` is imported from `src.rag.recommend` and
re-exported so callers don't need to know the internal module structure.

---

## Script Reference

---

### `scripts/test_vector_store.py`

Tests the vector store at three levels without needing to run the full pipeline.

```
python scripts/test_vector_store.py --level 1   # Chroma inspection, no model needed
python scripts/test_vector_store.py --level 2   # full embed → filter → rerank
python scripts/test_vector_store.py             # all three levels
```

**Level 1** — Inspects Chroma directly: chunk count, embedding dimension,
domain breakdown, one sample chunk per domain. Runs instantly with no ML model.

**Level 2** — Downloads BGE embedder and reranker on first run, then
runs a full retrieval for a test patient (CKD + obese + rising glucose)
and checks: domains match expectation, CKD safety floor present, rerank
scores descending.

**Level 3** — Calls the same state with `call_index` 0, 1, 2 and shows
that the retrieved chunk IDs change as variable signals rotate.

---

### `scripts/smoke_retrieve.py`

Minimal end-to-end retrieval test. Loads live models and vector store,
runs one retrieval call, prints results.

```
python scripts/smoke_retrieve.py
```

---

### `scripts/smoke_recommend.py`

Minimal end-to-end recommendation test. Runs the full iter2 pipeline
(retrieval → prompt → LLM) and prints the result summary.
Appends one record to `logs/iter2_runs.jsonl`.

```
python scripts/smoke_recommend.py
```

---

### `scripts/demo_rag.py`

Step-by-step walkthrough of the entire RAG pipeline, printing the
intermediate result at every stage. Use this to understand or debug
what happens between patient input and LLM output.

```
python scripts/demo_rag.py
```

Stages printed: query text, embedding (first 8 values + norm), 20
Chroma candidates, top-5 after reranking, formatted guideline strings,
first 50 lines of the prompt, LLM response with nutrition totals.

---

### `scripts/view_logs.py`

Reads and displays the JSONL log files in human-readable format.

```
python scripts/view_logs.py              # latest record from each file
python scripts/view_logs.py --iter 1    # all iter1 records
python scripts/view_logs.py --iter 2    # all iter2 records
python scripts/view_logs.py --compare   # side-by-side nutrition comparison
```

---

## Log Files

| File | Written by | Content |
|---|---|---|
| `logs/iter1_runs.jsonl` | `src/logging_utils.py` | patient input, glucose prediction, full prompt (no guidelines), raw LLM output, 3 parsed meals, tokens, latency |
| `logs/iter2_runs.jsonl` | `src/rag/recommend._log_run()` | everything in iter1 + query text, active domains, signals used, 5 retrieved chunks with rerank scores, run_id |

Both files are append-only JSONL — one JSON object per line, one line
per `recommend_meal_iter*()` call. They are the primary data source for
the Component 7 evaluation.

---

## Condition Mapping Reference

```
PatientProfile.conditions     →    PatientState.conditions    →    Chroma domains
──────────────────────────────────────────────────────────────────────────────────
chronic_kidney_disease        →    ckd                        →    [ckd]
cardiovascular_disease        →    cvd                        →    [cvd, hypertension]
hypertension                  →    cvd  (folds in)            →    [cvd, hypertension]
pregnancy                     →    pregnancy                  →    [pregnancy]
obesity                       →    (not used)  bmi_high=True  →    [obesity]
```

---

## What Comes Next (Component 7)

With both arms implemented:

- **Iter1** — `recommend_meal_iter1(patient)` → LLM only, guidelines=[]
- **Iter2** — `recommend_meal_iter2(patient, col, emb, rer)` → LLM + RAG

Component 7 will run both on a fixed test set of patient states, then
score each output on:
1. Retrieval relevance — are the retrieved chunks actually relevant?
2. Guideline adherence — does the meal respect the retrieved constraints?
3. Nutritional validity — does the meal pass the nutrient limit checks?

All data needed for this evaluation is already being logged.
