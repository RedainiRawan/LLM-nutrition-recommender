# Iteration 2 — How It Works, What Was Flagged, and How It Was Fixed

This document walks through both pipelines step by step, explains the retrieval bug
your supervisor flagged, how it was fixed, and gives copy-pasteable commands to test
each part individually and see the results (including the logs).

---

## How Iteration 1 works — LLM only

**Entry point:** `recommend_meal_iter1()` in `src/pipeline.py`

1. **Validate input** (`input_validator.validate`) — checks conditions are valid,
   meal type is valid, and there are exactly 20 CGM readings.
2. **Predict glucose** (`glucose_predictor.predict`) — feeds the 20 CGM readings plus
   patient stats (age, weight, smoking years, diabetes duration, gender, BMI) into a
   trained Bidirectional-LSTM model. Outputs predicted glucose at t+30/60/90 min and
   a trend label (`rising` / `falling` / `stable` / `severe_hyperglycemia`).
3. **Build the prompt** (`generation/prompt_builder.build_prompt`) — assembles patient
   data, glucose context, decision priorities, cultural constraints, and output
   format instructions. The guidelines section is empty in this iteration.
4. **Call the LLM** (`generate_meals`) — sends the prompt to GPT, parses back 3
   candidate meals as structured JSON.
5. **Log and return** — writes one record to `logs/iter1_runs.jsonl`.

No retrieval happens here — the LLM answers purely from its own training knowledge.

---

## How Iteration 2 works — LLM + RAG

**Entry point:** `recommend_meal_iter2()` in `src/rag/recommend.py`

Same as Iteration 1, with a retrieval step inserted before the prompt is built so the
LLM gets real clinical guideline excerpts instead of relying on memory.

1. Validate + predict glucose — same as Iteration 1.
2. **Convert to `PatientState`** (`_to_patient_state`) — compresses the full patient
   record into 4 retrieval-relevant fields: `glucose_trend`, `meal_type`,
   `conditions` (mapped to `ckd`/`cvd`/`pregnancy` — hypertension folds into `cvd`),
   `bmi_high` (BMI ≥ 30).
3. **Build a query** (`query_builder.build_query`) — reads `config/signals.yaml` and
   assembles a query string in layers: glucose signals (always active), weight
   signals (if `bmi_high`), clinical-condition signals (if any conditions are
   active). Each layer also unlocks Chroma domains to search.
4. **Embed the query** — turns the query text into a 768-dim vector
   (`BAAI/bge-base-en-v1.5`).
5. **Retrieve candidates from ChromaDB** — domain-quota retrieval (see below).
6. **Rerank** — a cross-encoder (`BAAI/bge-reranker-v2-m3`) scores each candidate
   against the query and picks the top 5.
7. **Safety floor** — checks that every clinically-required domain the patient
   actually has is present in the top 5, and swaps one in if missing.
8. **Format guidelines** and inject them into the same prompt template as
   Iteration 1.
9. **Call the LLM**, log to `logs/iter2_runs.jsonl` (one consolidated record with
   retrieval + generation data), return the result — now including a `retrieval`
   section showing the query, active domains, and chunks used.

---

## What the supervisor flagged

1. Retrieval kept "getting stuck" on `nutrition`-domain chunks — condition-specific
   guidance (hypertension, pregnancy, CKD, obesity) wasn't reliably showing up.
2. The 20 candidates *and* the top-5 should always include those condition chunks
   whenever the patient actually has that condition.
3. `current_glucose` should come from the last CGM reading, not a separate field
   (risk of the two conflicting).
4. `bmi` should be computed from weight/height, not supplied separately (risk of
   input error).

## Root cause

The chunk corpus is heavily imbalanced by domain:

| Domain | Chunks |
|---|---|
| `nutrition` | 235 |
| `glycemic` | 72 |
| `lifestyle_prevention` | 68 |
| `obesity` | 38 |
| `ckd` | 17 |
| `pregnancy` | 12 |
| `cvd` | 9 |
| `hypertension` | 5 |

The old retrieval code (`src/rag/retrieve.py`) ran **one single Chroma search across
every active domain combined**. Since nutrition alone has 235 chunks versus
hypertension's 5, a pooled similarity search statistically returned mostly
nutrition/glycemic chunks — the thin condition domains never got a fair shot, even
though they were technically "allowed" by the domain filter. The follow-up safety
floor only patched this for a single top-priority condition, and never covered
obesity at all.

## The fix

**`src/rag/retrieve.py` — domain-quota retrieval.** Instead of one pooled query,
each condition domain the patient actually has active (`ckd`, `pregnancy`, `cvd`,
`hypertension`, `obesity`) now gets its own separate Chroma query with a reserved
quota (minimum 3 candidates each), fully insulated from the huge nutrition/glycemic
pool. Whatever candidate budget is left over is filled from nutrition/glycemic as
before.

**`src/rag/retrieve.py` — multi-domain safety floor.** Rewritten to guarantee
*every* active condition domain (not just one) ends up in the final top-5, swapping
in the best chunk for each missing domain without evicting a domain that was
already protected. Priority order (used if protection demand ever exceeds `top_k`)
comes from `condition_priority` in `config/signals.yaml`, which was extended to
include `obesity` and `hypertension` explicitly.

**`src/rag/embedder.py` — richer embeddings.** `build_embedding_text()` used to
embed just title + text; now it also includes the chunk's `domain` and all its tags
(`condition_tags`, `nutrition_tags`, `glucose_tags`, `meal_type_tags`,
`fixed_signals`, `variable_signals`). This sharpens how well condition-specific
chunks match condition-specific queries. Required rebuilding the vector store.

**`src/input/patient_profile.py` — computed BMI and current glucose.** Both are now
`@computed_field` properties instead of input fields:
`bmi = weight / (height/100)**2` and `current_glucose = cgm_readings[-1]`. They're
still readable exactly as before (`patient.bmi`, included in `model_dump()`) — just
no longer settable, so they can't drift out of sync with the underlying data.

**`scripts/run_retrieve_only.py`, `scripts/demo_rag.py`, `scripts/test_vector_store.py`
— test/demo scripts updated to actually exercise the fix.** `run_retrieve_only.py`
and `demo_rag.py` were manually re-implementing the *old* retrieval steps
(`vs_query()` with a single pooled domain filter, then a separate `rerank()` call)
instead of calling the production `retrieve()` orchestrator — so running them
showed the exact bug that was supposedly fixed (all-nutrition top-5). Both now call
`retrieve()` directly, same as `recommend_meal_iter2()` does. Also fixed a
pre-existing Windows console-encoding crash in `test_vector_store.py` and
`run_retrieve_only.py` (`UnicodeEncodeError` on `✓`/`→` under a non-UTF-8 codepage)
by forcing UTF-8 stdout — unrelated to the retrieval bug, but it made the
verification commands below fail before this fix.

Full write-up of every file changed is in [`docs/changes.md`](changes.md).

---

## Testing each part individually

Run everything from `nutrition-recommender/` with the venv activated.

### 1. Unit tests — BMI/current_glucose computation, input validation, prompt building

```powershell
pytest tests/test_input_validator.py tests/test_prompt_builder.py -v
```
Confirms `patient.bmi` matches `weight/(height/100)²`, `patient.current_glucose`
equals `cgm_readings[-1]`, and the prompt reflects them correctly.

### 2. Vector store — inspect what's actually indexed (no model download)

```powershell
python scripts/test_vector_store.py --level 1
```
Prints the domain breakdown (should show `nutrition=235, ckd=17, hypertension=5, ...`)
and a sample chunk per domain, confirming the rebuilt index is in place.

### 3. Domain-quota retrieval + safety floor — the core fix

```powershell
python scripts/test_vector_store.py --level 2
```
Runs a fixed CKD + high-BMI test patient through full retrieval and prints checks:
rerank scores descending, a CKD chunk present in the top-k (safety floor), no
out-of-domain chunks. Look for `[OK] Level 2 passed`.

```powershell
python scripts/test_vector_store.py --level 3
```
Shows that rotating `call_index` changes which chunks are retrieved (signal
rotation), while `call_index=2` run twice is deterministic.

### 4. Retrieval only, for a specific patient — no LLM call, no API cost

```powershell
python scripts/run_retrieve_only.py
```
Walks through validate → glucose prediction → query build → domain-quota retrieval
+ rerank → formatted guideline strings for the built-in sample patient (hypertension).
Prints the top-5 domain counts so you can see, e.g., both `cvd` and `hypertension`
present for a hypertension patient. Good for checking which domains and chunks a
*specific* patient profile retrieves — edit the `patient = PatientProfile(...)`
block at the top of the script to try other conditions (e.g.
`conditions=["pregnancy"]` or `conditions=["chronic_kidney_disease"]`).

### 5. Rebuild the vector store (only needed after chunk data or embedder changes)

```powershell
python scripts/build_index.py
```
Re-embeds all 456 chunks with the current `build_embedding_text()` logic and
rewrites `data/vector_store/`. Required once per machine after cloning/pulling,
since the built store is gitignored.

---

## Testing Iteration 2 end-to-end and viewing the logs

### Run the full pipeline (recommended starting point)

```powershell
python scripts/smoke_recommend.py
```
Runs the complete Iteration 2 pipeline for a built-in CKD patient: retrieve → format
guidelines → build prompt → call GPT → parse 3 meals. Prints a summary to stdout and
appends one consolidated record to `logs/iter2_runs.jsonl`.

### Run the full step-by-step demo (best for seeing every intermediate result)

```powershell
python scripts/demo_rag.py
```
Prints the query text, the embedding vector, the domain-quota retrieval + rerank
result (top-5 domain counts), the formatted guideline strings, the first 50 lines
of the prompt, and the final 3 meals. Note this calls the LLM (real API cost).

### Run with a custom patient

```powershell
python scripts/run_recommend_iter2.py --patient path\to\patient.json
```
Use `data/sample_patient.json` as a template — see
[`docs/data_schemas.md`](data_schemas.md) for the field rules (note `bmi` and
`current_glucose` are not input fields anymore).

### View the logs

```powershell
# Latest record from each log file (iter1 and iter2)
python scripts/view_logs.py

# All iter2 records, formatted with query text, active domains, retrieved
# chunks + rerank scores, prompt preview, and the 3 generated meals
python scripts/view_logs.py --iter 2

# Side-by-side nutrition comparison between iter1 (no guidelines) and iter2
# (with RAG guidelines) — useful for seeing the retrieval fix's actual effect
# on meal recommendations (e.g. lower protein/sodium when CKD guidance is used)
python scripts/view_logs.py --compare
```

To inspect a raw log record directly:

```powershell
Get-Content logs\iter2_runs.jsonl | Select-Object -Last 1 | ConvertFrom-Json | ConvertTo-Json -Depth 10
```

Look for the `retrieval` section in the JSON output (or the `active_domains` /
`retrieved` fields via `view_logs.py`) — for a patient with an active condition,
the corresponding domain (`ckd`, `pregnancy`, `cvd`, `hypertension`, or `obesity`)
should now consistently appear among the retrieved chunks, which is the behavior
the supervisor's feedback was asking for.
