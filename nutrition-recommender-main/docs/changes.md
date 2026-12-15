# Changes Log

## Retrieval Domain-Mixing Fix + Computed BMI / Current Glucose

Addressed supervisor feedback that retrieval was "getting stuck" on `nutrition`-domain
chunks, starving out condition-specific guidance (hypertension, pregnancy, CKD, obesity)
from both the 20-candidate pool and the top-5 shown to the LLM. Also removed `bmi` and
`current_glucose` as separate patient inputs, since they could conflict with the
underlying weight/height/CGM data.

### Root cause

The chunk corpus is heavily imbalanced by domain: `nutrition=235, glycemic=72,
lifestyle_prevention=68, obesity=38, ckd=17, pregnancy=12, cvd=9, hypertension=5`
(out of 456 total). `retrieve()` used to pool every active domain into a single
Chroma ANN query (`n_results=20`), so the huge nutrition/glycemic pool crowded out
the thin condition domains before reranking even ran. The safety floor that was
meant to catch this only protected a single top-priority condition
(`spec.condition_priority[0]`) and never covered `obesity` at all.

### Files Changed

**`src/rag/retrieve.py`**
- Replaced the single pooled `vs_query()` call with domain-quota retrieval: every
  active domain outside the always-on general layer (`nutrition`, `glycemic`) —
  i.e. `ckd`, `pregnancy`, `cvd`, `hypertension`, `obesity` — is now queried
  separately with its own reserved slice (`min(3, n_candidates // (n_specific + 1))`
  per domain), so a thin domain (e.g. `hypertension`, 5 chunks) can never be
  outweighed by a large one (e.g. `nutrition`, 235 chunks) in the same ANN search.
  Remaining budget fills from the general domains as before.
- Rewrote the safety floor to loop over **every** active specific domain (not just
  the single top-priority condition), swapping the best-scoring candidate for each
  missing domain into the worst-scoring *currently-unprotected* slot in the top-k —
  guarantees hypertension/pregnancy/CKD/obesity all appear in the top-5 whenever the
  patient has them, without one domain's swap evicting another's.

**`config/signals.yaml`**
- Extended `condition_priority` to `[ckd, pregnancy, cvd, hypertension, obesity]` so
  the floor logic has a defined priority order if protection demand ever exceeds
  `top_k` (only possible with 5+ simultaneous conditions).

**`src/rag/embedder.py`**
- `build_embedding_text()` now folds `domain` plus `condition_tags`, `nutrition_tags`,
  `glucose_tags`, `meal_type_tags`, `fixed_signals`, `variable_signals` into the
  embedded passage text, not just title + body. Sharpens the semantic separation
  between condition-specific and general chunks. Requires a vector store rebuild
  (`python scripts/build_index.py`) to take effect — `data/vector_store/` is
  gitignored, so **every machine pulling this change must rebuild it locally**.

**`src/input/patient_profile.py`**
- `bmi` and `current_glucose` are now `@computed_field` properties
  (`bmi = weight / (height/100)**2`, `current_glucose = cgm_readings[-1]`) instead
  of separate required inputs. They're still readable exactly as before
  (`patient.bmi`, `model_dump()` includes them) — just no longer settable, so they
  can't drift out of sync with the underlying weight/height/CGM data.

**`src/input/input_validator.py`**
- Removed the now-meaningless BMI-mismatch warning (BMI can't diverge from
  weight/height by construction anymore).

**`tests/test_input_validator.py`, `tests/test_prompt_builder.py`, and 5 scripts**
- Removed now-stale `bmi=`/`current_glucose=` constructor kwargs. Rewrote the two
  glucose-status tests in `test_prompt_builder.py` to vary `cgm_readings` (the
  actual source of truth) instead of the no-longer-settable `current_glucose`.
  Also fixed an unrelated pre-existing bug in that file where `GlucosePrediction`
  was missing its required `trend` field, causing the whole test file to fail
  collection.

### Verification

Ran the domain-quota retrieval against sample patients for CKD-only,
pregnancy-only, hypertension-only, obesity-only (via high BMI), and a 3-condition
combo (CKD + pregnancy + obesity) — every active condition domain appeared in the
final top-5 for all five cases, including the hypertension-only case which needs
*both* `cvd` and `hypertension` Chroma domains to surface. Full `pytest` suite has
no new failures (remaining failures are pre-existing `NotImplementedError` stubs
for unbuilt future iterations, unrelated to this change).

### Known pre-existing issue (not fixed, out of scope)

`tests/test_query_builder.py::test_weight_domain_added_when_bmi_high` asserts a
`"weight"` domain string that has never existed in `config/signals.yaml`
(`layer_domains.weight` unlocks the `"obesity"` domain, not `"weight"`). This
predates the changes above and is unrelated to them.

## Glucose Trend Classification

Added glucose trend detection that classifies the direction of predicted glucose change relative to the current reading.

### Files Changed

**`src/glucose/glucose_predictor.py`**
- Added `GlucoseTrend` type: `"rising" | "falling" | "stable" | "severe_hyperglycemia"`
- Added `trend: GlucoseTrend` field to `GlucosePrediction`
- Added `_classify_trend(current, pred_30, pred_60, pred_90)` with the following rules:
  - `severe_hyperglycemia` — any predicted value ≥ 250 mg/dL (checked first)
  - `rising` — t+30 delta > +20 mg/dL
  - `falling` — t+30 delta < −20 mg/dL
  - `stable` — change within ±20 mg/dL

**`src/generation/prompt_builder.py`**
- Added `- Glucose Trend: {trend}` to the `## Glucose Context` section of the LLM prompt

**`src/pipeline.py`**
- Added `"trend": glucose_pred.trend` to the `glucose_context` dict in the API response

### Why
The predicted glucose values were previously passed as raw numbers with no semantic label. The LLM had to infer the clinical meaning on its own. The trend label makes the glucose trajectory explicit, allows the RAG query builder (`query_builder.py`) to use it as a retrieval signal, and surfaces it in the API response for downstream consumers.
