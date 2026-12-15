# Running the Pipeline

This guide covers every command needed to run Iteration 1 (LLM-only) and Iteration 2 (LLM + RAG) from a clean terminal.

---

## Before You Start

Every session requires the virtual environment to be active. From the `nutrition-recommender/` directory:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks this, run once:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Your `.env` file must exist and contain your OpenAI API key:
```
OPENAI_API_KEY=sk-...your-key-here...
```

If `.env` does not exist yet, copy the template: `copy .env.example .env`, then fill in the key.

---

## Iteration 1 — LLM Only

### Run with the built-in sample patient

```powershell
python scripts/run_pipeline.py
```

### Run with a custom patient JSON file

```powershell
python scripts/run_pipeline.py --patient path\to\patient.json
```

### What happens

1. Validates the patient profile (conditions, meal type, CGM length)
2. Predicts glucose trend with the pre-trained Bidirectional-LSTM model
3. Builds a 6-section prompt — guidelines slot is empty
4. Calls GPT-4o, parses 3 candidate `Meal` objects
5. Appends one record to `logs/iter1_runs.jsonl`
6. Prints the JSON result to stdout

### Expected output (stdout)

```json
{
  "iteration": "1_llm_only",
  "patient_id": "P001",
  "requested_meal_type": "lunch",
  "candidates": [
    {
      "meal_id": "A",
      "meal_name": "Grilled Chicken with Brown Rice",
      "meal_type": "lunch",
      "components": [
        {
          "name": "Grilled chicken breast",
          "quantity": "150g",
          "calories": 247,
          "carbs": 0,
          "protein": 46,
          "fat": 5.4,
          "fiber": 0,
          "sodium": 330,
          "gi_category": "low"
        }
      ],
      "nutrition": {
        "total_calories": 520,
        "total_carbs": 45,
        "total_protein": 38,
        "total_fat": 14,
        "total_fiber": 8,
        "total_sodium": 720,
        "total_saturated_fat": 3.0,
        "total_added_sugar": 0
      },
      "explanation": "This meal..."
    },
    { "meal_id": "B" },
    { "meal_id": "C" }
  ],
  "glucose_context": {
    "current": 145.0,
    "predicted_30": 147.0,
    "predicted_60": 149.0,
    "predicted_90": 151.0,
    "trend": "stable"
  },
  "metadata": {
    "model": "gpt-4o",
    "latency_ms": 4320.5,
    "tokens_total": 1847
  }
}
```

---

## Iteration 2 — LLM + RAG

### First-run note — model download and vector store build

The BGE embedder and cross-encoder reranker are downloaded from HuggingFace on the first run only (~0.5 GB total). This takes a few minutes. Subsequent runs load from the local cache instantly.

`data/vector_store/` is gitignored — it is **not** pre-built after a fresh clone or pull. Build it once per machine (and again after any change to `data/chunks/*.jsonl` or `src/rag/embedder.py`):

```powershell
python scripts/build_index.py
```

### Run the full pipeline (recommended starting point)

```powershell
python scripts/smoke_recommend.py
```

Runs the complete iter2 pipeline for a built-in CKD patient, prints a summary, and appends one record to `logs/iter2_runs.jsonl`.

### Run the step-by-step demo (best for understanding or debugging)

```powershell
python scripts/demo_rag.py
```

Prints every intermediate result: query text, embedding values, 20 Chroma candidates, top-5 after reranking, formatted guideline strings, first 50 lines of the prompt, and the 3 final meals. Use this when you need to see exactly what the RAG layer is doing.

### Test the vector store without calling the LLM

```powershell
# Level 1 — inspect Chroma (chunk count, domains, sample text — no model download)
python scripts/test_vector_store.py --level 1

# Level 2 — full embed → domain filter → rerank
python scripts/test_vector_store.py --level 2

# All levels
python scripts/test_vector_store.py
```

### Run with a custom patient JSON file

There is no CLI flag on `smoke_recommend.py`. To use a custom patient, edit the `patient = PatientProfile(...)` block at the top of `scripts/smoke_recommend.py`, or call the pipeline directly from Python:

```python
from src.rag.embedder import Embedder
from src.rag.reranker import Reranker
from src.rag.vector_store import get_collection
from src.pipeline import recommend_meal_iter2
from src.input.patient_profile import PatientProfile

emb = Embedder("BAAI/bge-base-en-v1.5")
rer = Reranker()
col = get_collection("data/vector_store", "guidelines")

patient = PatientProfile(
    patient_id="P-002",
    age=58,
    gender="male",
    weight=92.0,
    height=172.0,
    diabetes_duration=8,
    smoking_years=0,
    conditions=["chronic_kidney_disease"],
    allergies=[],
    cgm_readings=[180, 182, 184, 186, 188, 187, 186, 185, 184, 183,
                  182, 181, 181, 182, 183, 184, 185, 185, 185, 185],
    requested_meal_type="lunch",
)

result = recommend_meal_iter2(patient, collection=col, embedder=emb, reranker=rer)
```

### What happens

1. Validates the patient profile
2. Predicts glucose trend (LSTM) → classifies as `rising / falling / stable / severe_hyperglycemia`
3. Converts to `PatientState` (compact retrieval view)
4. `query_builder` reads `config/signals.yaml` → builds a multi-signal query string
5. `Embedder` converts the query to a 768-dim BGE vector
6. ChromaDB retrieves 20 candidates using domain-quota retrieval — each active condition domain (ckd, pregnancy, cvd, hypertension, obesity) is queried separately with a reserved slice so it can't be crowded out by the much larger nutrition/glycemic pool
7. `Reranker` (cross-encoder) scores each candidate against the query → top-5
8. Clinical safety floor guarantees ≥1 chunk from **every** active condition domain the patient has (hypertension, pregnancy, CKD, obesity), not just the highest-priority one
9. Chunks are formatted as attributed strings: `[ADA — Rec 10.5, Grade B] <text>`
10. Same prompt template as iter1 — guidelines slot now filled
11. GPT call → 3 candidate meals
12. Appends one consolidated record to `logs/iter2_runs.jsonl`

### Expected output

Same structure as iter1, plus three additional fields:

```json
{
  "iteration": "2_llm_rag",
  "run_id": "a3f9c1d2-...",
  "patient_id": "smoke-iter2-001",
  "requested_meal_type": "lunch",

  "candidates": [
    {
      "meal_id": "A",
      "meal_name": "Grilled Hammour with Quinoa",
      "meal_type": "lunch",
      "components": [...],
      "nutrition": {
        "total_calories": 480,
        "total_carbs": 42,
        "total_protein": 35,
        "total_fat": 12,
        "total_fiber": 7,
        "total_sodium": 540,
        "total_saturated_fat": 2.1,
        "total_added_sugar": 0
      },
      "explanation": "Renal-safe: protein moderated to 35 g, sodium to 540 mg per ADA Rec 10.5..."
    },
    { "meal_id": "B" },
    { "meal_id": "C" }
  ],

  "glucose_context": {
    "current": 185.0,
    "predicted_30": 192.0,
    "predicted_60": 188.0,
    "predicted_90": 183.0,
    "trend": "rising"
  },

  "retrieval": {
    "query_text": "Type 2 diabetes lunch meal guidance, postprandial glucose control, avoid glucose spikes, lower glycemic impact, calorie control, renal-safe nutrition, sodium control",
    "active_domains": ["ckd", "glycemic", "nutrition", "obesity"],
    "signals_used": {
      "glucose": "lower glycemic impact",
      "weight": "calorie control",
      "ckd": "sodium control"
    },
    "chunks": [
      {
        "chunk_id": "ADA2026_CKD_0005",
        "domain": "ckd",
        "recommendation_id": "Rec 10.5",
        "rerank_score": 8.342
      }
    ]
  },

  "metadata": {
    "model": "gpt-4o",
    "latency_ms": 5120.3,
    "tokens_total": 2340
  }
}
```

**What differs from iter1 output:**
- `run_id` — unique UUID per call for log traceability
- `retrieval` — full retrieval audit: query text, which domains were searched, which signals fired, and which 5 chunks reached the prompt with their rerank scores
- Meals should show lower `total_protein` and `total_sodium` when CKD is active (guideline-enforced)
- `glucose_context` now includes `trend`

---

## Patient JSON Format

Both iterations accept the same JSON structure:

```json
{
  "patient_id": "P-001",
  "age": 52,
  "gender": "male",
  "weight": 90.0,
  "height": 175.0,
  "diabetes_duration": 7,
  "smoking_years": 0,
  "conditions": ["hypertension"],
  "allergies": [],
  "cgm_readings": [140, 142, 145, 148, 150, 148, 146, 145, 144, 143,
                   142, 141, 140, 140, 139, 138, 137, 136, 135, 145],
  "requested_meal_type": "lunch"
}
```

### Field rules

| Field | Rule |
|---|---|
| `cgm_readings` | Exactly **20** values, 5-minute intervals, most recent last |
| `conditions` | Any subset of: `"hypertension"`, `"obesity"`, `"chronic_kidney_disease"`, `"cardiovascular_disease"`, `"pregnancy"` |
| `allergies` | Optional list — pass `[]` if none. New in iter2. |
| `requested_meal_type` | One of: `"breakfast"`, `"lunch"`, `"dinner"`, `"snack"` |
| `gender` | `"male"` or `"female"` |

> **`bmi` and `current_glucose` are not input fields.** They're computed internally —
> `bmi` from `weight`/`height`, `current_glucose` from the last value in
> `cgm_readings`. Passing them in patient JSON is silently ignored.

> **Note:** The README lists `"ckd"` and `"cvd"` as condition values — those are wrong. The code requires the full names `"chronic_kidney_disease"` and `"cardiovascular_disease"`. `"dyslipidemia"` is not a valid condition.

---

## Viewing and Comparing Logs

```powershell
# Latest record from each log file
python scripts/view_logs.py

# All iter1 records
python scripts/view_logs.py --iter 1

# All iter2 records
python scripts/view_logs.py --iter 2

# Side-by-side nutrition comparison between iter1 and iter2
python scripts/view_logs.py --compare
```

Inspect raw logs directly:
```powershell
# PowerShell — pretty-print the last iter2 record
Get-Content logs\iter2_runs.jsonl | Select-Object -Last 1 | ConvertFrom-Json | ConvertTo-Json -Depth 10
```

---

## Running the Tests

```powershell
# All tests
pytest tests/

# Specific suites
pytest tests/test_input_validator.py tests/test_prompt_builder.py -v
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `AuthenticationError` | Check `OPENAI_API_KEY` in `.env` |
| `ValueError: Unknown conditions` | Use full names: `chronic_kidney_disease`, `cardiovascular_disease` — not `ckd`/`cvd` |
| `ValueError: Expected 20 CGM readings` | `cgm_readings` must have exactly 20 values |
| `ModuleNotFoundError` | Activate `.venv` and re-run `pip install -r requirements.txt` |
| `RuntimeError: Failed to generate valid meals` | LLM returned malformed JSON 3× — increase `retry_attempts` in `config/settings.yaml` |
| BGE model download hangs | Check internet connection; models download from HuggingFace on first run only |
| `InvalidCollectionException` | Vector store not found — confirm `data/vector_store/chroma.sqlite3` exists |
| PowerShell execution policy error | Run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |
