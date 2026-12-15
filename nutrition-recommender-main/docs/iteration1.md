# Iteration 1 — LLM-Only Configuration

---

## Purpose

Iteration 1 is the **baseline configuration** for the comparative evaluation defined in the project work plan. It takes a patient profile, calls GPT-4o with a structured prompt, and returns 3 candidate meals (A, B, C) with no additional validation or scoring.

This iteration produces the log file (`logs/iter1_runs.jsonl`) that will be compared against Iteration 2 (LLM + RAG) and Iteration 5 (full framework) outputs in the final Component 7 evaluation.

---

## What Is and Is Not Included

### Included ✅
- Patient input validation
- Glucose trend prediction from CGM readings
- Structured LLM prompt (patient data + glucose context + cultural constraint + output schema)
- GPT-4o API call with JSON output mode
- Response parsing into 3 `Meal` Pydantic objects
- Retry logic on malformed LLM output
- Comprehensive JSONL logging of every run

### Excluded ❌ (deferred to later iterations)
- RAG retrieval of clinical guidelines
- Nutritional limit sheet
- CarbMetSim glucose simulation
- Scoring and ranking
- Best-meal selection — all 3 candidates are returned as-is

---

## Pipeline Flow

```
PatientProfile
    │
    ├─► input_validator.validate()
    │       checks: conditions, meal type, CGM length, BMI sanity
    │
    ├─► glucose_predictor.predict()
    │       linear CGM trend → GlucosePrediction (t+30, t+60, t+90)
    │
    ├─► prompt_builder.build_prompt(patient, glucose_pred, guidelines=[])
    │       6-section prompt; guidelines section skipped (empty list)
    │
    ├─► meal_generator.generate_meals(prompt)
    │       GPT-4o call → JSON parse → [Meal_A, Meal_B, Meal_C]
    │
    ├─► logging_utils.log_run(...)
    │       appends JSONL record to logs/iter1_runs.jsonl
    │
    └─► returns dict with 3 candidates + glucose_context + metadata
```

---

## Running Iteration 1

```powershell
# Activate venv (if not already active)
.\.venv\Scripts\Activate.ps1

# Run on the built-in sample patient (P001)
python scripts/run_pipeline.py

# Run on a custom patient
python scripts/run_pipeline.py --patient path\to\patient.json
```

### Sample Output

```json
{
  "iteration": "1_llm_only",
  "patient_id": "P001",
  "requested_meal_type": "lunch",
  "candidates": [
    {
      "meal_id": "A",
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
        },
        ...
      ],
      "nutrition": {
        "total_calories": 520,
        "total_carbs": 45,
        "total_protein": 38,
        "total_fat": 14,
        "total_fiber": 8,
        "total_sodium": 720,
        "total_saturated_fat": 3,
        "total_added_sugar": 0
      },
      "explanation": "This meal is suitable for a patient with hypertension and elevated glucose (145 mg/dL). Lean protein and low-GI carbohydrates minimise postprandial glucose spike..."
    },
    { "meal_id": "B", "..." },
    { "meal_id": "C", "..." }
  ],
  "glucose_context": {
    "current": 145.0,
    "predicted_30": 147.0,
    "predicted_60": 149.0,
    "predicted_90": 151.0
  },
  "metadata": {
    "model": "gpt-4o",
    "latency_ms": 4320.5,
    "tokens_total": 1847
  }
}
```

---

## The Prompt Structure

The prompt sent to GPT-4o has 6 sections:

### Section 1 — System Role
> "You are a registered dietitian specializing in Type 2 Diabetes nutrition. Your job is to recommend three candidate meals for the requested meal type, taking into account the patient's full clinical profile."

### Section 2 — Patient Data
Labeled list: patient ID, age, gender, weight, height, BMI, diabetes duration, smoking years, clinical conditions, requested meal type.

### Section 3 — Glucose Context
Current glucose with a status label (hypoglycemia / normal / hyperglycemia) and predicted values at t+30, t+60, t+90 min.

| Current Glucose | Status Label |
|---|---|
| < 70 mg/dL | hypoglycemia |
| 70 – 180 mg/dL | normal |
| > 180 mg/dL | hyperglycemia |

### Section 4 — Cultural Constraint
> "All meal suggestions must be appropriate for Saudi cuisine and culture."

### Section 5 — Guidelines *(skipped in Iteration 1)*
Populated with RAG-retrieved chunks in Iteration 2. Empty list → section is omitted entirely.

### Section 6 — Output Format Instructions
Instructs the model to return a JSON object matching the `Meal` schema exactly. Ends with:
> "Make the three meals meaningfully distinct from each other. Return ONLY valid JSON. No prose, no markdown fences."

---

## Retry Logic

If the LLM returns malformed JSON or the wrong number of meals, the generator retries:

```
Attempt 1: Send original prompt
    ↓ (if fails)
Attempt 2: Append previous bad response + "Your previous response was invalid: <error>. Return ONLY valid JSON matching the schema."
    ↓ (if fails)
Attempt 3: Same corrective pattern
    ↓ (if fails)
RuntimeError raised
```

Number of retry attempts is controlled by `llm.retry_attempts` in `config/settings.yaml` (default: 3).

---

## Log File Format

Every run appends one line to `logs/iter1_runs.jsonl`:

```json
{
  "timestamp": "2026-06-01T14:23:00+00:00",
  "patient_id": "P001",
  "iteration": "1_llm_only",
  "input": { "patient_id": "P001", "age": 52, "..." },
  "glucose_prediction": {
    "glucose_30min": 147.0,
    "glucose_60min": 149.0,
    "glucose_90min": 151.0
  },
  "prompt": "<full prompt text sent to GPT-4o>",
  "raw_llm_output": "<raw JSON string returned by GPT-4o>",
  "parsed_meals": [ "<Meal A>", "<Meal B>", "<Meal C>" ],
  "latency_ms": 4320.5,
  "tokens": {
    "prompt": 650,
    "completion": 1197,
    "total": 1847
  },
  "model": "gpt-4o",
  "errors": []
}
```

To inspect logs:
```powershell
Get-Content logs\iter1_runs.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Select-Object timestamp, patient_id, latency_ms, @{n="tokens";e={$_.tokens.total}}
```

---

## Manual Sanity Checks

Before declaring Iteration 1 complete, run the sample patient **5+ times** and verify:

1. **Diversity** — Are meals A, B, and C meaningfully different? (different proteins, carb sources, preparation methods)
2. **Cultural fit** — Do components look like real Saudi foods? (e.g. lentil soup, grilled hammour, kabsa rice, hummus, dates)
3. **Nutrition consistency** — Do component calorie sums match `total_calories` within ±10%?
4. **Explanation quality** — Does each explanation mention the patient's glucose level and specific conditions?
5. **JSON reliability** — Is the retry counter staying at 0? (check `errors` field in log)

Log these observations — they define exactly what Iteration 2's RAG is expected to improve.

---

## Definition of Done

- [x] `tests/test_input_validator.py` — 5 tests pass
- [x] `tests/test_prompt_builder.py` — 7 tests pass
- [x] `tests/test_meal_generator.py` — 3 tests pass
- [ ] `python scripts/run_pipeline.py` runs end-to-end without error
- [ ] `logs/iter1_runs.jsonl` contains valid records after 10+ runs on 3+ patients
- [ ] Each run returns exactly 3 meals conforming to the `Meal` schema
- [ ] Token counts and latency recorded per run
