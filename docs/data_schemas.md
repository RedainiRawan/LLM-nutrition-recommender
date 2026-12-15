# Data Schemas

All data models are defined using Pydantic v2. This document describes every model, its fields, constraints, and an example value.

---

## PatientProfile

**File**: [src/input/patient_profile.py](../src/input/patient_profile.py)

The primary system input. All downstream components receive a `PatientProfile`.

| Field | Type | Constraints | Description |
|---|---|---|---|
| `patient_id` | `str` | — | Unique patient identifier |
| `age` | `int` | 0 – 120 | Age in years |
| `gender` | `"male" \| "female"` | — | Biological sex |
| `weight` | `float` | > 0 | Weight in kg |
| `height` | `float` | > 0 | Height in cm |
| `diabetes_duration` | `int` | ≥ 0 | Years since T2DM diagnosis |
| `smoking_years` | `int` | ≥ 0 | Total years of smoking; 0 if non-smoker |
| `conditions` | `list[str]` | subset of valid set | Active comorbidities (see below) |
| `cgm_readings` | `list[float]` | exactly 20 values | Last 20 CGM readings at 5-min intervals (= 100 min of history), most recent last |
| `requested_meal_type` | `"breakfast" \| "lunch" \| "dinner" \| "snack"` | — | Meal to recommend |
| `bmi` | `float` (computed) | — | `weight / (height/100)²` — not an input, cannot be set |
| `current_glucose` | `float` (computed) | — | `cgm_readings[-1]` — not an input, cannot be set |

**Valid comorbidities** (`conditions` field):
- `obesity`
- `chronic_kidney_disease`
- `hypertension`
- `cardiovascular_disease`
- `pregnancy`

### Example

```json
{
  "patient_id": "P001",
  "age": 52,
  "gender": "male",
  "weight": 90.0,
  "height": 175.0,
  "diabetes_duration": 7,
  "smoking_years": 0,
  "conditions": ["hypertension"],
  "cgm_readings": [140, 142, 145, 148, 150, 148, 146, 145, 144, 143,
                   142, 141, 140, 140, 139, 138, 137, 136, 135, 145],
  "requested_meal_type": "lunch"
}
```

Save as a `.json` file and pass with `python scripts/run_pipeline.py --patient patient.json`.

---

## GlucosePrediction

**File**: [src/glucose/glucose_predictor.py](../src/glucose/glucose_predictor.py)

Output of the glucose predictor. All values in mg/dL.

| Field | Type | Description |
|---|---|---|
| `glucose_30min` | `float` | Predicted glucose 30 minutes from now |
| `glucose_60min` | `float` | Predicted glucose 60 minutes from now |
| `glucose_90min` | `float` | Predicted glucose 90 minutes from now |

### Example

```json
{
  "glucose_30min": 147.0,
  "glucose_60min": 149.0,
  "glucose_90min": 151.0
}
```

---

## MealComponent

**File**: [src/generation/meal_schema.py](../src/generation/meal_schema.py)

A single food item within a meal.

| Field | Type | Constraints | Description |
|---|---|---|---|
| `name` | `str` | — | Food name (e.g. "Grilled chicken breast") |
| `quantity` | `str` | — | Human-readable amount with unit (e.g. "150g", "1 cup") |
| `grams` | `float` | > 0 | Numeric weight as served (used by the Iteration 4 simulator) |
| `calories` | `float` | ≥ 0 | Calories (kcal) |
| `carbs` | `float` | ≥ 0 | Carbohydrates in grams |
| `protein` | `float` | ≥ 0 | Protein in grams |
| `fat` | `float` | ≥ 0 | Total fat in grams |
| `fiber` | `float` | ≥ 0 | Dietary fiber in grams |
| `sodium` | `float` | ≥ 0 | Sodium in milligrams |
| `gi_value` | `float` | 0–110 | Numeric glycaemic index (0 for foods with no available carbohydrate) |
| `gi_category` | `"low" \| "medium" \| "high"` | — | **Derived** from `gi_value` (≤55 low, 56–69 medium, ≥70 high) — not requested from the LLM; any value supplied is overwritten |

### Example

```json
{
  "name": "Brown rice",
  "quantity": "1 cup cooked",
  "grams": 158,
  "calories": 218,
  "carbs": 45.8,
  "protein": 4.5,
  "fat": 1.6,
  "fiber": 3.5,
  "sodium": 10,
  "gi_value": 64,
  "gi_category": "medium"
}
```

---

## NutritionProfile

**File**: [src/generation/meal_schema.py](../src/generation/meal_schema.py)

Aggregated nutritional totals for a complete meal. All values must be ≥ 0.

| Field | Unit | Description |
|---|---|---|
| `total_calories` | kcal | Sum of all component calories |
| `total_carbs` | g | Total carbohydrates |
| `total_protein` | g | Total protein |
| `total_fat` | g | Total fat |
| `total_fiber` | g | Total dietary fiber |
| `total_sodium` | mg | Total sodium |
| `total_saturated_fat` | g | Total saturated fat |
| `total_added_sugar` | g | Total added sugars |

> **Consistency check**: `total_calories` should be approximately equal to `(total_carbs × 4) + (total_protein × 4) + (total_fat × 9)`. A discrepancy > 10% indicates an LLM error. This check is performed during the Iteration 1 sanity review.

---

## Meal

**File**: [src/generation/meal_schema.py](../src/generation/meal_schema.py)

A complete candidate meal produced by the LLM.

| Field | Type | Description |
|---|---|---|
| `meal_id` | `"A" \| "B" \| "C"` | Candidate identifier |
| `meal_type` | `"breakfast" \| "lunch" \| "dinner" \| "snack"` | Must match patient's requested type |
| `components` | `list[MealComponent]` | Individual food items |
| `nutrition` | `NutritionProfile` | Aggregated totals |
| `explanation` | `str` | Clinical rationale (glucose impact + condition suitability) |

### Example

```json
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
    {
      "name": "Brown rice",
      "quantity": "1 cup cooked",
      "calories": 218,
      "carbs": 45.8,
      "protein": 4.5,
      "fat": 1.6,
      "fiber": 3.5,
      "sodium": 10,
      "gi_category": "medium"
    },
    {
      "name": "Cucumber and tomato salad",
      "quantity": "1 cup",
      "calories": 30,
      "carbs": 6,
      "protein": 1.5,
      "fat": 0.5,
      "fiber": 2,
      "sodium": 15,
      "gi_category": "low"
    }
  ],
  "nutrition": {
    "total_calories": 495,
    "total_carbs": 51.8,
    "total_protein": 52,
    "total_fat": 7.5,
    "total_fiber": 5.5,
    "total_sodium": 355,
    "total_saturated_fat": 1.8,
    "total_added_sugar": 0
  },
  "explanation": "This meal is suitable for a 52-year-old male with hypertension and a current glucose of 145 mg/dL (normal range). Lean chicken protein with moderate-GI rice helps prevent postprandial hyperglycemia. Sodium is kept below 400 mg in line with hypertension management guidelines. The predicted glucose rise over 90 minutes is moderate."
}
```

---

## SimulationResult *(Iteration 4)*

**File**: [src/validation/simulator.py](../src/validation/simulator.py)

Postprandial glucose simulation output from CarbMetSim for one candidate meal, aggregated across 10 seeds (mean + SD) — a single seed is one stochastic sample path through CarbMetSim's Poisson-driven organ models, not the expected response.

| Field | Type | Description |
|---|---|---|
| `meal_id` | `str` | Which candidate this result belongs to |
| `seed_count` | `int` | Number of seeds aggregated (10) |
| `peak_glucose` / `_sd` | `float` | Max BGL over relative minutes 0–180, mg/dL |
| `time_to_peak` | `float` | Mean relative minute of the peak |
| `glucose_at_60min` / `_sd` | `float` | BGL at relative minute 60 |
| `glucose_at_120min` / `_sd` | `float` | BGL at relative minute 120 |
| `area_under_curve` / `_sd` | `float` | Mean **incremental** AUC (iAUC) — see definition below |
| `returns_to_baseline` | `bool` | Diagnostic only — `True` when `returns_to_baseline_rate > 0.5`. **Does not feed scoring**: for a T2D profile the meal is typically still well above baseline at +120 min, so this reads `False` for nearly every candidate and discriminates nothing |
| `returns_to_baseline_rate` | `float` | Fraction of seeds where BGL ≤ baseline + 10 mg/dL within 0–240 min |
| `baseline_glucose` | `float` | Mean BGL at the meal-fire tick (relative minute 0) across seeds |

### iAUC definition

`area_under_curve` is the **incremental** AUC over minutes 0–120 relative to the meal-fire tick, computed as a 1-minute-spacing trapezoid with sub-baseline excursions clipped to zero:

```python
iauc = sum(
    (max(bgl[t] - baseline, 0.0) + max(bgl[t + 1] - baseline, 0.0)) / 2.0
    for t in range(0, 120)
)
```

It is *incremental*, not total AUC — total AUC is approximately `baseline * 120` plus a small meal term, which would rank *patients* against each other rather than ranking *meals* for the same patient. The field name `area_under_curve` is kept for schema stability, but it always means incremental AUC.

### Acute CGM trend is invisible to the simulator

CarbMetSim's mandatory 600-tick warm-up converges BGL to `baseGlucoseLevel_` — a fasting-baseline value derived from the patient's **mean** CGM reading (clamped to 90–250 mg/dL), not the momentary last reading — before the meal fires. This means the patient's short-term rising/falling glucose trend cannot reach the simulator. That is a division of labour, not a defect: the LSTM glucose predictor (Iteration 1) owns the acute trajectory; this component owns the physiological meal response on top of a stable baseline.

### Ranking stability

`src.validation.simulator.is_ranking_stable(top1, top2)` compares the AUC gap between the top two candidates against their combined noise (`sqrt(sd1^2 + sd2^2)`). When it returns `False`, the simulator genuinely cannot separate the two candidates and the tie must fall through to the next scoring criterion rather than being decided by simulation noise.

### Example

```json
{
  "meal_id": "A",
  "seed_count": 10,
  "peak_glucose": 265.8,
  "peak_glucose_sd": 0.2,
  "time_to_peak": 62.0,
  "glucose_at_60min": 264.1,
  "glucose_at_60min_sd": 0.3,
  "glucose_at_120min": 240.5,
  "glucose_at_120min_sd": 0.4,
  "area_under_curve": 8322.5,
  "area_under_curve_sd": 87.9,
  "returns_to_baseline": false,
  "returns_to_baseline_rate": 0.0,
  "baseline_glucose": 147.2
}
```

### Iteration 4 logs

Two separate JSONL files under `logs/`:

- **`iter4_runs.jsonl`** — one line per `simulate_glucose_impact()` call (i.e. per candidate meal simulated). Captures the exact foodsfile row, the six patient-derived params overrides, the seed list, every per-seed raw metric, and the aggregated `SimulationResult` — enough that no simulation ever needs re-running to answer a later question.
- **`iter4_comparisons.jsonl`** — one line per call to `log_comparison()`, summarizing a full candidate set (all 3 meals — every LLM-generated candidate is simulated regardless of limit-sheet status, since the scoring engine needs both signals): which meal had the lowest `area_under_curve`, whether that ranking is stable (`is_ranking_stable`), and every candidate's `SimulationResult` side by side. Written by `scripts/simulate_candidates.py`; the future Iteration 5 scoring engine should call `log_comparison()` the same way once it exists.

```json
{
  "timestamp": "2026-08-08T12:00:00+00:00",
  "iteration": "4_carbmetsim_comparison",
  "patient_id": "P001",
  "requested_meal_type": "lunch",
  "candidates": [
    { "meal_id": "A", "meal_name": "...", "area_under_curve": 8322.5, "...": "full SimulationResult fields" },
    { "meal_id": "B", "meal_name": "...", "area_under_curve": 7671.8, "...": "..." },
    { "meal_id": "C", "meal_name": "...", "area_under_curve": 10704.4, "...": "..." }
  ],
  "best_meal_id": "B",
  "ranking_stable": true
}
```

---

## Iteration 1 Pipeline Response

The dict returned by `recommend_meal_iter1()` and printed by the CLI:

```json
{
  "iteration": "1_llm_only",
  "patient_id": "P001",
  "requested_meal_type": "lunch",
  "candidates": [ "<Meal A>", "<Meal B>", "<Meal C>" ],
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

## JSONL Log Record

Each entry in `logs/iter1_runs.jsonl` (one line per run):

```json
{
  "timestamp": "2026-06-01T14:23:00+00:00",
  "patient_id": "P001",
  "iteration": "1_llm_only",
  "input": { "<full PatientProfile fields>" },
  "glucose_prediction": {
    "glucose_30min": 147.0,
    "glucose_60min": 149.0,
    "glucose_90min": 151.0
  },
  "prompt": "<full prompt string sent to GPT-4o>",
  "raw_llm_output": "<raw JSON string from GPT-4o>",
  "parsed_meals": [ "<Meal A dict>", "<Meal B dict>", "<Meal C dict>" ],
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
