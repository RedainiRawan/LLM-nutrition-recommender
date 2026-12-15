# Using the CarbMetSim Simulator (Iteration 4)

This is a practical how-to: running the simulator against real LLM-generated meals, reading its output, and finding the logs it writes. For installing the CarbMetSim binary itself, see [`carbmetsim/README.md`](../carbmetsim/README.md). For the full field-by-field schema, see [`data_schemas.md`](data_schemas.md#simulationresult-iteration-4).

---

## How it fits into the pipeline

```
Patient + CGM readings
        │
        ▼
LSTM glucose predictor  ──►  predicted glucose trend
        │
        ▼
LLM (meal_generator)  ──►  3 candidate meals: A, B, C
        │
        ├──►  Limit sheet verdict for A, B, C     (pass / fail / advisory)
        │
        └──►  simulate_glucose_impact() for A, B, C     (all 3, unconditionally)
                        │
                        ▼
        Scoring engine (Iteration 5 — not built yet) combines both
        the limit-sheet verdict and the simulation result per candidate
```

**All 3 LLM-generated candidates get simulated, not just the ones that pass the limit sheet** — the (not-yet-built) scoring engine needs both signals for every candidate to rank them. `simulate_glucose_impact()` itself has no notion of limit-sheet status; it just takes one patient and one meal.

---

## Quick start: run it yourself

```powershell
.venv\Scripts\Activate.ps1
python scripts/simulate_candidates.py
```

This calls the LLM for a sample patient (real OpenAI cost, ~5-6s), generates 3 meal candidates, runs **all three** through CarbMetSim (10 seeds each), and prints a comparison table:

```
Meal  Name                                           Baseline          Peak            iAUC  t_peak
---------------------------------------------------------------------------------------------------
A     Grilled Chicken Breast with Vegetable Okra        147.2   257.9+-0.1     7653.1+-85.8      62
B     Baked Fish with Roasted Vegetables and Whol       147.2   240.8+-0.2     6294.8+-84.1      62
C     Lentil Vegetable Stew with Side of Green Be       147.2   258.9+-0.1     7261.9+-88.4      64

Lowest glucose impact: meal B
Ranking stable: True
```

Use your own patient instead of the built-in sample:
```powershell
python scripts/simulate_candidates.py --patient data/patients/smoke-iter2-001.json
```

---

## Calling it directly in code

```python
from src.input.patient_profile import PatientProfile
from src.generation.meal_schema import Meal
from src.validation.simulator import simulate_glucose_impact

result = simulate_glucose_impact(patient, meal)   # one PatientProfile, one Meal candidate
print(result.area_under_curve, result.area_under_curve_sd)
```

**Input** — only these fields are actually read:
- `patient`: `weight`, `age`, `gender`, `physical_activity_level`, `cgm_readings` (averaged for a fasting baseline)
- `meal`: `meal.components[*].{carbs, fiber, protein, fat, grams, gi_value}` (aggregated across all components into one CarbMetSim "food")

**Output** — a `SimulationResult`:

| Field | Meaning |
|---|---|
| `peak_glucose` / `_sd` | Highest BGL reached within 3 hours, mg/dL |
| `time_to_peak` | Minutes after eating when that peak occurred |
| `glucose_at_60min`, `glucose_at_120min` (+`_sd`) | BGL snapshots at +1h / +2h |
| `area_under_curve` / `_sd` | Incremental AUC over 2 hours — **the main scoring signal**, lower = gentler glucose response |
| `returns_to_baseline`, `returns_to_baseline_rate` | Diagnostic only, does not feed scoring |
| `baseline_glucose` | Fasting BGL the simulation converged to before the meal fired |

Every field ending in `_sd` is the spread across the 10 random seeds CarbMetSim was run with — one seed is one possible outcome, not *the* outcome.

**Free alternative (no new API cost)**: reuse meals the LLM has already generated in a previous run, from `logs/iter1_runs.jsonl` or `logs/iter2_runs.jsonl`:
```python
import json
from src.input.patient_profile import PatientProfile
from src.generation.meal_schema import Meal
from src.validation.simulator import simulate_glucose_impact

rec = next(json.loads(l) for l in open("logs/iter1_runs.jsonl", encoding="utf-8")
           if json.loads(l)["patient_id"] == "P001")
patient = PatientProfile(**rec["input"])
for m in rec["parsed_meals"]:
    meal = Meal(**m)
    r = simulate_glucose_impact(patient, meal)
    print(meal.meal_id, meal.meal_name, "-> peak", r.peak_glucose, "iAUC", r.area_under_curve)
```

---

## Where the results are logged

Every call writes to two append-only files under `logs/` — new runs are always added as the **last line**, nothing is ever overwritten.

| File | One line per... | Contains |
|---|---|---|
| `logs/iter4_runs.jsonl` | `simulate_glucose_impact()` call (one candidate) | Exact foodsfile row, patient params overrides, all 10 per-seed raw results, aggregated `SimulationResult` |
| `logs/iter4_comparisons.jsonl` | `log_comparison()` call (a full candidate set) | All simulated candidates side by side, `best_meal_id`, `ranking_stable` |

`.jsonl` = one independent JSON object per line, so you can just open the file and read the last line, or:

```powershell
# Latest comparison, pretty-printed
python -c "import json; print(json.dumps(json.loads(open('logs/iter4_comparisons.jsonl', encoding='utf-8').readlines()[-1]), indent=2))"

# Latest single-candidate run, pretty-printed
python -c "import json; print(json.dumps(json.loads(open('logs/iter4_runs.jsonl', encoding='utf-8').readlines()[-1]), indent=2))"
```

---

## Running the tests

```powershell
python -m pytest tests/test_simulator.py -v
```

12 of the 13 tests are pure logic checks (RAG/SAG math, age guard, BGL parsing, AUC formula, seed aggregation, ranking stability) and never touch the subprocess. The 13th, `test_end_to_end_real_binary`, runs the real compiled binary through WSL and is automatically skipped if it isn't built yet.
