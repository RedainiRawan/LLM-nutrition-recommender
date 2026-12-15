# Project Roadmap

---

## Iteration Overview

The project is built in 6 sequential iterations. Each adds one component and plugs into the same `PatientProfile → Meal[]` interface established in Iteration 1.

```
Iteration 1 ── LLM Only          ✅ Complete
Iteration 2 ── LLM + RAG         🔲 Next
Iteration 3 ── Limit Sheet       🔲
Iteration 4 ── Simulator         🔲
Iteration 5 ── Scoring           🔲
Iteration 6 ── Evaluation        🔲
```

---

## Iteration 1 — LLM Only ✅

**Status**: Complete  
**Files**: `src/input/`, `src/glucose/`, `src/generation/`, `src/logging_utils.py`, `src/pipeline.py`

Patient profile → glucose prediction → structured prompt → GPT-4o → 3 candidate meals.  
No clinical validation. Returns all 3 candidates. Logs every run to `logs/iter1_runs.jsonl`.

**Baseline output**: this is the control group for the comparative evaluation.

---

## Iteration 2 — LLM + RAG 🔲

**Adds**: clinical guideline retrieval  
**Files to implement**: `src/rag/` (all 7 files), `scripts/index_guidelines.py`

### What changes
- `prompt_builder.build_prompt()` receives non-empty `guidelines` list
- A new section "Relevant Clinical Guidelines" appears in every prompt
- The LLM can now ground its recommendations in evidence-based guidelines (ADA, WHO, Saudi NCBE, etc.)

### Implementation steps
1. `src/rag/pdf_loader.py` — load and split PDFs from `data/guidelines/`
2. `src/rag/chunker.py` — split documents into 512-character overlapping chunks
3. `src/rag/embedder.py` — embed chunks using `all-MiniLM-L6-v2`
4. `src/rag/vector_store.py` — store and query embeddings in ChromaDB
5. `src/rag/query_builder.py` — build patient-specific retrieval query from glucose status + conditions
6. `src/rag/reranker.py` — cross-encoder reranking with `BAAI/bge-reranker-v2-m3`
7. `src/rag/rag_pipeline.py` — orchestrate query → retrieve → rerank → return top 7 chunks
8. Add `scripts/index_guidelines.py` — one-time indexing script

### Expected improvement over Iteration 1
- Meal suggestions cite specific guideline recommendations
- Condition-specific dietary rules (e.g. ADA protein limits for CKD) appear in explanations
- Measurable in the Component 7 evaluation: guideline adherence score

---

## Iteration 3 — Nutritional Limit Sheet 🔲

**Adds**: rule-based hard gate — meals that violate patient-specific limits are filtered out  
**Files to implement**: `src/validation/limit_sheet.py`

### What changes
- After the LLM returns 3 candidates, each is checked against computed nutrient limits
- Meals that exceed any limit (e.g. sodium > 1500 mg for hypertension) are marked as failing
- Only compliant meals are passed to the simulator (Iteration 4) and scorer (Iteration 5)

### Implementation steps
1. `calculate_limits(patient, meal_type)` — derive per-meal bounds from daily energy + condition modifiers
2. `check_meal_against_limits(meal, limits)` — return `(passed: bool, violations: list[str])`
3. Unit tests: `tests/test_limit_sheet.py`

### Config
All limit parameters are in `config/nutrient_limits.yaml` and `config/meal_distribution.yaml`.  
No code changes needed to adjust limits — edit the YAML.

---

## Iteration 4 — CarbMetSim Glucose Simulator ✅

**Adds**: physiological simulation of postprandial glucose for each candidate meal
**Files**: `src/validation/carbmetsim_inputs.py`, `src/validation/simulator.py`, `config/carbmetsim.yaml`

### What changes
- Each candidate meal is simulated through CarbMetSim, a native C++ physiological simulator (not a Java JAR)
- Returns: `peak_glucose`, `glucose_at_60min`, `glucose_at_120min`, `area_under_curve` (incremental AUC), `time_to_peak`, `returns_to_baseline` — each aggregated (mean + SD) across 10 seeds per candidate, since a single seed is one stochastic sample path, not the expected response
- This replaces the simple linear CGM extrapolation as the primary glucose signal for scoring
- The acute CGM trend does not reach the simulator: a 600-tick warm-up converges BGL to a fasting-baseline value (mean CGM reading) before the meal fires. The glucose predictor owns the acute trend; this component owns the meal response

### Prerequisites
- `make` and a C++11 compiler — **on Windows this must be WSL** (a native MinGW build exists but its GCC build has libstdc++ hardening that aborts on a legitimate zero-mean Poisson draw in CarbMetSim's first tick; stock Ubuntu's GCC does not have this problem)
- CarbMetSim built at `carbmetsim/src/carbmetsim` (see `carbmetsim/README.md`)
- No Java or `JAVA_HOME` needed anywhere

### Implementation steps (as built)
1. Map `PatientProfile` + `Meal` into CarbMetSim's four input files (`src/validation/carbmetsim_inputs.py`)
2. Invoke the binary once per seed, bridged through `wsl.exe -d <distro> -- <binary> ...` from Windows Python; `/dev/stdout` streams the WSL-side process's output straight back through the pipe
3. Parse `HumanBody:: BGL` lines, compute per-seed metrics, aggregate mean/SD across all seeds → `SimulationResult`
4. Log every run (foodsfile row, params overrides, per-seed raw metrics, aggregate) to `logs/iter4_runs.jsonl`
5. Tests: `tests/test_simulator.py` — 12 deterministic tests with no subprocess, plus one `@pytest.mark.integration` test against the real binary (skipped when absent)

---

## Iteration 5 — Scoring & Ranking 🔲

**Adds**: weighted clinical score → best meal selection  
**Files to implement**: `src/validation/scoring.py`, `src/validation/validation_pipeline.py`, `src/output/response_formatter.py`

### What changes
- Each passing meal receives a `MealScore` with 7 component scores
- `select_best_meal()` returns the highest-scoring meal (ties broken by glucose impact)
- `recommend_meal()` (the full pipeline stub) is implemented
- Response formatter produces the final structured output including the score summary

### Scoring weights
Defined in `config/scoring_weights.yaml`. Glucose impact is weighted at 0.35 (dominant criterion).

### Response shape (Iteration 5+)
```json
{
  "iteration": "5_full_framework",
  "patient_id": "P001",
  "recommended_meal": { "<best Meal>" },
  "score": { "<MealScore>" },
  "all_candidates": [ "<Meal A>", "<Meal B>", "<Meal C>" ],
  "limits": { "<NutrientLimits>" },
  "glucose_context": { "..." },
  "metadata": { "..." }
}
```

---

## Iteration 6 — Comparative Evaluation 🔲

**Adds**: evaluation report comparing all three configurations  
**Files to implement**: `scripts/evaluate_configs.py`, evaluation notebook

### Configurations compared

| Config | Pipeline |
|---|---|
| C1 — LLM Only | Iteration 1 |
| C2 — LLM + RAG | Iteration 2 |
| C3 — Full Framework | Iteration 5 |

### Evaluation metrics
- Guideline adherence rate (% of meals citing a specific guideline)
- Nutritional compliance rate (% passing the limit sheet)
- Glucose impact score distribution across configurations
- Token cost and latency per configuration
- Human evaluation: dietitian rating of meal quality and appropriateness

### Dataset
Run all three configurations on the same set of 10+ patients. Use the same random seed across runs for comparability.

---

## Budget Map

| Iteration | Component | Budget |
|---|---|---|
| 1 | Input + Glucose + LLM call + Logging | (baseline) |
| 2 | RAG pipeline | $700 |
| 3 | Limit Sheet | $400 |
| 4 | CarbMetSim Simulator | $600 |
| 5 | Scoring Engine | $400 |
| 6 | Comparative Evaluation | $300 |
| **Total** | | **$2,400** |
