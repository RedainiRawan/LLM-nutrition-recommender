# System Architecture

---

## High-Level Data Flow

```
Patient Input (PatientProfile + CGM readings)
        │
        ▼
┌─────────────────────┐
│  1. Input Validator  │  — checks conditions, CGM length, BMI
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  2. Glucose          │  — linear CGM trend → t+30/60/90 predictions
│     Predictor        │
└─────────┬───────────┘
          │
          ├──────────────────────────────────────────┐
          ▼                                          ▼
┌─────────────────────┐                  ┌──────────────────────┐
│  3. RAG Pipeline     │  (Iteration 2)  │  (empty in Iter 1)   │
│  query → retrieve    │                 │  guidelines = []      │
│  → rerank            │                 └──────────┬───────────┘
└─────────┬───────────┘                             │
          └──────────────────┬──────────────────────┘
                             ▼
                  ┌─────────────────────┐
                  │  4. Prompt Builder   │  — assembles 6-section prompt
                  └─────────┬───────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  5. Meal Generator   │  — GPT-4o call, JSON parse,
                  │     (LLM)            │    retry on malformed output
                  └─────────┬───────────┘
                             │  3 candidate meals (A, B, C)
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
     ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
     │  Meal A      │ │  Meal B      │ │  Meal C      │
     └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
            └────────────────┼────────────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  6. Limit Sheet      │  (Iteration 3) — nutrient
                  │     Validation       │  bounds per patient/meal type
                  └─────────┬───────────┘
                             │  passing meals only
                             ▼
                  ┌─────────────────────┐
                  │  7. CarbMetSim       │  (Iteration 4) — postprandial
                  │     Simulator        │  glucose simulation per meal
                  └─────────┬───────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  8. Scoring Engine   │  (Iteration 5) — weighted
                  │                      │  clinical score → best meal
                  └─────────┬───────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  9. Response         │  — structured JSON output
                  │     Formatter        │
                  └─────────────────────┘
```

---

## Component Descriptions

### Component 1 — Input Validator
**File**: [src/input/input_validator.py](../src/input/input_validator.py)

Validates every field of the `PatientProfile` before any computation begins:
- Conditions must be a subset of the 5 supported comorbidities
- CGM readings array must contain exactly 20 values (100 minutes at 5-min intervals)
- Requested meal type must be one of: breakfast, lunch, dinner, snack
- BMI is cross-checked against `weight / (height/100)²` — mismatches are logged as warnings but not auto-corrected

---

### Component 2 — Glucose Predictor
**File**: [src/glucose/glucose_predictor.py](../src/glucose/glucose_predictor.py)

Estimates postprandial glucose at three time horizons using CGM trend extrapolation:
- Takes the last 5 readings (25 minutes of history)
- Fits a linear regression to estimate slope (mg/dL per minute)
- Projects forward 30, 60, and 90 minutes
- Clamps output to physiological range [40, 400] mg/dL

Returns a `GlucosePrediction(glucose_30min, glucose_60min, glucose_90min)`.

> **Future**: Replace with the full external glucose prediction model once integrated (see `src/glucose/README.md`).

---

### Component 3 — RAG Pipeline *(Iteration 2)*
**File**: [src/rag/](../src/rag/)

Not yet implemented. Will retrieve relevant passages from 11–15 clinical guideline PDFs using:
- Query construction from patient signals (glucose status, conditions, meal type)
- Sentence-transformer embeddings (`all-MiniLM-L6-v2`)
- ChromaDB vector store
- Cross-encoder reranker (`BAAI/bge-reranker-v2-m3`)
- Returns top 7 guideline chunks passed to the prompt builder

---

### Component 4 — Prompt Builder
**File**: [src/generation/prompt_builder.py](../src/generation/prompt_builder.py)

Assembles a structured prompt with 6 sections (in order):

| # | Section | Always included? |
|---|---|---|
| 1 | System role (dietitian persona) | Yes |
| 2 | Patient data block | Yes |
| 3 | Glucose context + status label | Yes |
| 4 | Cultural constraint (Saudi cuisine) | Yes |
| 5 | Relevant clinical guidelines | Only when `guidelines != []` |
| 6 | Output format instructions + JSON schema | Yes |

The `guidelines` parameter defaults to `[]` in Iteration 1. The same function signature is used in Iteration 2 with real RAG chunks passed in.

Glucose status labels:
- `< 70 mg/dL` → **hypoglycemia**
- `70–180 mg/dL` → **normal**
- `> 180 mg/dL` → **hyperglycemia**

---

### Component 5 — Meal Generator
**File**: [src/generation/meal_generator.py](../src/generation/meal_generator.py)

Calls GPT-4o with `response_format={"type": "json_object"}` to guarantee valid JSON output.

Retry logic:
1. Sends the prompt on the first attempt
2. On failure (malformed JSON, wrong number of meals, Pydantic validation error): appends a corrective message to the conversation and retries
3. Retries up to `llm.retry_attempts` times (default: 3, set in `config/settings.yaml`)
4. Raises `RuntimeError` after all retries are exhausted

Returns a `MealGenerationResult` containing:
- `meals` — list of 3 validated `Meal` Pydantic objects
- `raw_output` — the raw JSON string from the API
- `tokens` — prompt/completion/total token counts
- `latency_ms` — end-to-end call latency
- `model` — model name used

---

### Component 6 — Limit Sheet *(Iteration 3)*
**File**: [src/validation/limit_sheet.py](../src/validation/limit_sheet.py)

Not yet implemented. Will calculate per-patient, per-meal-type nutritional bounds by:
1. Computing daily energy from weight/BMI
2. Splitting into macros using `config/nutrient_limits.yaml` ratios
3. Applying meal fraction from `config/meal_distribution.yaml`
4. Adjusting for active comorbidities (e.g. CKD reduces protein by 25%, hypertension caps sodium at 1500 mg)

---

### Component 7 — CarbMetSim Glucose Simulator *(Iteration 4)*
**Files**: [src/validation/carbmetsim_inputs.py](../src/validation/carbmetsim_inputs.py), [src/validation/simulator.py](../src/validation/simulator.py)

Invokes CarbMetSim — a native C++ physiological simulator, not a JAR — as a subprocess to simulate postprandial glucose response for each candidate meal. Runs 10 seeds per candidate (one seed is a stochastic sample path, not the expected response) and returns the mean and SD of peak glucose, incremental AUC, time-to-peak, glucose at 60/120 min, and whether glucose returns to baseline within 4 hours (logged as a diagnostic only — it does not feed scoring).

**Windows note**: CarbMetSim has no reliable native Windows build in this project — an MSYS2-built GCC 16 aborts on a legitimate zero-mean `std::poisson_distribution` draw in the simulator's first tick, due to libstdc++ hardening enabled by that toolchain's default build. Stock Ubuntu GCC does not have this problem. `simulator.py` therefore always invokes the compiled binary through `wsl.exe`, even from Windows Python — see `carbmetsim/README.md` for the build and invocation details.

**What the simulator cannot see**: sodium, fiber (except via the carbs-fiber subtraction), saturated fat, added sugar, calories, and meal identity are all invisible to CarbMetSim — its foodsfile interface is only RAG, SAG, protein, fat and grams. Those remain the limit sheet's and the scorer's responsibility; the 0.35 glucose weight in `scoring_weights.yaml` does not cover them.

**Acute CGM trend is also invisible**: CarbMetSim's mandatory 600-tick warm-up converges BGL to `baseGlucoseLevel_` (a fasting-baseline value derived from the *mean* CGM reading, not the momentary one) before the meal ever fires. This is a division of labour, not a defect — the LSTM glucose predictor owns the acute trajectory, this component owns the meal response.

---

### Component 8 — Scoring Engine *(Iteration 5)*
**File**: [src/validation/scoring.py](../src/validation/scoring.py)

Not yet implemented. Will score each candidate meal using 7 weighted clinical criteria defined in `config/scoring_weights.yaml`. Glucose impact has the highest weight (0.35). The highest-scoring meal that passes the limit sheet gate is selected as the recommendation.

---

## Module Dependency Map

```
scripts/run_pipeline.py
    └── src/pipeline.py
            ├── src/input/input_validator.py
            │       └── src/input/patient_profile.py
            ├── src/glucose/glucose_predictor.py
            │       └── src/input/patient_profile.py
            ├── src/generation/prompt_builder.py
            │       ├── src/input/patient_profile.py
            │       └── src/glucose/glucose_predictor.py
            ├── src/generation/meal_generator.py
            │       └── src/generation/meal_schema.py
            └── src/logging_utils.py
                    ├── src/input/patient_profile.py
                    ├── src/glucose/glucose_predictor.py
                    └── src/generation/meal_schema.py
```

---

## Directory Structure

```
nutrition-recommender/
├── config/                    # YAML configuration files
│   ├── settings.yaml          # LLM, RAG, simulator settings
│   ├── nutrient_limits.yaml   # Macronutrient ratios and condition modifiers
│   ├── scoring_weights.yaml   # Clinical scoring weights
│   └── meal_distribution.yaml # Meal calorie fraction per meal type
├── data/
│   ├── guidelines/            # Clinical guideline PDFs (not committed)
│   ├── embeddings/            # Cached sentence embeddings (not committed)
│   └── vector_store/          # ChromaDB vector store (not committed)
├── docs/                      # This documentation
├── logs/                      # JSONL run logs (not committed)
├── scripts/
│   ├── run_pipeline.py        # CLI entry point
│   ├── index_guidelines.py    # One-time guideline indexing (Iteration 2)
│   └── evaluate_configs.py    # Comparative evaluation runner (Iteration 6)
├── src/
│   ├── pipeline.py            # Main orchestrator
│   ├── logging_utils.py       # JSONL run logger
│   ├── input/                 # PatientProfile + validator
│   ├── glucose/               # Glucose predictor
│   ├── generation/            # Prompt builder, LLM caller, meal schemas
│   ├── rag/                   # RAG pipeline (Iteration 2)
│   ├── validation/            # Limit sheet, simulator, scoring (Iterations 3–5)
│   └── output/                # Response formatter
├── tests/                     # Pytest test suite
├── carbmetsim/                # CarbMetSim native C++ source/binary and setup (Iteration 4)
├── .env.example               # Environment variable template
├── requirements.txt           # Python dependencies
└── README.md                  # Project overview
```
