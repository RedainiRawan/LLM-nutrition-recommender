# Configuration Reference

All configuration is stored in `config/` as YAML files. No values should be hard-coded in source files.

---

## config/settings.yaml

Main runtime settings for the LLM, RAG pipeline, vector store, and simulator.

```yaml
llm:
  model: "gpt-4o"        # OpenAI model ID
  temperature: 0.7       # Generation randomness (0 = deterministic, 1 = creative)
  max_tokens: 2000       # Maximum tokens in LLM response
  retry_attempts: 3      # How many times to retry on malformed JSON output

embeddings:
  model: "all-MiniLM-L6-v2"    # Sentence-transformer model for guideline indexing (Iteration 2)

reranker:
  model: "BAAI/bge-reranker-v2-m3"   # Cross-encoder reranker (Iteration 2)

rag:
  chunk_size: 512        # Characters per guideline chunk
  chunk_overlap: 50      # Overlap between consecutive chunks
  top_k_retrieval: 10    # Number of chunks retrieved from vector store before reranking
  top_n_rerank: 7        # Number of chunks passed to the prompt after reranking

vector_store:
  type: "chromadb"                   # Options: "chromadb" or "faiss"
  persist_directory: "data/vector_store"

simulator:
  binary_path: "carbmetsim/src/carbmetsim"   # Native C++ binary (Iteration 4) — see config/carbmetsim.yaml
```

CarbMetSim is a native C++ binary, not a JAR — no Java installation is involved. The full simulator config (RAG/SAG mapping, patient-derived params, event schedule, seeds, WSL bridge) lives in `config/carbmetsim.yaml`; see `carbmetsim/README.md` for build instructions.

### Tuning Guide

| Setting | Effect of increasing | Effect of decreasing |
|---|---|---|
| `llm.temperature` | More creative, varied meal suggestions | More consistent, potentially repetitive output |
| `llm.max_tokens` | Longer meal explanations, more components | Risk of truncation |
| `llm.retry_attempts` | More resilient to occasional LLM errors | Faster failure on persistent issues |
| `rag.top_k_retrieval` | Broader guideline coverage | Less noise, faster retrieval |
| `rag.top_n_rerank` | More guideline context in prompt | Larger prompts, higher token cost |
| `rag.chunk_size` | More context per chunk | Harder to retrieve specific facts |

---

## config/nutrient_limits.yaml

Defines how per-meal nutritional limits are computed for each patient. Used in Iteration 3 (Limit Sheet).

```yaml
daily_ratios:
  carbs_pct: 0.50           # 50% of daily calories from carbohydrates (ADA 2019)
  protein_pct: 0.20         # 20% of daily calories from protein
  fat_pct: 0.30             # 30% of daily calories from fat
  fiber_per_1000kcal: 14    # 14g fiber per 1000 kcal (ADA 2019)

quality:
  gi_preference: "low"           # Prefer low-GI foods; medium acceptable
  max_added_sugar_pct: 0.10      # Added sugar < 10% of meal calories
  max_saturated_fat_pct: 0.10    # Saturated fat < 10% of meal energy
  fat_emphasis: "unsaturated"    # Favour mono/polyunsaturated fats for T2DM

condition_modifiers:
  obesity:
    calorie_reduction_pct: 0.15              # Reduce meal calories by 15%
  chronic_kidney_disease:
    protein_reduction_pct: 0.25             # Reduce protein allowance by 25%
    sodium_cap_mg: 1500                     # Hard cap at 1500 mg sodium/day
  hypertension:
    sodium_cap_mg: 1500                     # Hard cap at 1500 mg sodium/day
  cardiovascular_disease:
    saturated_fat_reduction_pct: 0.30       # Reduce saturated fat allowance by 30%
  pregnancy:
    calorie_floor_increase_kcal: 300        # Add 300 kcal/day for foetal requirements
```

### How Limits Are Calculated (Iteration 3)

1. **Daily energy**: estimated from weight and BMI using standard T2DM formulas
2. **Daily macros**: `daily_calories × ratio` (e.g. 50% of 2000 kcal = 1000 kcal from carbs = 250g)
3. **Per-meal fraction**: multiply by the meal distribution factor from `meal_distribution.yaml`
4. **Condition adjustment**: apply modifiers for any active comorbidity (stacking allowed)

---

## config/meal_distribution.yaml

Fraction of daily calories allocated to each meal type. Based on RCT evidence for T2DM meal timing.

```yaml
distribution:
  breakfast: 0.35    # 35% of daily calories
  lunch: 0.20        # 20% of daily calories
  dinner: 0.30       # 30% of daily calories
  snack: 0.15        # 15% of daily calories
```

> **Note**: These fractions sum to 1.0. If the patient requests multiple snacks, divide the snack fraction evenly.

---

## config/scoring_weights.yaml

Weights for the 7-component clinical scoring function. Used in Iteration 5 (Scoring Engine).

```yaml
weights:
  glucose_impact: 0.35        # Primary criterion — postprandial AUC from CarbMetSim
  carb_amount: 0.15           # Total carbohydrate load
  carb_quality: 0.12          # GI category distribution of carb-containing components
  fiber: 0.10                 # Total dietary fiber (inverse of glucose spike)
  protein_quality: 0.08       # Lean protein ratio
  fat_quality: 0.08           # Unsaturated:saturated fat ratio
  safety_constraints: 0.12    # Binary penalty if any limit sheet constraint is violated
```

Total weight: **1.00**

### Rationale

| Criterion | Weight | Clinical basis |
|---|---|---|
| Glucose impact | 0.35 | Postprandial hyperglycemia is the primary driver of T2DM complications |
| Safety constraints | 0.12 | Hard violations (e.g. sodium > 1500 mg for CKD) must be strongly penalised |
| Carb amount | 0.15 | Carbohydrate quantity directly correlates with glucose excursion |
| Carb quality | 0.12 | Low-GI carbs produce slower, lower glucose peaks |
| Fiber | 0.10 | Fiber slows glucose absorption; inversely related to glucose spike |
| Protein & fat quality | 0.08 each | Secondary — important for long-term cardiovascular risk in T2DM |

To change the scoring priorities, edit the weights and re-run the Iteration 5 pipeline. Weights must sum to 1.0.
