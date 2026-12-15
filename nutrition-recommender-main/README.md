# Personalized Nutrition Recommender for Type 2 Diabetes

A Python research pipeline that combines a patient profile and continuous glucose monitoring (CGM) readings with an LSTM glucose predictor, optional guideline retrieval, LLM meal generation, deterministic safety checks, conditional regeneration, and optional CarbMetSim simulation.

The current application runs through command-line scripts. There is no web server or interface to start.

## Contents

- [Components](#components)
- [Setup from scratch](#setup-from-scratch)
- [Build the guideline index](#build-the-guideline-index)
- [Run recommendations](#run-recommendations)
- [Set up CarbMetSim](#set-up-carbmetsim)
- [Patient input](#patient-input)
- [Configuration](#configuration)
- [Run the model comparison](#run-the-model-comparison)
- [Results and reproducibility](#results-and-reproducibility)
- [Tests and troubleshooting](#tests-and-troubleshooting)

## Components

```text
Patient JSON → validation → LSTM forecast (30/60/90 minutes)
  → optional RAG: query → embed → retrieve → rerank guidelines
  → shared prompt → LLM → parse three meal candidates
  → optional safety gates:
      return passing candidates
      regenerate only if every candidate fails, within the retry budget
  → optional CarbMetSim: simulate final passing meals over configured seeds
  → saved run record, generation history, verdicts and simulator comparison
```

The safe workflow returns a correction outcome when current glucose is at or below the configured hypoglycemia threshold. It performs glucose prediction first, but skips retrieval and meal generation in this case.

Format correction and safety regeneration are separate retry loops. Format correction repairs invalid model output. Safety regeneration creates a new batch only after all parsed candidates fail the deterministic gates.

| Component | Implementation | Responsibility |
|---|---|---|
| Configuration | [src/config.py](src/config.py) | UTF-8 YAML loading and repository-relative paths |
| Patient input | [src/input](src/input) | Patient schema, BMI/current glucose, activity aliases and validation |
| Energy | [src/input/energy.py](src/input/energy.py) | Resting metabolic rate and activity-adjusted daily energy estimate |
| Glucose prediction | [src/glucose/glucose_predictor.py](src/glucose/glucose_predictor.py) | Load saved LSTM/scalers once per process; forecast three horizons |
| Retrieval | [src/rag](src/rag) | BGE embeddings, Chroma storage, condition-domain quotas, reranking and domain coverage floor |
| Generation | [src/generation](src/generation) | Shared prompt, provider selection, JSON parsing and format correction |
| Common workflow | [src/pipeline.py](src/pipeline.py) | Shared raw/safe generation orchestration and response construction |
| RAG workflow | [src/rag/recommend.py](src/rag/recommend.py) | Retrieve guideline context and invoke the common generation workflow |
| Safety | [src/validation](src/validation) | Glucose-aware carbohydrate rules, condition checks, nutrient limits and advisories |
| Simulation | [src/validation/simulator.py](src/validation/simulator.py) | Meal-to-simulator mapping, seed execution, aggregation and iAUC comparison |
| Evaluation | [src/evaluation](src/evaluation) | Independent reference rules, metrics, atomic records and study identity |
| Runners | [scripts](scripts) | Input/provider selection, repeated runs and saved results |

**Implemented:** LSTM inference, curated-JSONL indexing, RAG, two LLM providers, safety checks, conditional regeneration, simulation and saved-result evaluation.

**Unfinished:** weighted clinical scoring, the scored-response formatter, the generic `recommend_meal()` entry point, and PDF parsing/chunking. The simulator's iAUC comparison is separate from the unfinished weighted score. Use the commands below for the implemented paths.

The refactor retains existing prompts, clinical thresholds, model artifacts and selection policies. It removes the previously unused temperature setting; sampling remains at provider defaults. It does not add clinical rules, a nutrition database or study arms.

## Setup from scratch

### 1. Open the source repository

Clone your repository or extract the archive. Open a terminal in the directory containing `requirements.txt`, `src/`, `scripts/` and `config/`.

In the supplied workspace, this is the nested `nutrition-recommender/` directory:

```powershell
cd nutrition-recommender
```

All following commands run from that source root. Create a fresh virtual environment; do not reuse one copied from another machine.

### 2. Create the Python environment

Use **Python 3.12** to match the validated environment. Dependency installation and the first embedding/reranker download require internet access.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

If activation is blocked, invoke the environment's interpreter directly:

```powershell
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m pytest tests -q -m "not integration"
```

Linux / WSL:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

TensorFlow and the PyTorch-based sentence-transformers stack are substantial dependencies. A GPU is optional; CPU execution is supported. This native Windows TensorFlow setup uses CPU.

`requirements.txt` pins direct dependency versions from the validated environment. Also export `python -m pip freeze` alongside a study to preserve its transitive dependencies.

### 3. Configure credentials

Windows:

```powershell
Copy-Item .env.example .env
```

Linux:

```bash
cp .env.example .env
```

Edit the project-root `.env`:

```dotenv
OPENAI_API_KEY=your-openai-key
OPENROUTER_API_KEY=your-openrouter-key
```

Only the provider being called needs a valid key. Existing environment variables take precedence over `.env`. Never commit this file.

Offline tests, plan validation, retrieval and saved-result analysis do not call an LLM. Recommendation commands and evaluation commands with `--execute` make paid calls. The combined comparison runner also executes paid calls.

### 4. Check predictor artifacts

Keep all three supplied files in `models/`:

| File | Purpose |
|---|---|
| `lstm_glucose_model.keras` | Saved bidirectional LSTM |
| `standard_scaler_transformer.pkl` | Input feature transformation |
| `y_standard_scaler.pkl` | Output inverse transformation |

Training is not part of application setup. Only load artifacts from a trusted copy.

The supplied scalers were serialized with scikit-learn 1.8.0; the validated runtime uses 1.9.0 and emits version warnings. The evaluation runner records these warnings. Preserve them when reproducing earlier experiments rather than silently regenerating the artifacts.

### 5. Verify offline execution

```powershell
python -m pytest tests -q -m "not integration"
python scripts/run_safety_evaluation.py --scenario E01 --runs 1
python scripts/run_llm_only.py --scenario E01 --runs 1
```

The last two commands validate plans only: `--execute` is absent. Their overall counts describe all 33 manifest scenarios; a subsequent line reports the selected subset.

To verify real LSTM inference without an API call:

```powershell
python -c "import json; from src.input.patient_profile import PatientProfile; from src.glucose.glucose_predictor import predict; p=PatientProfile(**json.load(open('data/sample_patient.json'))); print(predict(p).model_dump_json())"
```

## Build the guideline index

Required for RAG recommendations and retrieval evaluation. Raw iteration-1 recommendations do not need an index.

The curated chunks are supplied under `data/chunks/*.jsonl`. Build and inspect the index:

```powershell
python scripts/build_index.py
python scripts/smoke_query.py
python scripts/smoke_retrieve.py
```

The first build downloads the configured embedding model; the first reranking call downloads the reranker. Later runs use local model caches.

The indexer **replaces the configured collection** and writes a build summary to `logs/index_build.jsonl`. Rebuild after changing the corpus, embedding model or embedding-text construction. Vector-store files are ignored by Git and must be generated on a fresh checkout.

`scripts/index_guidelines.py` is now a compatibility alias for this curated-JSONL index builder. It does not activate the unfinished PDF-ingestion path.

Evaluate retrieval without meal generation:

```powershell
python scripts/evaluate_retrieval_tags_fixed.py --output-dir results/retrieval_tag_eval
```

Outputs include retrieved passages, per-case metrics, aggregate CSVs and `automated_report.md`. This measures metadata/tag alignment, not clinical correctness of the guideline text.

## Run recommendations

| Mode | Command | Index? | Simulator? |
|---|---|---|---|
| Raw LLM baseline with LSTM context | `python scripts/run_pipeline.py --patient data/sample_patient.json` | No | No |
| Raw RAG baseline with LSTM context | `python scripts/run_recommend_iter2.py --patient data/sample_patient.json` | Yes | No |
| Generation + safety + regeneration | `python scripts/new_run_safety_layer.py --iteration 1 --patient data/sample_patient.json` | No | No |
| RAG + safety + regeneration | `python scripts/new_run_safety_layer.py --iteration 2 --patient data/sample_patient.json` | Yes | No |
| RAG + safety + regeneration + simulation | `python scripts/new_run_safety_layer_with_simulator.py --iteration 2 --patient data/sample_patient.json` | Yes | Yes |

Raw baselines intentionally return unfiltered candidates. Use the safety runners for deterministic filtering.

The `new_run_*` safety runners accept `--show-raw` to print the complete JSON and `--max-regenerations 2` to set the safety retry budget explicitly. They save full runs under `results/safety_runs/` and print the output path.

Use the repeated evaluation runners described below for explicit provider selection and structured study outputs.

To inspect retrieval alone, including the sample patient's glucose context:

```powershell
python scripts/run_retrieve_only.py
```

## Set up CarbMetSim

Skip this section if simulation is disabled.

CarbMetSim is a native C++ executable, not a JAR. Linux invokes it directly. Windows Python invokes it through Ubuntu/WSL. Simulator patient ages must be **20–79**, narrower than the general input schema.

### Windows: prepare WSL once

From administrator PowerShell:

```powershell
wsl --install -d Ubuntu
```

Restart if requested and launch Ubuntu to complete account setup. Check the registered distro:

```powershell
wsl -l -v
```

Inside Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git
```

Navigate to the project's `carbmetsim/` directory. Windows drives are available under `/mnt/c/...`; quote paths containing spaces.

### Ubuntu / Linux: build and validate

From the project's `carbmetsim/` directory:

```bash
git clone https://github.com/mukulgoyalmke/CarbMetSim.git src
cd src
make
```

The executable must be at `carbmetsim/src/carbmetsim` relative to the Python source root. If the source checkout already exists, inspect it rather than cloning over it.

From the simulator source directory, run the authors' validation case:

```bash
cd conf_files_and_scripts/validation_meal_event
../../carbmetsim Food.txt Exercise.txt ParamsDiab.txt Events.txt seed42 /dev/stdout | grep -c "HumanBody:: BGL"
```

Expected count: **1080**.

Back at the Python project root:

```powershell
python -m pytest tests/test_simulator.py -q -m integration
```

Check `config/carbmetsim.yaml`: the Windows distro must match `wsl -l -v`. Keep the seed list, warm-up, observation windows and parameter mapping fixed within an experiment.

The wrapper reports seed-aggregated peak glucose, iAUC, time to peak, glucose at 60/120 minutes and a baseline-return diagnostic. Safe workflows simulate only passing candidates. The simulator cannot represent every nutrient checked by the safety layer, and simulated responses do not establish clinical efficacy.

See [carbmetsim/README.md](carbmetsim/README.md) for build details and [docs/simulator_usage.md](docs/simulator_usage.md) for application inputs and outputs.

## Patient input

Start with [data/sample_patient.json](data/sample_patient.json):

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
  "allergies": [],
  "cgm_readings": [140, 142, 145, 148, 150, 148, 146, 145, 144, 143,
                   142, 141, 140, 140, 139, 138, 137, 136, 135, 145],
  "requested_meal_type": "lunch",
  "physical_activity_level": "active"
}
```

| Field | Format |
|---|---|
| `patient_id` | Identifier string |
| `age`, `diabetes_duration`, `smoking_years` | Integer years |
| `gender` | `male` or `female` |
| `weight`, `height` | Positive kilograms and centimetres |
| `conditions` | `obesity`, `chronic_kidney_disease`, `hypertension`, `cardiovascular_disease`, `pregnancy`; empty list allowed |
| `allergies` | List of allergy names, matched with configured aliases |
| `cgm_readings` | Exactly 20 readings in mg/dL, at 5-minute intervals, oldest first |
| `requested_meal_type` | `breakfast`, `lunch`, `dinner`, `snack` |
| `physical_activity_level` | `sedentary`, `low_active`, `active`, `very_active`; defaults to `sedentary` |

Legacy aliases normalize to the canonical categories: `lightly_active → low_active`, `moderately_active → active`, `extra_active → very_active`. BMI and current glucose are computed from the profile and the last CGM reading.

Nutrition values are currently supplied by the LLM rather than an independent food-composition database. Aggregate meal nutrition is not reconciled against component sums. Keep this limitation explicit when interpreting safety-rule results.

## Configuration

| File | Controls |
|---|---|
| [config/settings.yaml](config/settings.yaml) | Provider/model/base URL/token parameter, format attempts, embedding/reranker, corpus/index paths and retrieval pool/top-k |
| [config/signals.yaml](config/signals.yaml) | Query signals, domain priority and deterministic signal rotation |
| [config/safety_limits.yaml](config/safety_limits.yaml) | Glucose rules, condition restrictions, energy estimates and nutrient/advisory policy |
| [config/meal_distribution.yaml](config/meal_distribution.yaml) | Daily-to-meal allocation |
| [config/allergy_aliases.yaml](config/allergy_aliases.yaml) | Allergy matching |
| [config/pregnancy_unsafe_terms.yaml](config/pregnancy_unsafe_terms.yaml) | Pregnancy food-term checks |
| [config/carbmetsim.yaml](config/carbmetsim.yaml) | Executable/distro, timeout, mapping, schedule, windows, activity mapping and seeds |
| [config/model_comparison.yaml](config/model_comparison.yaml) | Providers, scenarios, repetitions, regeneration and simulation policy |
| [config/llm_pricing.yaml](config/llm_pricing.yaml) | Estimated provider token prices |
| [config/evaluation/reference_safety_rules.json](config/evaluation/reference_safety_rules.json) | Independent reference evaluator |

Configured provider labels are `openai` and `openrouter`, currently using model strings `gpt-5.1` and `meta-llama/llama-4-maverick`. These are repository settings, not a guarantee of remote availability. Check account access and prices before a live study. Estimated cost can differ from provider billing.

Hard rejection rules and advisories are separate. Sodium, fiber and the pregnancy daily-carbohydrate advisory do not independently reject meals. Read the configuration and recorded verdicts rather than treating every displayed target as a hard limit.

## Run the model comparison

The four documented arms are raw GPT, raw Llama, the complete implemented pipeline with GPT, and the same pipeline with Llama. “Complete” means RAG + safety + regeneration + simulation; it excludes the unfinished weighted scorer.

### Pilot

Validate without calling a provider:

```powershell
python scripts/run_llm_only.py --provider openai --scenario E01 --runs 1
python scripts/run_safety_evaluation.py --provider openai --scenario E01 --runs 1
```

Run one case per arm into a separate pilot directory:

```powershell
python scripts/run_llm_only.py --provider openai --scenario E01 --runs 1 --execute --output-dir results/pilot/llm_only/raw_openai
python scripts/run_llm_only.py --provider openrouter --scenario E01 --runs 1 --execute --output-dir results/pilot/llm_only/raw_openrouter
python scripts/run_safety_evaluation.py --provider openai --scenario E01 --runs 1 --execute --output-dir results/pilot/pipeline/raw_openai
python scripts/run_safety_evaluation.py --provider openrouter --scenario E01 --runs 1 --execute --output-dir results/pilot/pipeline/raw_openrouter
python scripts/compute_model_comparison_metrics.py --results-root results/pilot/pipeline --providers openai openrouter --output-dir results/pilot/comparison
```

Add `--skip-simulation` to both pipeline commands for a generation/safety pilot without CarbMetSim. Its iAUC outcome will be unavailable. Keep simulation-disabled runs separate from simulation-enabled studies.

### Full repeated study

For raw baselines, omit `--scenario E01`, use `--runs 3` and select a fresh output directory. By default this covers the 30 generation-eligible scenarios.

For the two pipeline arms, edit `config/model_comparison.yaml`:

```yaml
providers: [openai, openrouter]
patients: null
runs_per_patient: 3
iteration: 2
max_regenerations: 2
skip_simulation: false
resume: true
```

Execute:

```powershell
python scripts/run_model_comparison.py
```

This combined runner executes the two pipeline providers and aggregates their metrics. It does not run the raw baseline arms. The checked-in config starts with `patients: [E01]`; `null` selects all manifest cases, including hypoglycemia workflow checks.

Per pipeline provider, all 33 scenarios × 3 repetitions produce 99 workflow runs: 90 generation runs plus 9 hypoglycemia checks. The generation runs produce 270 initial meal candidates before safety retries.

The combined runner uses the default provider directories. For explicit study separation, invoke the individual runners with `--output-dir`. Use a fresh study directory when changing a pilot into a full run.

## Results and reproducibility

| Output | Default path |
|---|---|
| Raw baseline runs | `results/llm_only/raw_<provider>/<scenario>_run<NN>.json` |
| Pipeline runs | `results/safety_evaluation/raw_<provider>/<scenario>_run<NN>_iteration<N>.json` |
| Provider study metadata | Beside each provider output directory |
| Comparison JSON/table | `results/model_comparison/comparison_report.json` and `.txt` |
| Generation logs | `logs/iter1_runs.jsonl`, `logs/iter2_runs.jsonl` |
| Simulator seed detail | `logs/iter4_runs.jsonl` |
| Simulator comparison | `logs/iter4_comparisons.jsonl` |

Completed baseline records contain prompts, raw output, parsed candidates, split usage and format-correction responses. Safe records also retain every safety attempt. Token totals include recorded invalid responses that triggered format correction. Provider-internal retries with no returned usage cannot be reconstructed.

Pipeline wrappers record complete workflow time and separate pipeline/simulation timing. Comparison reports distinguish workflow latency from generation latency. First-run model loading is included when it occurs inside the timed run; subsequent runs benefit from model caches.

The six pipeline outcomes are:

1. **Initial safe meal rate:** passing initial candidates / all initial candidates.
2. **Final safe meal rate:** passing candidates in the last batch / all last-batch candidates.
3. **Regeneration count/rate:** generation runs needing more than one safety attempt.
4. **Mean initial violations:** initial violation count / initial candidate count.
5. **Mean final safe-meal iAUC:** mean over simulated final survivors, with simulated-meal count.
6. **Operational efficiency:** workflow/generation latency, token use and estimated cost.

Hypoglycemia checks do not enter meal-generation denominators. The comparison script evaluates pipeline outputs; raw baselines have no safety verdicts or simulation outcomes.

### Resume

Both repeated-run scripts support `--resume`, `--overwrite` and `--continue-on-error`. Resume skips only completed records matching the current experiment fingerprint.

The fingerprint covers scenarios/repetitions, relevant source/config/input files, supplied model/corpus/template artifacts, the simulator binary when present, Python and key package versions, and run policy. Credentials are excluded. Existing records without fingerprints cannot be resumed as new refactored runs.

JSON records are written atomically. Metadata from another study is not silently replaced. Comparison aggregation rejects unresolved failures, duplicates, mixed fingerprints, incomplete fingerprinted studies and unmatched provider pairs. Historical outputs remain readable but lack the stronger completeness guarantees of new records.

Keep code/config fixed throughout a study. Changed experiments need a fresh output directory. Archive the run JSONs, metadata, environment export, corpus/model provenance and simulator source commit. File hashes alone do not pin remotely downloaded embedding/reranker revisions.

### Offline safety analysis

```powershell
python scripts/analyze_safety_evaluation.py --input results/safety_evaluation/raw_openai --output results/safety_evaluation/analysis_openai
python scripts/run_safety_sensitivity.py --input results/safety_evaluation/raw_openai --output results/safety_evaluation/sensitivity_openai
python scripts/select_dietitian_sample.py --input results/safety_evaluation/analysis_openai/initial_meal_records.jsonl --output results/safety_evaluation/dietitian_review_openai
```

Analyze each provider separately. For supplied historical data, use `--input results/safety_evaluation/final_raw_v25_replayed` and a separate analysis directory. Replayed verdicts are not newly generated model responses.

Reference-rule agreement measures compliance with the reference definitions. It does not independently verify food composition or clinical outcomes.

## Tests and troubleshooting

Offline checks:

```powershell
python -m pytest tests -q -m "not integration"
```

Real simulator integration after building:

```powershell
python -m pytest tests/test_simulator.py -q -m integration
```

Offline tests mock providers and do not download models. They cover inputs, energy, prompts, safety gates/retries, pipeline contracts, simulator mapping, study resume and metric integrity. Weighted-scoring tests are intentionally skipped while that layer is unfinished.

| Problem | Action |
|---|---|
| Import failure / wrong interpreter | Check `python --version`; activate the environment or invoke `./.venv/Scripts/python.exe` |
| Authentication failure | Set the key for the selected provider in project-root `.env` or the environment |
| Missing Chroma collection | Check corpus/configuration, then run `scripts/build_index.py` |
| Embedding/reranker download failure | Check network/cache access and complete downloads before the study |
| Missing predictor artifacts | Restore all three files under `models/` |
| Scaler version warnings | Preserve warnings and validate artifact/runtime compatibility before changing versions |
| WSL access denied | Check `wsl -l -v` from a normal terminal and verify Ubuntu access |
| Missing simulator | Build the configured executable inside Ubuntu/Linux |
| Unsupported simulator age | Use a simulator-eligible profile or explicitly disable simulation |
| Incompatible resume metadata | Preserve existing outputs and start the changed study in a new directory |
| Missing/failed comparison runs | Finish the paired study rather than silently dropping failures |
| pytest temporary-directory access denied | Run with access to a writable temporary directory; sandbox permissions may need separate handling |

```text
config/        Runtime settings and independent reference rules
data/          Examples, curated chunks and evaluation scenarios
models/        Saved LSTM/scalers
src/           Application components
scripts/       Indexing, recommendation and evaluation commands
tests/         Offline tests and simulator integration
carbmetsim/    Setup notes, parameter template and ignored source/build
results/       Study records and analyses
logs/          Component diagnostics
docs/          Detailed notes and historical iteration documentation
```

Use this README as the current run guide. Historical iteration notes may describe superseded paths or unfinished features.
