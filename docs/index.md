# Personalized Real-Time Nutrition Recommender for Type 2 Diabetes
## Project Documentation

---

## Overview

This system generates culturally appropriate, clinically validated meal recommendations for patients with Type 2 Diabetes Mellitus (T2DM). It combines real-time CGM (Continuous Glucose Monitor) data, an LLM (GPT-4o), RAG-retrieved clinical guidelines, a nutrient limit sheet, a glucose simulator (CarbMetSim), and a weighted clinical scoring engine to produce personalized meal candidates.

The project is structured as **six sequential iterations**, each adding one major component. This allows a comparative evaluation between configurations (LLM-only vs. LLM+RAG vs. full framework).

---

## Documentation Index

| Document | Contents |
|---|---|
| [architecture.md](architecture.md) | Full system design, component map, data flow |
| [setup.md](setup.md) | Installation, environment setup, first run |
| [running_the_pipeline.md](running_the_pipeline.md) | **How to run Iteration 1 and Iteration 2** — commands, input format, expected output |
| [iteration1.md](iteration1.md) | Iteration 1 (LLM-only) — pipeline detail, prompt structure, log format |
| [iteration2_documentation.md](iteration2_documentation.md) | Iteration 2 (LLM + RAG) — retrieval architecture, file-by-file reference, script guide |
| [RAG_pipeline_overview.md](RAG_pipeline_overview.md) | RAG deep-dive — how the vector store was built, how retrieval works step by step with a P001 worked example, embedder/reranker/vector store details |
| [iteration2_problems_solving.md](iteration2_problems_solving.md) | Both pipelines explained step by step, the domain-mixing retrieval bug that was flagged, the fix, and commands to test each part + view logs |
| [data_schemas.md](data_schemas.md) | All Pydantic models: PatientProfile, Meal, GlucosePrediction, log format |
| [configuration.md](configuration.md) | `settings.yaml`, `nutrient_limits.yaml`, `scoring_weights.yaml` reference |
| [roadmap.md](roadmap.md) | Remaining iterations and component budget map |

---

## Quick Start

```powershell
# 1. Activate the virtual environment
cd "nutrition-recommender"
.\.venv\Scripts\Activate.ps1

# 2. Add your OpenAI API key (skip if .env already exists)
copy .env.example .env
# Edit .env: set OPENAI_API_KEY=sk-...

# 3. Run Iteration 1 (LLM only)
python scripts/run_pipeline.py

# 4. Run Iteration 2 (LLM + RAG)
python scripts/smoke_recommend.py

# 5. Run with a custom patient (Iteration 1)
python scripts/run_pipeline.py --patient path\to\patient.json

# 6. View and compare logs
python scripts/view_logs.py --compare

# 7. Run unit tests
python -m pytest tests/ -v
```

See [running_the_pipeline.md](running_the_pipeline.md) for full command reference, input format, and expected output for both iterations.

---

## System Status

| Iteration | Component | Status |
|---|---|---|
| 1 — LLM Only | Input validation, glucose prediction, prompt builder, LLM call, logging | ✅ Complete |
| 2 — LLM + RAG | Query builder, BGE embedder, ChromaDB vector store, cross-encoder reranker, safety floor | ✅ Complete |
| 3 — Limit Sheet | Patient/meal-specific nutrient bounds + hard-gate filter | 🔲 Pending |
| 4 — Simulator | CarbMetSim (native C++) subprocess wrapper for postprandial glucose | ✅ Complete |
| 5 — Scoring | Weighted clinical ranking, best-meal selection | 🔲 Pending |
| 6 — Evaluation | Comparative report across all three configurations | 🔲 Pending |
