# Setup & Installation Guide

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.12+ | Must have pip and venv |
| OpenAI API Key | — | GPT-4o access required |
| `make` + g++ (C++11) | — | Only needed for Iteration 4 (CarbMetSim). **On Windows, use WSL** — see `carbmetsim/README.md` |

---

## Step 1 — Clone / Navigate to the Project

```powershell
cd "c:\Users\mchafiq\Desktop\Rawan project\code\nutrition-recommender"
```

---

## Step 2 — Create the Virtual Environment

The virtual environment was already created during project initialisation. To recreate it if needed:

```powershell
# Create (only needed once)
python -m venv .venv

# Activate (needed every new terminal session)
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run this once:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

## Step 3 — Install Dependencies

```powershell
pip install -r requirements.txt
```

Key packages installed:

| Package | Purpose |
|---|---|
| `openai>=1.0.0` | GPT-4o API client |
| `pydantic>=2.0.0` | Data validation for all models |
| `python-dotenv>=1.0.0` | Load `.env` variables |
| `pyyaml>=6.0` | Read `config/*.yaml` files |
| `numpy>=1.24.0` | CGM trend extrapolation |
| `sentence-transformers>=2.2.0` | RAG embeddings (Iteration 2) |
| `chromadb>=0.4.0` | Vector store (Iteration 2) |
| `pytest>=7.4.0` | Test runner |

---

## Step 4 — Configure Environment Variables

```powershell
copy .env.example .env
```

Open `.env` and fill in:

```env
OPENAI_API_KEY=sk-...           # Required for Iteration 1+
LLM_MODEL=gpt-4o                # Model override (optional)
CHROMA_PERSIST_DIR=./data/vector_store             # Iteration 2 only
LOG_LEVEL=INFO
```

CarbMetSim (Iteration 4) is configured entirely via `config/carbmetsim.yaml` — no `.env` variables needed.

> `.env` is listed in `.gitignore` and will never be committed.

---

## Step 5 — Verify the Setup

```powershell
# Run the unit tests (no API key needed — uses mocks)
python -m pytest tests/test_input_validator.py tests/test_prompt_builder.py tests/test_meal_generator.py -v
```

Expected output: **15 passed**.

---

## Step 6 — Run the Pipeline

```powershell
# Sample patient (built-in)
python scripts/run_pipeline.py

# Custom patient from a JSON file
python scripts/run_pipeline.py --patient path\to\patient.json
```

The pipeline will:
1. Validate the patient profile
2. Predict glucose trend
3. Build the prompt
4. Call GPT-4o and parse 3 candidate meals
5. Write a record to `logs/iter1_runs.jsonl`
6. Print the JSON response to stdout

---

## Step 7 — Build the Vector Store *(Iteration 2 only)*

`data/vector_store/` is gitignored (not committed), so it must be built locally on
every machine after cloning or pulling — including after any change to
`data/chunks/*.jsonl` or to `src/rag/embedder.py`'s `build_embedding_text()`:

```powershell
python scripts/build_index.py
```

This embeds all 456 chunks from `data/chunks/` and stores them in the ChromaDB
vector store at `data/vector_store/` (~1-2 minutes; downloads the BGE embedding
model from HuggingFace on first run only, ~0.5 GB).

To index PDFs directly instead of the pre-chunked JSONL, place PDF files in
`data/guidelines/` and run `python scripts/index_guidelines.py`.

---

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| `AuthenticationError` | Missing or invalid API key | Check `OPENAI_API_KEY` in `.env` |
| `RuntimeError: Failed to generate valid meals` | LLM returned malformed JSON 3 times | Increase `retry_attempts` in `config/settings.yaml` |
| `ValueError: Expected 20 CGM readings` | Patient JSON has wrong number of CGM readings | Provide exactly 20 values (5-min intervals = 100 min of history) |
| `ValueError: Unknown conditions` | Condition not in the supported set | Use one of: `obesity`, `chronic_kidney_disease`, `hypertension`, `cardiovascular_disease`, `pregnancy` |
| `ModuleNotFoundError` | Running outside venv or missing install | Activate `.venv` and re-run `pip install -r requirements.txt` |
