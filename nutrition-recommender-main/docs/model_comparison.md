# GPT vs. Llama 4 Maverick — Model Comparison

**What this is:** four arms, run over the same 30 generation-eligible patient
cases (`data/evaluation/safety_scenarios/E01`–`E30`, the manifest already
used for the Safety Layer evaluation), 3 runs per patient, 3 initial
candidate meals per run:

1. **Meal from only GPT** — prompt straight to GPT, nothing else: no RAG, no
   Safety Layer, no regeneration, no CarbMetSim.
2. **Meal from only Llama** — same, with Llama 4 Maverick.
3. **Meal from the whole pipeline with GPT** — full production path: RAG
   retrieval/context, Safety Layer, regeneration on all-rejected, CarbMetSim
   on the final PASS candidates.
4. **Meal from the whole pipeline with Llama** — same, with Llama 4
   Maverick.

Within each pair, **only the LLM changes** — arms 1↔2 are identical except
the model; arms 3↔4 are identical except the model. The six comparison
metrics (below) are computed from arms 3/4 (the whole-pipeline arms), since
they depend on Safety Layer verdicts and CarbMetSim results that arms 1/2
don't produce. Arms 1/2 exist as a raw baseline — what the model outputs
completely unfiltered — that you can read directly (prompt, raw output,
tokens, latency) from their saved run files without any downstream
processing in the way.

This is Rawan's spec from her supervisor (2026-08-30): compare GPT against
Llama 4 Maverick on six metrics — Initial Safe Meal Rate, Final Safe Meal
Rate, Regeneration Count/Rate, Mean Initial Safety Violations, Mean iAUC of
Final Safe Meals, and Operational Efficiency (latency/tokens/cost) — plus the
raw LLM-only baseline arms added afterward.

---

## What changed in the codebase

Nothing about the production pipeline's *default* behavior changed — GPT
stays the default model everywhere. What's new:

| File | What's new |
|---|---|
| `config/settings.yaml` | `llm.providers.openai` and `llm.providers.openrouter` (Llama 4 Maverick), selected by `llm.active_provider` (still `openai`) unless a caller asks for a specific one. |
| `src/generation/meal_generator.py` | `generate_meals(prompt, provider=...)` — optional param, every production call site omits it. |
| `src/pipeline.py`, `src/rag/recommend.py` | thread `provider=` through to `generate_meals`; unchanged when omitted. |
| `scripts/run_safety_evaluation.py` | new `--provider` flag (writes to `raw_<provider>/` so the two arms never collide) and a new CarbMetSim simulation stage on the final PASS candidates (this script didn't simulate before). This is the **whole-pipeline** arm (3 and 4). |
| `scripts/run_llm_only.py` | **new.** The raw baseline arm (1 and 2) — prompt straight to `generate_meals()`, no RAG/safety/regeneration/simulation. |
| `scripts/compute_model_comparison_metrics.py` | **new.** Aggregates both providers' whole-pipeline runs into the 6 metrics. |
| `scripts/run_model_comparison.py` | **new.** Config-driven one-command runner for the whole-pipeline arms (3 and 4) — reads `config/model_comparison.yaml` and runs both providers + the metrics script for you. |
| `config/model_comparison.yaml` | **new.** Edit this to choose providers, patient subset, runs per patient for the whole-pipeline arms — no CLI flags needed. |
| `config/llm_pricing.yaml` | **new.** USD/1M-token pricing used for the cost metric — filled in from a 2026-09-10 web check (see caveat below). |
| `.env` / `.env.example` | `OPENROUTER_API_KEY` added. |

Both providers were smoke-tested end to end (generation → Safety Layer →
CarbMetSim simulation → saved JSON) before being handed off — including one
live OpenRouter/Llama 4 Maverick call that worked on the first attempt with
no compatibility issues.

---

## The 4 pipelines — how to run each, and where its results land

**Start small first.** `config/model_comparison.yaml` currently has
`patients: [E01]` on purpose — run everything once against that single
patient, look at the results, confirm they look right, *then* switch it to
`patients: null` (= all 30) for the real run. This avoids burning API spend
on a mistake across all 30 patients. The same idea applies to arms 1/2:
pass `--scenario E01` first before running all 30.

### 1. Prompt → GPT only

No RAG, no Safety Layer, no regeneration, no CarbMetSim — just the prompt
sent to GPT and its 3 candidate meals back.

**Run:**
```bash
python scripts/run_llm_only.py --provider openai --scenario E01 --runs 3 --execute
# once confirmed, drop --scenario E01 to run all 30 patients
python scripts/run_llm_only.py --provider openai --runs 3 --execute
```

**Results:**
- One JSON file per patient×run: `results/llm_only/raw_openai/<scenario>_run<NN>.json` — prompt, raw LLM output, the 3 candidate meals, tokens, latency. No safety or simulation fields.
- Run provenance (git commit, model, run settings): `results/llm_only/study_metadata_llm_only_openai.json`

### 2. Prompt → Llama only

Same as arm 1, with Llama 4 Maverick.

**Run:**
```bash
python scripts/run_llm_only.py --provider openrouter --scenario E01 --runs 3 --execute
# once confirmed, drop --scenario E01 to run all 30 patients
python scripts/run_llm_only.py --provider openrouter --runs 3 --execute
```

**Results:**
- `results/llm_only/raw_openrouter/<scenario>_run<NN>.json` — same structure as arm 1.
- `results/llm_only/study_metadata_llm_only_openrouter.json`

### 3 & 4. Whole pipeline (RAG + Safety Layer + regeneration + CarbMetSim simulator) — GPT and Llama

Both are driven by `config/model_comparison.yaml`, not separate flags per
model. Current config:

```yaml
providers: [openai, openrouter]
patients: [E01]          # start here; switch to null (= all 30) for the real run
runs_per_patient: 3
iteration: 2              # 2 = LLM + RAG, the production path
max_regenerations: 2
skip_simulation: false    # must be false to get metric 5 (iAUC)
resume: true
```

**Run (both providers in one command):**
```bash
python scripts/run_model_comparison.py
```
This runs GPT over every configured patient, then Llama over the same
patients — for each: RAG retrieval, Safety Layer verdicts, regeneration if
every candidate is rejected, CarbMetSim simulation on the final PASS
candidates — then automatically computes and prints the 6-metric comparison
at the end.

**Or run each as its own separate command** (skips the auto metrics step at
the end — run `compute_model_comparison_metrics.py` yourself after):
```bash
python scripts/run_safety_evaluation.py --provider openai --runs 3 --execute      # arm 3
python scripts/run_safety_evaluation.py --provider openrouter --runs 3 --execute  # arm 4
python scripts/compute_model_comparison_metrics.py --providers openai openrouter
```

**Results:**
- **Arm 3 (GPT), per patient×run:** `results/safety_evaluation/raw_openai/<scenario>_run<NN>_iteration<N>.json` — full prompt, raw LLM output, every regeneration attempt, safety verdicts, tokens, latency, CarbMetSim simulation results.
- **Arm 4 (Llama), per patient×run:** `results/safety_evaluation/raw_openrouter/...` — same structure.
- **Run provenance:** `results/safety_evaluation/study_metadata_openai.json` / `study_metadata_openrouter.json`
- **Side-by-side 6-metric table** (both arms compared): printed to the terminal, and saved to `results/model_comparison/comparison_report.txt`
- **Full metrics detail** (every number behind each aggregate): `results/model_comparison/comparison_report.json`

---

**Cost/time note:** the full 30×3 whole-pipeline run (arms 3 & 4) takes
roughly a couple of hours and spends real money on both APIs — the RAG
components reload once per provider run, and every patient run includes a
CarbMetSim simulation. Arms 1 & 2 (LLM-only) are much faster and cheaper
since they skip RAG, safety, and simulation entirely.

If any run gets interrupted partway through, just run the same command
again — `--resume` (or `resume: true` in the config) skips patient/run files
already written and continues where it left off.

**Other results, common to all 4 arms:**

| What | Where |
|---|---|
| Lower-level logs (written regardless of which script drives the pipeline) | `logs/iter2_runs.jsonl` (one line per generation call), `logs/iter4_runs.jsonl` (one line per CarbMetSim simulation, per-seed detail), `logs/iter4_comparisons.jsonl` (one line per candidate ranking) |

---

## The 6 metrics, precisely

Computed by `scripts/compute_model_comparison_metrics.py` from the saved run
JSONs — no extra model or CarbMetSim calls are made at aggregation time.

1. **Initial Safe Meal Rate** — of all first-attempt candidate meals across
   every generation-eligible run (3 per run), the % with a PASS verdict from
   the Safety Layer.
2. **Final Safe Meal Rate** — same, but using the *last* generation attempt
   for each run (i.e. after any regeneration triggered by all candidates
   being rejected).
3. **Regeneration Count / Rate** — how many runs needed more than one
   generation attempt, and that count as a fraction of all generation-eligible
   runs.
4. **Mean Initial Safety Violations** — total violation count across all
   first-attempt candidates, divided by the number of first-attempt
   candidates (i.e. mean violations per initial meal).
5. **Mean iAUC of Final Safe Meals** — mean CarbMetSim incremental AUC
   (mg/dL·min) across every meal that both PASSed the Safety Layer on the
   final attempt *and* was simulated — matching the production policy that
   only PASS candidates are ever sent to CarbMetSim.
6. **Operational Efficiency** — mean latency (ms) per run, mean and total
   prompt/completion/total tokens per run, and estimated USD cost (from
   `config/llm_pricing.yaml`).

The hypoglycemia scenarios (H01–H03) never call the LLM at all (short-circuit
before generation), so they're excluded from every generation-based metric
automatically — they don't inflate or deflate the denominators.

---

## Providers and pricing

`config/settings.yaml::llm.providers`:

- `openai` — GPT (`gpt-5.1`), via `OPENAI_API_KEY`.
- `openrouter` — Llama 4 Maverick, via OpenRouter's OpenAI-compatible
  endpoint (`OPENROUTER_API_KEY`).

`config/llm_pricing.yaml` (filled in 2026-09-10):

| Model | Input $/1M tokens | Output $/1M tokens |
|---|---|---|
| GPT-5.1 (OpenAI, Standard tier) | 1.25 | 10.00 |
| Llama 4 Maverick (OpenRouter) | 0.20 | 0.80 |

**Caveat:** OpenRouter auto-routes Llama 4 Maverick across several backend
providers (DeepInfra, DigitalOcean, Novita, Parasail, Google), each priced
slightly differently. The table above uses DeepInfra's rate (the cheapest,
and the commonly-cited default); the observed range across providers is
roughly $0.20–$0.35 input / $0.70–$1.15 output per million tokens, so the
real OpenRouter bill can land a bit higher than the estimate. Re-check both
providers' pricing pages before trusting these numbers in a final report —
pricing changes over time:
- OpenAI: <https://developers.openai.com/api/docs/pricing>
- OpenRouter: <https://openrouter.ai/meta-llama/llama-4-maverick/providers>

If the OpenRouter model slug or JSON-mode support ever breaks, check
`config/settings.yaml::llm.providers.openrouter` (`max_tokens_param` /
`json_mode` toggles) and the OpenRouter model page for catalogue changes.
