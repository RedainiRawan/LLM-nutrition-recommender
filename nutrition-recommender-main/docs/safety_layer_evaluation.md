# Safety Layer + Evaluation — Documentation

**What this is:** Layer 1 of validation (`src/validation/`) is a deterministic,
rule-based gate that checks every LLM-generated candidate meal against
clinical safety limits — independent of the LLM, independent of RAG.
`scripts/evaluate_safety_limit.py` runs that gate over the LLM's **actual**
3-meal output (from existing logs or a live call) and reports how often real
generated meals pass or fail, and why. This is the **nutritional-validity
axis** of Component 7 (comparing Iteration 1 / LLM-only vs Iteration 2 /
LLM+RAG): "does adding RAG guidelines actually produce more clinically
compliant meals?"

---

## Where it fits

```
PatientProfile
      │
      ▼
generate_meals()  ──────────────►  3 candidate Meal objects (LLM, iter1 or iter1+RAG)
      │
      ▼
run_safety_and_limits()            ← THIS is what's being evaluated
      │
      ├── Gate 0 — glucose-aware (carbs only)
      ├── Gate 1 — condition-specific (pregnancy food, CKD protein, sodium advisory)
      └── Gate 2 — general limit sheet (fiber, saturated fat)
      │
      ▼
SafetyLimitResult (verdicts + survivors + sodium advisories)
      │
      ▼
evaluate_safety_limit.py            ← aggregates verdicts across many
                                       candidates/patients into pass rates
                                       and reject-reason frequencies
```

The evaluator never modifies gate logic or `config/safety_limits.yaml` — it
only calls `run_safety_and_limits()` with `log_only_mode` forced on, so it
**measures** without ever filtering out a candidate.

---

## Gate recap (`src/validation/`)

| Step | File | Behavior |
|---|---|---|
| Hypo short-circuit | `gate_runner.py` | If `glucose.current < hypo_threshold` (70 mg/dL), skips all gates entirely — verdict is `hypo_correction` for every candidate, not pass/reject. |
| Gate 0 — glucose-aware | `glucose_aware.py` | Classifies regime (high / elevated / standard) from current + predicted glucose. **Reject** if total carbs exceed that regime's ceiling (pregnancy shifts the ceiling up). |
| Gate 1 — condition-specific | `specific_conditions.py` | **Reject** if any component name matches a pregnancy-unsafe term. **Reject** if CKD patient's protein exceeds `weight × 0.8 × meal%`. Also builds a **sodium advisory** (ideal/upper mg/day) for HTN/CVD and/or CKD — informational only, **never** a reject reason. |
| Gate 2 — general limit sheet | `limit_sheet.py` | **Reject** if fiber is below the scaled target, or saturated fat is above it. Calories/carbs/protein/fat are computed too but are display-only — they never reject on their own (Gate 0 already owns carbs). |
| Verdict | `verdicts.py` | A candidate is `pass` only if it collects zero rejections across all three gates; any rejection makes it `reject`. No partial/"revise" tier. |

Every `Violation` carries `gate`, `rule`, `nutrient`, `limit`, `actual`, and a
human-readable `message` — this is exactly what ends up in each evaluation
row's `violations` list.

---

## The log-schema gap

The two existing logs describe the patient differently, which is why the
evaluator needs different resolution strategies per iteration:

| | `logs/iter1_runs.jsonl` | `logs/iter2_runs.jsonl` |
|---|---|---|
| Patient | `input` = full `PatientProfile.model_dump()` ✓ | `patient_state` only (glucose trend, meal type, mapped conditions, bmi_high) — **not enough** to run the gate (no weight/height/age/activity level) |
| Meals | `parsed_meals` | `meals` |
| Glucose | `glucose_prediction` (`glucose_30min/60min/90min`, `trend`) | same |

**Resolution:** for iter2 records missing a full patient, the evaluator joins
by `patient_id` against a **patient-set** — a directory of patient JSON files
passed via `--patients`. If the id isn't found, that record is skipped with a
warning (never a crash).

**Companion fix applied:** `src/rag/recommend.py`'s `_log_run()` now also
writes `"input": patient.model_dump()` into every new iter2 log record, so
**future** iter2 logs are self-contained and no longer need the `--patients`
join. This does not retroactively fix existing records — the join is still
required for anything logged before this fix.

`data/patients/` was created with `P001.json` and `smoke-iter2-001.json` —
the exact patients that produced the real entries currently in
`logs/iter1_runs.jsonl` / `logs/iter2_runs.jsonl` — so the join has something
to resolve against out of the box.

---

## CLI reference

```
python scripts/evaluate_safety_limit.py --source {logs|live} --iteration {1|2|both} [options]
```

| Flag | Required | Meaning |
|---|---|---|
| `--source` | yes | `logs` = replay existing JSONL logs (no API cost). `live` = call the LLM now. |
| `--iteration` | yes | `1` (LLM-only), `2` (LLM+RAG), or `both`. |
| `--patients` | conditional | Directory of patient JSON files. **Required** for `--source logs --iteration 2` (or `both`) against legacy records. For `--source live`, defaults to the built-in sample patient if omitted. |
| `--iter1-log` | no | Default `logs/iter1_runs.jsonl`. |
| `--iter2-log` | no | Default `logs/iter2_runs.jsonl`. |
| `--default-activity` | no | Activity level to fill in for records/patients missing `physical_activity_level` (default `sedentary`). |
| `--out` | no | Output directory (default `logs/eval/`). **Overwritten** on every run — use a distinct `--out` per run if you want to keep more than one snapshot. |
| `--limit N` | no | Cap the number of records/patients processed (for quick smoke runs). |

---

## How to run

### Replay existing logs (free, no LLM call)

```bash
cd nutrition-recommender

# Iteration 1 only — no patient-set needed, logs already embed the full patient
python scripts/evaluate_safety_limit.py --source logs --iteration 1

# Iteration 2 only — needs the patient-set join for legacy records
python scripts/evaluate_safety_limit.py --source logs --iteration 2 --patients data/patients/

# Both arms, side by side
python scripts/evaluate_safety_limit.py --source logs --iteration both --patients data/patients/
```

Real output from this repo's logs (`--iteration both`):

```
=================================================================
SUMMARY
=================================================================

  [1_llm_only]  n=6  pass=2  reject=4  hypo=0  pass_rate=0.3333
    reject reasons: carb_ceiling:3, satfat:1, fiber:1

  [2_llm_rag]  n=3  pass=0  reject=3  hypo=0  pass_rate=0.0
    reject reasons: carb_ceiling:3, ckd_protein:3, satfat:1

  COMPARISON: 1_llm_only=0.3333  vs  2_llm_rag=0.0
  NOTE: arms were evaluated over DIFFERENT patient sets -- comparison may not be apples-to-apples
=================================================================
```

(4 of the 6 iter1 log records predate the `meal_name`/`meal_description`
fields being added to the `Meal` schema and are skipped with a warning —
they're genuinely incompatible, not silently dropped. Only 1 real iter2
recommendation record exists in the log today, for a CKD patient whose
generated meals were consistently over the CKD protein target — a real,
useful finding from actual LLM output.)

### Call the LLM live (requires `OPENAI_API_KEY` in `.env`)

```bash
python scripts/evaluate_safety_limit.py --source live --iteration 1
python scripts/evaluate_safety_limit.py --source live --iteration 2 --patients data/patients/
python scripts/evaluate_safety_limit.py --source live --iteration both --patients data/patients/
```

Without `--patients`, live mode falls back to one built-in sample patient
(`P001`). With `--patients data/patients/`, it runs every patient JSON in
that directory through the requested iteration(s) — this is the
apples-to-apples way to compare arms, since both iterations see the exact
same patients.

---

## Output files and schema

Every run writes two files into `<out>/` (default `logs/eval/`), **overwriting**
whatever was there from a previous run:

### `eval_candidates.jsonl` — one row per candidate meal

| Field | Type | Description |
|---|---|---|
| `patient_id` | str | |
| `iteration` | str | `"1_llm_only"` or `"2_llm_rag"` |
| `source` | str | `"logs"` or `"live"` |
| `meal_id` | str | `"A"` / `"B"` / `"C"` |
| `meal_name` | str | |
| `verdict` | str | `"pass"`, `"reject"`, or `"hypo_correction"` |
| `violations` | list[object] | empty for a pass; each has `gate`, `rule`, `nutrient`, `limit`, `actual`, `message` |
| `sodium_advisory` | object \| null | `null` if the patient has no HTN/CVD/CKD; otherwise `{meal_sodium_mg, recommendations: [{condition, ideal_mg_day, upper_mg_day}]}` |
| `daily_calories` | float | Mifflin–St Jeor estimate used to scale the gate's fiber/satfat targets for this candidate |
| `instruction` | str | **only present** on `hypo_correction` rows |

Real example row (rejected candidate, real CKD patient, real LLM output):
```json
{
  "patient_id": "smoke-iter2-001",
  "iteration": "2_llm_rag",
  "source": "logs",
  "meal_id": "A",
  "meal_name": "Grilled Chicken with Vegetable Saloona and Small Brown Rice Portion",
  "verdict": "reject",
  "violations": [
    {"gate": "glucose_aware", "rule": "carb_ceiling", "nutrient": "carbs",
     "limit": 40.0, "actual": 43.0,
     "message": "Carbs 43.0g exceeds high regime ceiling 40.0g"},
    {"gate": "specific_condition", "rule": "ckd_protein", "nutrient": "protein",
     "limit": 14.72, "actual": 48.0,
     "message": "Protein 48.0g exceeds CKD target 14.72g"}
  ],
  "sodium_advisory": {
    "meal_sodium_mg": 252.0,
    "recommendations": [
      {"condition": "ckd", "ideal_mg_day": null, "upper_mg_day": 2000.0}
    ]
  },
  "daily_calories": 2052.0
}
```

A passing row looks the same but with `"verdict": "pass"`, `"violations": []`.

### `eval_summary.json` — aggregates

```json
{
  "by_iteration": {
    "1_llm_only": {
      "n_candidates": 6,
      "n_pass": 2,
      "n_reject": 4,
      "n_hypo": 0,
      "pass_rate": 0.3333,
      "reject_reasons": {"carb_ceiling": 3, "satfat": 1, "fiber": 1},
      "patient_ids": ["P-SAMPLE-001", "P001"]
    },
    "2_llm_rag": {
      "n_candidates": 3,
      "n_pass": 0,
      "n_reject": 3,
      "n_hypo": 0,
      "pass_rate": 0.0,
      "reject_reasons": {"carb_ceiling": 3, "ckd_protein": 3, "satfat": 1},
      "patient_ids": ["smoke-iter2-001"]
    }
  },
  "comparison": {
    "1_llm_only": 0.3333,
    "2_llm_rag": 0.0,
    "note": "arms were evaluated over DIFFERENT patient sets -- comparison may not be apples-to-apples"
  }
}
```

`comparison` is `null` unless `--iteration both` was used. Its `note` field
only appears when the two arms didn't cover the same set of `patient_ids` —
a flag that the headline pass-rate comparison isn't apples-to-apples (e.g.
when replaying logs that happen to cover different patients per arm; live
mode with a shared `--patients` directory avoids this).

---

## Reading the results

- **`pass_rate`** is the headline number: fraction of candidates that cleared
  every gate with zero violations.
- **`reject_reasons`** tells you *why* meals fail, ranked by frequency —
  e.g. `carb_ceiling` dominating means the LLM is generating carb-heavy
  meals relative to the patient's glucose regime; `ckd_protein` dominating
  means it's not respecting renal protein limits.
- **`sodium_advisory` never explains a reject** — sodium is informational
  only in this gate (locked decision V3, see `limit_sheet_revised.md`). If
  you want to track sodium separately, read `meal_sodium_mg` directly from
  the candidate rows against the advisory's `upper_mg_day`.
- **`n_hypo`** counts candidates whose patient/glucose combination
  short-circuited on hypoglycemia before any gate ran — these are neither
  pass nor reject, so a high `n_hypo` alongside a low `n_candidates` can
  understate how many *real* gate checks happened.

---

## Known limitations

- Log replay is opportunistic: any record that doesn't match the *current*
  `Meal`/`PatientProfile` schema (e.g. the 4 old iter1 records missing
  `meal_name`/`meal_description`) is skipped with a warning, not fixed up.
- `--source logs --iteration 2` (or `both`) without `--patients` refuses to
  run rather than guessing a patient — pass a directory (e.g.
  `data/patients/`) built from whatever patients actually generated your logs.
- `--source live` needs a real `OPENAI_API_KEY` in `.env`; it was currently
  blank in this project, so live runs haven't been executed for real yet —
  only verified by mocking the LLM call itself (the LSTM predictor, prompt
  builder, and gate all ran unmocked, confirming the wiring is correct).
- Every run overwrites `<out>/eval_candidates.jsonl` and `eval_summary.json`
  — pass a distinct `--out` per run to keep a history of comparisons over time.
