# ITERATION 4 — CarbMetSim Physiological Simulator

**Component**: 5 — Glucose Simulator (CarbMetSim)
**Adds**: per-candidate postprandial glucose simulation, replacing linear CGM extrapolation as the primary glucose signal for scoring
**Depends on**: Iteration 3 (limit sheet) — only candidates that pass the gate are simulated
**Feeds**: Iteration 5 (scoring), Component 7 (three-way evaluation)

---

## 0. Read this first — corrections to existing project docs

The following statements in the current repo are **factually wrong** and must be corrected as part of this task:

| File | Wrong claim | Reality |
|---|---|---|
| `carbmetsim/README.md` | "Java-based", "build with Maven", "`mvn package`", "`CarbMetSim.jar`", "Java 11+", "`JAVA_HOME`" | CarbMetSim is **C++**. Built with `make` / g++ `-std=c++11`. Produces a native binary named `carbmetsim`. No JVM involved anywhere. |
| `docs/roadmap.md` § Iteration 4 | "Invoke JAR as subprocess: `java -jar CarbMetSim.jar <input_file>`", "Prerequisites: Java 11+" | Native binary, **four** input files, not one. See §3. |
| `docs/architecture.md` § Component 7 | "invoke the CarbMetSim Java JAR" | Same correction. |
| `config/settings.yaml` | `simulator.jar_path` | Rename to `simulator.binary_path`. |
| `.env.example` | `JAVA_HOME` | Remove. |

Rewrite `carbmetsim/README.md` from scratch using §2 below. Do not leave any reference to Java, JAR, Maven or `JAVA_HOME` anywhere in the repo.

---

## 1. Scope and phasing

This task has **two phases with a hard gate between them**. Do not start Phase B until Phase A is complete and verified.

- **Phase A** — schema change (`grams`, `gi_value`) + prompt update + regeneration of Iteration 1 and Iteration 2 logs.
- **Phase B** — the simulator wrapper itself.

Phase A exists because the simulator needs two fields the LLM does not currently produce. Phase B cannot be tested without them.

### Evaluation-validity note (do not skip)

The output schema change in Phase A applies **identically to all three arms**. Prompt-template parity is between arms, not between now and last week. The guidelines block remains the only difference between Iteration 1 and Iteration 2 prompts. After Phase A, `logs/iter1_runs.jsonl` and `logs/iter2_runs.jsonl` must be regenerated so all arms are logged under one schema.

---

# PHASE A — Schema and prompt changes

## A.1 `src/generation/meal_schema.py`

Add two fields to `MealComponent`:

```python
class MealComponent(BaseModel):
    name: str
    quantity: str                            # human-readable, e.g. "1 cup cooked"
    grams: float = Field(..., gt=0)          # NEW — numeric weight as served
    calories: float = Field(..., ge=0)
    carbs: float = Field(..., ge=0)          # g, total carbohydrate
    protein: float = Field(..., ge=0)        # g
    fat: float = Field(..., ge=0)            # g
    fiber: float = Field(..., ge=0)          # g
    sodium: float = Field(..., ge=0)         # mg
    gi_value: float = Field(..., ge=0, le=110)   # NEW — numeric glycaemic index
    gi_category: Literal["low", "medium", "high"]   # DERIVED, see below
```

`gi_category` is **no longer requested from the LLM**. It is derived from `gi_value` by a Pydantic
`model_validator(mode="before")`:

| `gi_value` | `gi_category` |
|---|---|
| ≤ 55 | `low` |
| 56 – 69 | `medium` |
| ≥ 70 | `high` |

If the LLM supplies `gi_category` anyway, **overwrite it** with the derived value. Single source of truth — this prevents `gi_value: 72, gi_category: "low"` contradictions.

Zero-carb components (meat, oil, leafy greens) must be given `gi_value: 0`.

## A.2 `src/generation/prompt_builder.py`

Update **section 6 (output format instructions + JSON schema) only**. Do not touch sections 1–5. The change must be byte-identical between the Iteration 1 and Iteration 2 code paths — it lives in the shared `build_prompt()`, so this is automatic, but verify it.

Add to the schema description:
- `grams` — the weight in grams of this component as served. Required, must be > 0.
- `gi_value` — the glycaemic index of this component on the standard 0–110 glucose scale. Use 0 for foods containing no available carbohydrate.
- Remove `gi_category` from the requested output.

## A.3 Sanity checks in `meal_generator.py` retry loop

Add to the existing validation that triggers a corrective retry:

1. **Mass plausibility** — for each component, `carbs + protein + fat + fiber` must be ≤ `grams × 1.05`. A 50 g component claiming 90 g of macronutrients is physically impossible.
2. **Fiber subset** — `fiber <= carbs` for each component. If violated, do not retry; clamp `fiber = carbs` and log a warning (some sources report carbs net of fiber; clamping is the safe reading and the `max(..., 0)` guard in A.4 covers it).
3. **GI range** — `0 <= gi_value <= 110`. Out of range → corrective retry.

## A.4 Regenerate logs

Re-run both arms over the full patient set in `data/patients/`:

```bash
python scripts/run_pipeline.py --patients data/patients/     # → logs/iter1_runs.jsonl
python scripts/smoke_recommend.py --patients data/patients/  # → logs/iter2_runs.jsonl
```

Archive the old logs to `logs/archive/pre_grams_schema/` rather than deleting them.

## ⛔ PHASE A GATE

Do not proceed to Phase B until all of these hold:

- [ ] `pytest tests/` passes
- [ ] Every `MealComponent` in both regenerated log files has `grams > 0` and `0 <= gi_value <= 110`
- [ ] `gi_category` matches the derivation table for every component in both log files
- [ ] The Iteration 1 and Iteration 2 prompt strings differ **only** in the guidelines block (assert this with a diff test — add `tests/test_prompt_parity.py` if it does not already exist)

If any check fails, **stop and report**. Do not start Phase B.

---

# PHASE B — The simulator

## 2. Building CarbMetSim

```bash
cd carbmetsim
git clone https://github.com/mukulgoyalmke/CarbMetSim.git src
cd src
make
# produces ./carbmetsim  (native binary, ~13 translation units, builds clean)
```

Requirements: g++ with C++11. **On Windows use WSL** — the streaming output path in §6 depends on POSIX `/dev/stdout`. MinGW will build the binary but forces the slower temp-file fallback.

Verify the build with the authors' own validation config:

```bash
cd conf_files_and_scripts/validation_meal_event
../../carbmetsim Food.txt Exercise.txt ParamsDiab.txt Events.txt seed42 /dev/stdout \
  | grep -c "HumanBody:: BGL"
# expect: 1080
```

Set `simulator.binary_path` in `config/settings.yaml` to the resulting binary.

## 3. CLI contract

```
carbmetsim  foodsfile  exercisefile  paramsfile  eventsfile  seed  outputfile
```

All six arguments are positional and mandatory. `outputfile` is opened and `dup2`'d over stdout — the program writes nothing to the path you'd expect from a normal logger, it *redirects its entire stdout* there.

### 3.1 `foodsfile`

```
id  description  serving-size-g  RAG-g  SAG-g  protein-g  fat-g
```

- `description` **must contain no spaces** (parsed by whitespace).
- Write **one aggregate row per meal**, not one row per component. `Stomach::addFood()` pools RAG/SAG/protein/fat into shared totals and computes gastric emptying from the pooled calorific density, so per-component rows are mathematically identical to one aggregate row and add failure modes for nothing.
- Set `serving-size-g` equal to the meal's total grams (rounded to int) and fire the event with the same integer. `numServings = howmuch / servingSize = 1.0` exactly, so RAG/SAG/protein/fat per serving *are* the meal totals. No scaling arithmetic, no rounding drift.

### 3.2 `exercisefile`

```
id  description  intensity-in-METs
```

Required argument even though we fire no exercise events. Write a single placeholder line:

```
1 Walk 5
```

> Exercise events are out of scope for Iteration 4. The file format is documented here so a later iteration can add them without re-reading the C++ source.

### 3.3 `paramsfile`

```
ALL  <ORGAN>  <parameter>  <value>
```

Organs: `HUMAN_BODY`, `BLOOD`, `LIVER`, `KIDNEYS`, `MUSCLES`, `INTESTINE`, `PORTAL_VEIN`, `ADIPOSE_TISSUE`, `BRAIN`, `HEART`, `STOMACH`.

Use the authors' `ParamsDiab.txt` verbatim as the T2D template (ship it as `carbmetsim/templates/params_t2d.txt`) and override **only** the six patient-derived lines listed in §4.

### 3.4 `eventsfile`

```
day:hour:minute  event-type  event-subtype  howmuch
```

`event-type`: `0` = food, `1` = exercise, `2` = halt.
For food events, `howmuch` is **grams as an unsigned integer** — `HumanBody::processFoodEvent(unsigned, unsigned)`. Round before writing.

Fixed schedule for every simulation:

```
0:10:0 0 1 <total_grams>
0:14:0 2 0 0
```

**The 600-tick warm-up is mandatory, not optional.** The body state has a startup transient: in my verification run the BGL began at 188.9 mg/dL and only converged on the configured `baseGlucoseLevel_` of 210 by hour 10. Firing the meal at t=0 would measure the transient, not the meal. The authors' own validation config uses exactly this 10:00 schedule.

Halt at 14:00 gives 240 minutes of post-meal observation — enough for the 120-minute metrics plus a margin for `returns_to_baseline`.

## 4. Patient → params mapping

Derive from `PatientProfile`. Everything else comes from the T2D template.

| Params line | Source | Notes |
|---|---|---|
| `ALL HUMAN_BODY bodyWeight_` | `patient.weight` | kg |
| `ALL HUMAN_BODY age_` | `patient.age` | **hard bounds 20–79** |
| `ALL HUMAN_BODY gender_` | `0` if `"male"`, `1` if `"female"` | |
| `ALL HUMAN_BODY fitnessLevel_` | mapped from `physical_activity_level` | see table below |
| `ALL BLOOD baseGlucoseLevel_` | `clamp(mean(cgm_readings), 90, 250)` | |
| `ALL BLOOD highGlucoseLevel_` | `baseGlucoseLevel_ + 150` | preserves the template's 210→360 gap |

Fitness mapping (percentile, feeds the VO2Max lookup):

| `physical_activity_level` | `fitnessLevel_` |
|---|---|
| `sedentary` | 20 |
| `lightly_active` | 35 |
| `moderately_active` | 50 |
| `very_active` | 70 |
| `extra_active` | 85 |

### ⚠ Age guard — must be implemented

`HumanBody::setVO2Max()` calls `exit(-1)` for `age < 20` or `age >= 80`, printing "Age below 20 not supported." / "Age 80 and above not supported." to the output stream. The subprocess dies with a non-zero code and no structured error. Validate age **before** invoking, and raise a clear `SimulatorInputError` naming the bound.

### ⚠ `baseGlucoseLevel_` is double-duty — document this

`baseGlucoseLevel_` sets both the initial BGL **and** the anchor of the insulin-response curve (`Blood.cpp:161–186`). Two consequences:

1. It must be a *fasting-baseline* value, not the momentary CGM reading. Using `mean(cgm_readings)` over the 100-minute window rather than the last reading avoids importing sampling noise into a parameter that reshapes insulin dynamics.
2. Because the 600-tick warm-up forces BGL to converge on `baseGlucoseLevel_`, **the patient's acute CGM trend cannot reach the simulator**. This is a division of labour, not a defect: the glucose predictor owns the acute trajectory, the simulator owns the meal response. Write this into `docs/architecture.md` under Component 7 — it is the first thing a reviewer will ask about.

## 5. Meal → foodsfile mapping

New module `src/validation/carbmetsim_inputs.py`. All coefficients from `config/carbmetsim.yaml` — **no magic numbers in code**.

Per component:

```python
available_carb = max(component.carbs - component.fiber, 0.0)
f_rag = clamp(gi_slope * component.gi_value + gi_intercept, f_rag_min, f_rag_max)
rag = available_carb * f_rag
sag = available_carb * (1.0 - f_rag)
```

Meal totals = sum over components of `rag`, `sag`, `protein`, `fat`, `grams`.

The linear GI→RAG-fraction map is anchored on the three category midpoints: GI 40 → 0.30, GI 62 → 0.54, GI 85 → 0.80.

### `config/carbmetsim.yaml`

```yaml
simulator:
  binary_path: "carbmetsim/src/carbmetsim"
  timeout_seconds: 30
  output_sink: "auto"        # auto | stream | tempfile

rag_sag_mapping:
  gi_slope: 0.0111
  gi_intercept: -0.1444
  f_rag_min: 0.15
  f_rag_max: 0.95

schedule:
  warmup_minutes: 600        # meal fires at 0:10:0
  halt_minutes: 840          # 0:14:0
  observation_window: 240

metrics:
  iauc_window_minutes: 120
  peak_search_window_minutes: 180
  baseline_return_tolerance_mgdl: 10

seeds:
  - "cms-seed-01"
  - "cms-seed-02"
  - "cms-seed-03"
  - "cms-seed-04"
  - "cms-seed-05"
  - "cms-seed-06"
  - "cms-seed-07"
  - "cms-seed-08"
  - "cms-seed-09"
  - "cms-seed-10"
```

> **What the simulator cannot see.** The foodsfile interface is RAG, SAG, protein, fat and grams — nothing else. Sodium, fibre (except via the `carbs - fiber` subtraction), saturated fat, added sugar, calories and meal identity are invisible to CarbMetSim. Those remain entirely the limit sheet's and the scorer's responsibility. Do not let the 0.35 glucose weight in `scoring_weights.yaml` be read as covering them.

## 6. Invocation and output parsing

### 6.1 Output volume — do not write temp files on POSIX

The simulator emits roughly 58 lines **per simulated minute** across all organs: ~4.1 MB for a 14-hour run. A single recommendation is 3 candidates × 10 seeds = 30 runs = ~123 MB of disposable I/O.

Pass `/dev/stdout` as `outputfile` and stream-parse the pipe. Verified working — the `dup2` redirect targets the pipe correctly.

```python
proc = subprocess.Popen(
    [binary, foods, exercise, params, events, seed, "/dev/stdout"],
    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
)
for line in proc.stdout:
    if "HumanBody:: BGL" in line:
        ...
```

`output_sink: "tempfile"` is the Windows/MinGW fallback: write to a `NamedTemporaryFile`, parse, delete in a `finally`.

### 6.2 The BGL line

One line per simulated minute:

```
0:10:4 604  HumanBody:: BGL 215.485
```

Whitespace-split fields: `[0]` = `D:H:M`, `[1]` = **absolute tick count**, `[2]` = `HumanBody::`, `[3]` = `BGL`, `[4]` = mg/dL.

**Use field `[1]` (ticks) directly as the minute index.** Do not parse the `D:H:M` string — the tick counter is already the absolute simulated minute and needs no arithmetic.

Relative minute = `ticks - warmup_minutes`.

### 6.3 Metrics

Baseline = BGL at the meal-fire tick (relative minute 0).

| Metric | Definition |
|---|---|
| `peak_glucose` | max BGL over relative minutes 0–180, mg/dL |
| `time_to_peak` | relative minute of that max |
| `glucose_at_60min` | BGL at relative minute 60 |
| `glucose_at_120min` | BGL at relative minute 120 |
| `area_under_curve` | **incremental** AUC, minutes 0–120, trapezoid at 1-min spacing, sub-baseline excursions clipped to 0, mg/dL·min |
| `returns_to_baseline` | any relative minute in 0–240 where `BGL <= baseline + 10` |

```python
iauc = sum(
    (max(bgl[t] - baseline, 0.0) + max(bgl[t + 1] - baseline, 0.0)) / 2.0
    for t in range(0, 120)
)
```

**iAUC, not total AUC.** Total AUC is approximately `baseline × 120` plus a small meal term — it would rank *patients*, not meals. Keep the field name `area_under_curve` for schema compatibility but document it as incremental in `docs/data_schemas.md`.

`returns_to_baseline` is a **logged diagnostic only — it must not enter scoring.** In verification against a T2D profile the meal was still at 323 mg/dL against a 210 baseline at t+120. It will read `False` for nearly every T2D candidate and discriminates nothing.

## 7. Multi-seed aggregation

The RNG is seeded (`SimCtl.cpp:189`) and the organ models draw from Poisson and normal distributions every tick. **One seed is one sample path, not the expected response.** Since this output decides which candidate wins, a single run can flip the ranking on noise alone.

Run all 10 seeds per candidate, aggregate to mean and SD. Measured cost: **177 ms** per run, so 30 runs ≈ 5.3 s serial. Use a `ProcessPoolExecutor` sized to `min(os.cpu_count(), 8)`.

### `SimulationResult` — replaces the current stub

```python
class SimulationResult(BaseModel):
    meal_id: str
    seed_count: int

    peak_glucose: float
    peak_glucose_sd: float
    time_to_peak: float                 # mean, minutes
    glucose_at_60min: float
    glucose_at_60min_sd: float
    glucose_at_120min: float
    glucose_at_120min_sd: float
    area_under_curve: float             # mean iAUC, mg/dL·min
    area_under_curve_sd: float

    returns_to_baseline: bool           # True when rate > 0.5
    returns_to_baseline_rate: float     # fraction of seeds

    baseline_glucose: float             # BGL at meal-fire tick, mean across seeds
```

### Ranking stability

At the pipeline level, after simulating all candidates:

```python
ranking_stable = abs(top1.area_under_curve - top2.area_under_curve) >= math.sqrt(
    top1.area_under_curve_sd ** 2 + top2.area_under_curve_sd ** 2
)
```

When `False`, the simulator genuinely cannot separate the top two candidates. The tie must fall through to the next scoring criterion (Iteration 5) rather than being decided by noise. Expose `ranking_stable` on the pipeline result and log it.

## 8. Logging

Extend the run logger with `log_run_iter4()` → `logs/iter4_runs.jsonl`, following the established pattern. Per run, capture:

- the full `foodsfile` line written per candidate (the RAG/SAG split is the least transparent step in the pipeline — log the actual numbers, not just the inputs)
- the six patient-derived params lines
- the seed list used
- per-seed raw metrics **before** aggregation
- the aggregated `SimulationResult` per candidate
- `ranking_stable`
- wall-clock time per candidate

Per the project's logging principle: capture enough that no simulation ever needs re-running to answer a later question.

## 9. Tests — `tests/test_simulator.py`

1. `test_rag_sag_split_conserves_carb` — for random components, `rag + sag == max(carbs - fiber, 0)` within 1e-6.
2. `test_rag_fraction_anchors` — GI 40 → 0.30, GI 62 → 0.54, GI 85 → 0.80, each ±0.01.
3. `test_rag_fraction_clamped` — GI 0 → `f_rag_min`; GI 110 → `f_rag_max`.
4. `test_zero_carb_component` — a component with `carbs=0, fiber=0` contributes 0 RAG and 0 SAG but its full protein and fat.
5. `test_fiber_exceeds_carbs_clamped` — no negative RAG/SAG.
6. `test_age_guard` — ages 19 and 80 raise `SimulatorInputError` **without invoking the subprocess** (assert with a mock).
7. `test_foodsfile_description_has_no_spaces` — meal names are slugified.
8. `test_events_grams_is_integer` — the written `howmuch` is an int and equals the written serving size.
9. `test_parse_bgl_line` — the exact string `"0:10:4 604  HumanBody:: BGL 215.485"` parses to `(604, 215.485)`.
10. `test_iauc_clips_below_baseline` — a synthetic curve dipping under baseline contributes 0, not a negative.
11. `test_aggregation_shapes` — 10 synthetic per-seed results aggregate to correct mean/SD.
12. `test_ranking_stable_flag` — overlapping distributions → `False`; well-separated → `True`.
13. `test_end_to_end_real_binary` — marked `@pytest.mark.integration`, skipped when the binary is absent. Runs the authors' `validation_meal_event` config and asserts exactly 1080 BGL lines.

Tests 1–12 must not invoke the subprocess.

## 10. Acceptance criteria

- [ ] Phase A gate passed
- [ ] `carbmetsim` binary builds from a clean checkout with `make`, no warnings treated as errors
- [ ] Verification command in §2 returns exactly `1080`
- [ ] No reference to Java, JAR, Maven or `JAVA_HOME` remains anywhere in the repo
- [ ] `simulate_glucose_impact(patient, meal)` returns a populated `SimulationResult` for the sample patient P001 across all three candidates
- [ ] All 10 seeds run; `seed_count == 10`; all `*_sd` fields present and finite
- [ ] Total wall-clock for 3 candidates × 10 seeds is under 15 s on 4 cores
- [ ] No temp files left behind after a run (assert on POSIX that the process wrote nothing to disk)
- [ ] `logs/iter4_runs.jsonl` contains the foodsfile lines, per-seed raw metrics and `ranking_stable`
- [ ] `pytest tests/ -v` passes, integration test included
- [ ] `docs/architecture.md`, `docs/roadmap.md`, `docs/data_schemas.md` and `carbmetsim/README.md` updated — including the acute-CGM limitation from §4 and the iAUC definition from §6.3

## 11. Stop-on-failure rules

**Stop immediately and report** — do not work around, do not substitute a fallback — if any of these occur:

1. The Phase A gate does not pass.
2. `make` fails, or the §2 verification does not return 1080.
3. The subprocess exits non-zero, times out, or emits zero BGL lines for any seed.
4. `peak_glucose` falls outside 40–600 mg/dL for any seed — that indicates a malformed foodsfile or paramsfile, not a plausible physiological result.
5. `baseline_glucose` deviates from the configured `baseGlucoseLevel_` by more than 15 mg/dL — the warm-up did not converge and the schedule needs re-examining.
6. Per-seed SD of `area_under_curve` exceeds 30% of the mean — the simulator is too noisy for 10 seeds to give a stable ranking, and the seed count needs revisiting before scoring is built on it.
7. Any acceptance criterion cannot be met without changing a locked design decision.

Do not silently substitute the linear CGM extrapolation when a simulation fails. A failed simulation must surface as a failure.

## 12. Report back

```
## Phase A
- Schema change: [done / blocked]
- Prompt diff (iter1 vs iter2): [byte-identical outside guidelines block: yes/no]
- Logs regenerated: iter1 <N> runs, iter2 <N> runs
- Gate: [PASSED / FAILED — which check]

## Phase B
- Build: [ok / failed — compiler output]
- Verification (1080 lines): [ok / actual count]
- Sample run, patient P001, 3 candidates:
  | meal_id | grams | RAG g | SAG g | protein g | fat g | baseline | peak ± sd | iAUC ± sd | t_peak |
- ranking_stable: [true/false]
- Wall clock: <N> s on <N> cores
- Tests: <N> passed, <N> failed, <N> skipped

## Deviations from spec
[Any place the implementation differs from this document, and why]

## Problems found
[Anything wrong with the spec itself, ambiguous, or wrong in the C++ source]
```

---

## Appendix — verified facts about the C++ source

Established by reading and running the source at commit `master`, not from documentation:

| Fact | Location |
|---|---|
| Tick = 1 simulated minute; `TICKS_PER_DAY = 1440` | `SimCtl.h:12` |
| BGL printed once per tick, mg/dL | `HumanBody.cpp:266–268` |
| Initial BGL = `baseGlucoseLevel_ × fluidVolume_` | `Blood.cpp:41` |
| `baseGlucoseLevel_` also anchors the insulin curve | `Blood.cpp:161–186` |
| Age bounds 20–79 enforced by `exit(-1)` | `HumanBody.cpp:525, 632, 641, 748` |
| `gender_`: 0 = male, 1 = female | `HumanBody.cpp:513–521` |
| `numServings = howmuch / servingSize_` | `Stomach.cpp:105` |
| Stomach pools all foods into shared RAG/SAG/protein/fat totals | `Stomach.cpp:106–109` |
| Gastric emptying driven by pooled calorific density | `Stomach.cpp:62` |
| Food event `howmuch` is `unsigned` — integer grams | `HumanBody.cpp:756` |
| Seeded RNG, `std::default_random_engine` | `SimCtl.cpp:184, 189` |
| Stochastic draws (Poisson) every tick | `Blood.cpp:197–202` |
| Startup transient: 188.9 → 209.7 mg/dL over ~600 ticks | measured, `ParamsDiab.txt` |
| Runtime 177 ms for an 18-hour simulation | measured |
| Output volume ~4.1 MB for an 18-hour simulation | measured |
| `/dev/stdout` as `outputfile` streams correctly | measured |