"""Guards that Iteration 1 and Iteration 2 share one prompt template.

Both arms call the same src.generation.prompt_builder.build_prompt(). The only
input that legitimately differs between them is the `guidelines` list (empty
for Iteration 1, populated by RAG retrieval for Iteration 2). This test proves
the rendered prompts differ by exactly that one section, so a change made to
"the prompt" can't accidentally diverge between arms.
"""

from src.generation.prompt_builder import build_prompt
from src.glucose.glucose_predictor import GlucosePrediction
from src.input.patient_profile import PatientProfile


def _patient(**overrides) -> PatientProfile:
    values = {
        "patient_id": "PARITY-TEST",
        "age": 50,
        "gender": "male",
        "weight": 85.0,
        "height": 178.0,
        "diabetes_duration": 6,
        "smoking_years": 0,
        "conditions": ["hypertension"],
        "allergies": ["peanuts"],
        "cgm_readings": [140.0] * 20,
        "requested_meal_type": "lunch",
        "physical_activity_level": "moderately_active",
    }
    values.update(overrides)
    return PatientProfile(**values)


def _prediction() -> GlucosePrediction:
    return GlucosePrediction(
        glucose_30min=150.0,
        glucose_60min=155.0,
        glucose_90min=152.0,
        trend="rising",
    )


def test_iter1_and_iter2_prompts_differ_only_in_guidelines_block():
    patient = _patient()
    prediction = _prediction()

    iter1_prompt = build_prompt(patient, prediction, guidelines=[])
    iter2_prompt = build_prompt(
        patient,
        prediction,
        guidelines=["[Org — Doc — Rec R1.1, Grade A] Prefer low-GI carbohydrates."],
    )

    iter1_sections = iter1_prompt.split("\n\n")
    iter2_sections = iter2_prompt.split("\n\n")

    assert len(iter2_sections) == len(iter1_sections) + 1

    guidelines_indices = [
        i for i, s in enumerate(iter2_sections)
        if s.startswith("## Relevant Clinical Guidelines")
    ]
    assert len(guidelines_indices) == 1
    guidelines_index = guidelines_indices[0]

    iter2_without_guidelines = (
        iter2_sections[:guidelines_index] + iter2_sections[guidelines_index + 1:]
    )
    assert iter2_without_guidelines == iter1_sections


def test_empty_guidelines_list_omits_the_section_entirely():
    patient = _patient()
    prediction = _prediction()

    prompt = build_prompt(patient, prediction, guidelines=[])

    assert "## Relevant Clinical Guidelines" not in prompt
