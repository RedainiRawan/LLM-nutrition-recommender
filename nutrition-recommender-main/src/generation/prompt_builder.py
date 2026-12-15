"""Constructs the structured LLM prompt from patient data, glucose predictions, and RAG context."""

import logging

from src.input.patient_profile import PatientProfile
from src.glucose.glucose_predictor import GlucosePrediction

logger = logging.getLogger(__name__)

_OUTPUT_SCHEMA = """{
  "meals": [
    {
      "meal_id": "A",
      "meal_name": "A short descriptive name for the whole meal",
      "meal_description": "One or two sentences summarising the meal and why it suits this patient",
      "meal_type": "<same as requested>",
      "components": [
        {
          "name": "...",
          "quantity": "150g",
          "grams": 150,
          "calories": 0,
          "carbs": 0,
          "protein": 0,
          "fat": 0,
          "fiber": 0,
          "sodium": 0,
          "gi_value": 0
        }
      ],
      "nutrition": {
        "total_calories": 0,
        "total_carbs": 0,
        "total_protein": 0,
        "total_fat": 0,
        "total_fiber": 0,
        "total_sodium": 0,
        "total_saturated_fat": 0,
        "total_added_sugar": 0
      },
      "explanation": "Why this meal — focus on glucose impact and condition suitability."
    },
    { "meal_id": "B", "..." },
    { "meal_id": "C", "..." }
  ]
}"""


def _glucose_status(glucose_mg_dl: float) -> str:
    if glucose_mg_dl < 70:
        return "hypoglycemia"
    elif glucose_mg_dl < 140:
        return "in_range"
    elif glucose_mg_dl <= 180:
        return "elevated_but_not_severe"
    else:
        return "hyperglycemia"


def build_prompt(
    patient: PatientProfile,
    glucose_pred: GlucosePrediction,
    guidelines: list[str],
) -> str:
    """Assemble and return the full prompt string for the LLM.

    Sections (in order): system role, patient data, glucose context, cultural
    constraint, guidelines (skipped when empty), output format instructions.
    """
    conditions_str = ", ".join(patient.conditions) if patient.conditions else "none"
    allergies_str = ", ".join(patient.allergies) if patient.allergies else "none"
    status = _glucose_status(patient.current_glucose)

    sections = [
        (
            "You are a registered dietitian specializing in Type 2 Diabetes nutrition. "
            "Your job is to recommend three candidate meals for the requested meal type, "
            "taking into account the patient's full clinical profile."
        ),
        (
            "## Patient Data\n"
            f"- Patient ID: {patient.patient_id}\n"
            f"- Age: {patient.age} years\n"
            f"- Gender: {patient.gender}\n"
            f"- Weight: {patient.weight} kg\n"
            f"- Height: {patient.height} cm\n"
            f"- BMI: {patient.bmi}\n"
            f"- Diabetes Duration: {patient.diabetes_duration} years\n"
            f"- Smoking Years: {patient.smoking_years}\n"
            f"- Clinical Conditions: {conditions_str}\n"
            f"- Known Allergies: {allergies_str}\n"
            f"- Requested Meal Type: {patient.requested_meal_type}"
        ),
        (
            "## Glucose Context\n"
            f"- Current Glucose: {patient.current_glucose} mg/dL ({status})\n"
            f"- Predicted Glucose t+30 min: {glucose_pred.glucose_30min:.1f} mg/dL\n"
            f"- Predicted Glucose t+60 min: {glucose_pred.glucose_60min:.1f} mg/dL\n"
            f"- Predicted Glucose t+90 min: {glucose_pred.glucose_90min:.1f} mg/dL\n"
            f"- Glucose Trend: {glucose_pred.trend}"
        ),
        (
            "## Decision Priority\n"
            "Rank your decisions in this order:\n"
            "1. Patient safety and Type 2 Diabetes suitability.\n"
            "2. Current and predicted glucose status.\n"
            "3. Carbohydrate amount and carbohydrate quality.\n"
            "4. Fiber, protein, fat quality, sodium, saturated fat, and added sugar.\n"
            "5. Other clinical conditions and allergies.\n"
            "6. Cultural suitability, only if it does not conflict with the above priorities.\n"
            "If cultural preference conflicts with glucose control or clinical suitability, choose clinical suitability."
        ),
        (
            "## Cultural and Practical Preferences\n"
            "- The meal must be halal: no pork and no alcohol.\n"
            "- Saudi cultural suitability is preferred only when it does not conflict with diabetes safety, "
            "glucose control, carbohydrate moderation, fiber adequacy, sodium control, and overall clinical suitability.\n"
            "- Use common, familiar, and easily available foods in Saudi households. "
            "Avoid uncommon or less typical foods such as turkey, freekeh, quinoa, kale, or specialty diet products unless the patient explicitly requests them.\n"
            "- Prefer practical local options such as chicken, fish, eggs, tuna, lean beef in moderation, low-fat laban or yogurt, cucumber, lettuce, tomato, zucchini, okra, eggplant, cauliflower, broccoli, green beans, lentils, beans, small portions of brown rice, whole wheat bread, or oats.\n"
            "- Do not prioritize traditional Saudi dishes if they lead to high carbohydrate load, high glycemic impact, high sodium, or poor suitability for the patient's glucose status.\n"
            "- You may adapt familiar Saudi-style meals by reducing refined rice, bread, dates, added fats, and salt, "
            "and by increasing non-starchy vegetables, lean protein, and fiber-rich components.\n"
            "- Cultural preference is secondary. Clinical safety for Type 2 Diabetes is the highest priority."
)
    ]

    if patient.allergies:
        allergen_list = ", ".join(patient.allergies)
        sections.append(
            f"## Allergy Constraint\n"
            f"The patient is allergic to: {allergen_list}.\n"
            "STRICTLY exclude all ingredients containing or derived from these allergens "
            "from every meal component. This is a hard safety requirement — no exceptions."
        )

    if guidelines:
        lines = "\n".join(f"- {g}" for g in guidelines)
        sections.append(f"## Relevant Clinical Guidelines\n{lines}")

    sections.append(
        "## Output Format Instructions\n"
        "Return a JSON object with exactly this structure:\n"
        + _OUTPUT_SCHEMA
        + "\n\nField notes for each component:\n"
        "- `grams`: the weight in grams of this component as served. Required, must be > 0.\n"
        "- `gi_value`: the glycaemic index of this component on the standard 0-110 glucose "
        "scale. Use 0 for foods containing no available carbohydrate.\n\n"
        "Make the three meals meaningfully distinct from each other. "
        "Return ONLY valid JSON. No prose, no markdown fences."
    )

    return "\n\n".join(sections)
