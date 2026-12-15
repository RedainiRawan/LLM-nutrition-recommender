"""CLI entry point: run the Iteration 1 meal recommender for a sample patient."""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.input.patient_profile import PatientProfile
from src.pipeline import recommend_meal_iter1

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_SAMPLE_PATIENT = PatientProfile(
    patient_id="P001",
    age=52,
    gender="male",
    weight=90.0,
    height=175.0,
    diabetes_duration=7,
    smoking_years=0,
    conditions=["hypertension"],
    cgm_readings=[140, 142, 145, 148, 150, 148, 146, 145, 144, 143,
                  142, 141, 140, 140, 139, 138, 137, 136, 135, 145],
    requested_meal_type="lunch",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Iteration 1 meal recommender.")
    parser.add_argument(
        "--patient",
        metavar="JSON_PATH",
        help="Path to a patient JSON file. Uses built-in sample patient if omitted.",
    )
    args = parser.parse_args()

    if args.patient:
        with open(args.patient) as f:
            patient = PatientProfile(**json.load(f))
    else:
        patient = _SAMPLE_PATIENT

    result = recommend_meal_iter1(patient)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
