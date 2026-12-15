"""Run 3-configuration comparison: LLM Only / LLM+RAG / Full Framework."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.input.patient_profile import PatientProfile

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CONFIGS = ["llm_only", "llm_rag", "full"]


class EvaluationReport:
    """Container for per-configuration results."""

    def __init__(self) -> None:
        self.results: dict[str, list[dict]] = {c: [] for c in CONFIGS}


def run_evaluation(
    test_patients: list[PatientProfile],
    configs: list[str] = CONFIGS,
) -> EvaluationReport:
    """Run each config for all test patients and collect results.

    Collects: generated meals, nutritional compliance rate,
    glucose impact scores, guideline adherence (when RAG is on).
    """
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError("Load test patients and call run_evaluation().")


if __name__ == "__main__":
    main()
