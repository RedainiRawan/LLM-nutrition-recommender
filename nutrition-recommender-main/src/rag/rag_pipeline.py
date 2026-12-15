"""Orchestrates the full RAG flow: query → retrieve → rerank → return top chunks."""

import logging
from src.input.patient_profile import PatientProfile
from src.glucose.glucose_predictor import GlucosePrediction

logger = logging.getLogger(__name__)


def retrieve_guidelines(
    patient: PatientProfile,
    glucose_pred: GlucosePrediction,
    top_n: int = 7,
) -> list[str]:
    """Run the full RAG pipeline and return 3–7 guideline text chunks.

    Flow: query_builder → embedder (query) → vector_store.query → reranker
    """
    raise NotImplementedError
