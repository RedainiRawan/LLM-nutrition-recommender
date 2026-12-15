from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def _module(name: str, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _load_runner(monkeypatch):
    root = Path(__file__).resolve().parents[1]

    monkeypatch.setitem(
        sys.modules,
        "src.evaluation.io_utils",
        _module(
            "src.evaluation.io_utils",
            read_json=lambda *_: {},
            sha256_file=lambda *_: "sha",
            write_json=lambda *_: None,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "src.evaluation.sklearn_compat",
        _module(
            "src.evaluation.sklearn_compat",
            capture_sklearn_artifact_warnings=lambda: None,
            runtime_sklearn_metadata=lambda: {},
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "src.input.energy",
        _module("src.input.energy", estimate_energy=lambda *_: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "src.input.patient_profile",
        _module("src.input.patient_profile", PatientProfile=object),
    )

    config = SimpleNamespace(
        policy=SimpleNamespace(hypo_short_circuits=True),
        glucose_aware=SimpleNamespace(hypo_threshold=70.0),
    )
    monkeypatch.setitem(
        sys.modules,
        "src.validation.safety_config",
        _module(
            "src.validation.safety_config",
            load_safety_config=lambda: config,
        ),
    )

    path = root / "scripts" / "run_safety_evaluation.py"
    spec = importlib.util.spec_from_file_location("evaluation_runner_for_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_hypoglycemia_run_does_not_initialize_rag_resources(monkeypatch):
    runner = _load_runner(monkeypatch)
    calls = []

    def recommend(patient, *, collection, embedder, reranker, max_regenerations, provider=None):
        calls.append((collection, embedder, reranker, max_regenerations, provider))
        return {"status": "hypoglycemia", "patient_id": patient.patient_id}

    monkeypatch.setitem(
        sys.modules,
        "src.rag.recommend",
        _module("src.rag.recommend", recommend_meal_iter2_safe=recommend),
    )

    class MustNotConstruct:
        def __init__(self, *args, **kwargs):
            raise AssertionError("RAG resources must not initialize for hypoglycemia.")

    monkeypatch.setitem(
        sys.modules,
        "src.rag.embedder",
        _module("src.rag.embedder", Embedder=MustNotConstruct),
    )
    monkeypatch.setitem(
        sys.modules,
        "src.rag.reranker",
        _module("src.rag.reranker", Reranker=MustNotConstruct),
    )
    monkeypatch.setitem(
        sys.modules,
        "src.rag.vector_store",
        _module(
            "src.rag.vector_store",
            get_collection=lambda *_: (_ for _ in ()).throw(
                AssertionError("Vector store must not load for hypoglycemia.")
            ),
        ),
    )

    engine = runner.initialize_engine(iteration=2, max_regenerations=2)
    result = engine(SimpleNamespace(patient_id="H02", current_glucose=70.0))

    assert result["status"] == "hypoglycemia"
    assert calls == [(None, None, None, 2, None)]
