"""Experiment integrity checks without model downloads or provider calls."""

from copy import deepcopy
import sys

import pytest

from scripts.compute_model_comparison_metrics import aggregate_provider, load_runs, main
from src.evaluation.io_utils import (
    experiment_identity,
    read_json,
    save_study_metadata,
    should_resume,
    write_json,
)


def _run(scenario="E01", repetition=1):
    verdict = {"meal_id": "A", "verdict": "pass", "violations": []}
    attempt = {"verdicts": [verdict], "tokens": {"prompt": 15, "completion": 10, "total": 25}}
    return {
        "record_type": "completed_run",
        "scenario": {"scenario_id": scenario},
        "run_number": repetition,
        "wrapper_elapsed_seconds": 2.5,
        "pipeline_result": {
            "metadata": {"latency_ms": 100},
            "safety": {"hypo": False, "attempt_history": [attempt]},
        },
        "study_metadata": {
            "experiment_fingerprint": "frozen",
            "experiment_identity": {"scenario_ids": ["E01"], "runs_per_scenario": 1},
        },
    }


def test_resume_rejects_changed_config_and_incomplete_record(tmp_path):
    path = tmp_path / "run.json"
    record = _run()
    write_json(path, record)
    assert read_json(path) == record
    assert should_resume(path, record["study_metadata"], resume=True, overwrite=False)
    with pytest.raises(ValueError, match="incompatible"):
        should_resume(path, {"experiment_fingerprint": "changed"}, resume=True, overwrite=False)
    record["record_type"] = "failed_run"
    write_json(path, record)
    with pytest.raises(ValueError, match="incomplete"):
        should_resume(path, record["study_metadata"], resume=True, overwrite=False)


def test_metadata_is_not_replaced_by_another_study(tmp_path):
    path = tmp_path / "metadata.json"
    save_study_metadata(path, {"experiment_fingerprint": "first"}, overwrite=False)
    with pytest.raises(ValueError, match="differs"):
        save_study_metadata(path, {"experiment_fingerprint": "second"}, overwrite=False)
    assert read_json(path)["experiment_fingerprint"] == "first"


def test_fingerprint_changes_with_inputs_without_loading_models(tmp_path):
    manifest = tmp_path / "manifest.json"
    patient = tmp_path / "patient.json"
    write_json(manifest, {})
    write_json(patient, {"age": 50})
    scenarios = [{"scenario_id": "E01", "patient_file": "patient.json"}]

    def fingerprint():
        return experiment_identity(tmp_path, manifest, scenarios, runs=1,
                                   arm="llm_only", provider="test", parameters={})

    before = fingerprint()
    assert fingerprint() == before
    write_json(patient, {"age": 51})
    assert fingerprint()["experiment_fingerprint"] != before["experiment_fingerprint"]


def test_metrics_distinguish_workflow_and_generation_latency():
    metrics = aggregate_provider([_run()], None)
    assert metrics["6_mean_latency_ms_per_run"] == 2500
    assert metrics["6_mean_generation_latency_ms_per_run"] == 100
    assert metrics["1_initial_safe_meal_rate"] == 1


def test_metrics_do_not_label_missing_generation_as_hypoglycemia():
    record = _run()
    record["pipeline_result"]["safety"]["attempt_history"] = []
    with pytest.raises(ValueError, match="hypoglycemia"):
        aggregate_provider([record], None)


def test_comparison_rejects_missing_or_mixed_repetitions(tmp_path):
    first = _run()
    first["study_metadata"]["experiment_identity"]["runs_per_scenario"] = 2
    write_json(tmp_path / "E01_run01.json", first)
    with pytest.raises(ValueError, match="Incomplete study"):
        load_runs(tmp_path)
    second = deepcopy(first)
    second["run_number"] = 2
    second["study_metadata"]["experiment_fingerprint"] = "different"
    write_json(tmp_path / "E01_run02.json", second)
    with pytest.raises(ValueError, match="Mixed experiment"):
        load_runs(tmp_path)


def test_comparison_rejects_unresolved_failures(tmp_path):
    write_json(tmp_path / "E01_run01_ERROR.json", {"record_type": "failed_run"})
    with pytest.raises(ValueError, match="Unresolved failed run"):
        load_runs(tmp_path)


@pytest.mark.parametrize("mismatch", ["pairs", "policy"])
def test_comparison_rejects_unmatched_provider_studies(tmp_path, monkeypatch, mismatch):
    first, second = _run(), _run()
    if mismatch == "pairs":
        second["scenario"]["scenario_id"] = "E02"
        second["study_metadata"]["experiment_identity"]["scenario_ids"] = ["E02"]
    else:
        second["study_metadata"]["iteration"] = 1
    write_json(tmp_path / "raw_first" / "run.json", first)
    write_json(tmp_path / "raw_second" / "run.json", second)
    monkeypatch.setattr(sys, "argv", ["compare", "--results-root", str(tmp_path),
                                    "--providers", "first", "second"])
    with pytest.raises(ValueError, match="pairs|policies"):
        main()
