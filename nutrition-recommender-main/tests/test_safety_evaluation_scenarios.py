from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_scenario_manifest_has_prespecified_counts_and_activity_coverage():
    manifest=json.loads((ROOT/"data/evaluation/safety_scenarios_manifest.json").read_text(encoding="utf-8"))
    scenarios=manifest["scenarios"]
    assert len(scenarios)==33
    assert sum(item["generation_eligible"] for item in scenarios)==30
    assert sum(not item["generation_eligible"] for item in scenarios)==3
    canonical=Counter(item["expected_canonical_activity_level"] for item in scenarios)
    assert set(canonical)=={"sedentary","low_active","active","very_active"}
    assert min(canonical.values()) >= 8
    assert sum("legacy_activity_alias" in item["coverage_tags"] for item in scenarios)==3


def test_every_scenario_file_matches_manifest_activity_fields():
    manifest=json.loads((ROOT/"data/evaluation/safety_scenarios_manifest.json").read_text(encoding="utf-8"))
    aliases={"lightly_active":"low_active","moderately_active":"active","extra_active":"very_active"}
    for item in manifest["scenarios"]:
        patient=json.loads((ROOT/item["patient_file"]).read_text(encoding="utf-8"))
        raw=patient["physical_activity_level"]
        assert raw==item["input_activity_level"]
        assert aliases.get(raw,raw)==item["expected_canonical_activity_level"]
        assert len(patient["cgm_readings"])==20
