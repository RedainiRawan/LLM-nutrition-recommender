"""Small I/O helpers shared by evaluation scripts."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import tempfile
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> Path:
    """Replace a complete record atomically so interrupted writes cannot resume."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return output


def write_csv(path: str | Path, records: list[dict[str, Any]]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        output.write_text("", encoding="utf-8")
        return output
    fieldnames: list[str] = []
    seen: set[str] = set()
    for record in records:
        for key in record:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return output


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_to_dict(value: Any) -> Any:
    """Serialize the models, dataclasses and enums used by all runners."""
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "as_dict") and callable(value.as_dict):
        return model_to_dict(value.as_dict())
    if hasattr(value, "model_dump"):
        return model_to_dict(value.model_dump())
    if isinstance(value, dict):
        return {key: model_to_dict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [model_to_dict(item) for item in value]
    if hasattr(value, "__dict__"):
        return {key: model_to_dict(item) for key, item in vars(value).items()
                if not key.startswith("_")}
    return value


def experiment_identity(
    root: Path, manifest_path: Path, scenarios: list[dict], *,
    runs: int, arm: str, provider: str, parameters: dict,
) -> dict:
    """Fingerprint inputs and implementation without loading model dependencies.

    No environment variables or credentials enter the identity. Store the full
    identity alongside its hash so incompatible resume attempts are explainable.
    """
    paths = {manifest_path.resolve()}
    requirements = root / "requirements.txt"
    if requirements.is_file():
        paths.add(requirements.resolve())
    for directory, pattern in (("src", "*.py"), ("scripts", "*.py"),
                               ("config", "*.yaml"), ("config", "*.json"),
                               ("models", "*.keras"), ("models", "*.pkl"),
                               ("data/chunks", "*.jsonl"), ("carbmetsim/templates", "*.txt")):
        paths.update(path.resolve() for path in (root / directory).rglob(pattern))
    paths.update((root / scenario["patient_file"]).resolve() for scenario in scenarios)
    binary = root / "carbmetsim/src/carbmetsim"
    if binary.is_file():
        paths.add(binary.resolve())
    packages = {}
    for name in ("numpy", "pydantic", "openai", "tensorflow", "keras",
                 "scikit-learn", "chromadb", "sentence-transformers", "torch", "joblib", "pyyaml"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    identity = {
        "arm": arm,
        "provider": provider,
        "runs_per_scenario": runs,
        "scenario_ids": sorted(item["scenario_id"] for item in scenarios),
        "parameters": parameters,
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "packages": packages,
        "files": {str(path.relative_to(root)) if path.is_relative_to(root) else str(path):
                  sha256_file(path) for path in sorted(paths)},
    }
    encoded = json.dumps(identity, sort_keys=True).encode("utf-8")
    return {"experiment_fingerprint": hashlib.sha256(encoded).hexdigest(),
            "experiment_identity": identity}


def should_resume(path: Path, metadata: dict, *, resume: bool, overwrite: bool) -> bool:
    """Skip only a completed record from the exact same experiment."""
    if not path.exists():
        return False
    if overwrite:
        return False
    if not resume:
        raise FileExistsError(f"{path} exists. Use --resume or a new output directory.")
    record = read_json(path)
    fingerprint = record.get("study_metadata", {}).get("experiment_fingerprint")
    if record.get("record_type") != "completed_run" or not fingerprint or (
        fingerprint != metadata["experiment_fingerprint"]
    ):
        raise ValueError(f"Cannot resume incompatible or incomplete record: {path}. "
                         "Use a new output directory for this experiment.")
    return True


def save_study_metadata(path: Path, metadata: dict, *, overwrite: bool) -> None:
    """Keep the study manifest consistent with the records it describes."""
    if path.exists() and not overwrite:
        previous = read_json(path)
        if previous.get("experiment_fingerprint") != metadata["experiment_fingerprint"]:
            raise ValueError(f"Study configuration differs from {path}; use a new output directory.")
        return
    write_json(path, metadata)
