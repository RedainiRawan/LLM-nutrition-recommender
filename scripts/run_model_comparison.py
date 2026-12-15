"""Config-driven entry point for the GPT vs Llama comparison.

Edit config/model_comparison.yaml (providers, patient subset, runs per
patient, iteration, etc.) then just run this script — no CLI flags needed:

    python scripts/run_model_comparison.py

It calls scripts/run_safety_evaluation.py once per configured provider (each
writes to its own results/safety_evaluation/raw_<provider>/ directory, so the
arms never collide) and then scripts/compute_model_comparison_metrics.py to
produce the 6-metric comparison report. Each sub-run streams its own live
output exactly as if you'd typed the underlying command yourself — this
script only assembles the arguments from the config file.

To override the config for a one-off run without editing the file, pass
--config pointing at a different YAML file with the same shape.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "model_comparison.yaml"


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_provider(python: str, provider: str, cfg: dict) -> None:
    args = [
        python, str(ROOT / "scripts" / "run_safety_evaluation.py"),
        "--provider", provider,
        "--runs", str(cfg["runs_per_patient"]),
        "--iteration", str(cfg["iteration"]),
        "--max-regenerations", str(cfg["max_regenerations"]),
        "--execute",
    ]
    if cfg.get("patients"):
        for scenario_id in cfg["patients"]:
            args += ["--scenario", scenario_id]
    if cfg.get("skip_simulation"):
        args.append("--skip-simulation")
    if cfg.get("resume", True):
        args.append("--resume")

    print(f"\n{'=' * 70}\nRunning provider: {provider}\n{'=' * 70}")
    print(" ".join(args))
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    providers = cfg.get("providers") or []
    if not providers:
        raise SystemExit(f"{args.config}: 'providers' list is empty.")

    python = sys.executable
    for provider in providers:
        run_provider(python, provider, cfg)

    print(f"\n{'=' * 70}\nComputing comparison metrics\n{'=' * 70}")
    subprocess.run(
        [
            python, str(ROOT / "scripts" / "compute_model_comparison_metrics.py"),
            "--providers", *providers,
        ],
        cwd=ROOT, check=True,
    )


if __name__ == "__main__":
    main()
