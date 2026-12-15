"""Load and validate JSONL chunk files from data/chunks/."""

import json
from pathlib import Path

REQUIRED = ("chunk_id", "text", "domain", "chunk_type")


def load_chunks(chunks_dir: str) -> list[dict]:
    files = sorted(Path(chunks_dir).glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl chunk files in {chunks_dir}")

    chunks: list[dict] = []
    seen: set[str] = set()
    for fp in files:
        for ln_no, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                c = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{fp.name}:{ln_no} invalid JSON: {e}")
            missing = [k for k in REQUIRED if not c.get(k)]
            if missing:
                raise ValueError(f"{fp.name}:{ln_no} missing/empty {missing}")
            if not c["text"].strip():
                raise ValueError(f"{fp.name}:{ln_no} empty text")
            if c["chunk_id"] in seen:
                raise ValueError(f"Duplicate chunk_id: {c['chunk_id']}")
            seen.add(c["chunk_id"])
            chunks.append(c)
    return chunks
