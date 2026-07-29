"""Atomic, schema-checked result artifacts and run provenance."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"

SINGLE_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("profile", pa.string()),
        ("config_sha256", pa.string()),
        ("flores_id", pa.int32()),
        ("language", pa.string()),
        ("token_index", pa.int32()),
        ("char_start", pa.int32()),
        ("char_end", pa.int32()),
        ("gold_id", pa.int32()),
        ("predicted_id", pa.int32()),
        ("exact_match", pa.bool_()),
        ("nll_bits", pa.float64()),
        ("sentence_chars", pa.int32()),
        ("sentence_bytes", pa.int32()),
        ("eligible_tokens", pa.int32()),
    ]
)
CURVE_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("profile", pa.string()),
        ("config_sha256", pa.string()),
        ("flores_id", pa.int32()),
        ("language", pa.string()),
        ("deletion_rate", pa.float64()),
        ("replicate", pa.int32()),
        ("eligible_tokens", pa.int32()),
        ("selected_tokens", pa.int32()),
        ("correct_tokens", pa.int32()),
        ("nll_bits", pa.float64()),
    ]
)
POS_LABEL_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("profile", pa.string()),
        ("config_sha256", pa.string()),
        ("flores_id", pa.int32()),
        ("language", pa.string()),
        ("token_index", pa.int32()),
        ("char_start", pa.int32()),
        ("char_end", pa.int32()),
        ("stanza_word_index", pa.int32()),
        ("stanza_word_start", pa.int32()),
        ("stanza_word_end", pa.int32()),
        ("upos", pa.string()),
        ("group", pa.string()),
    ]
)
POS_AUDIT_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("profile", pa.string()),
        ("config_sha256", pa.string()),
        ("flores_id", pa.int32()),
        ("language", pa.string()),
        ("status", pa.string()),
        ("eligible_tokens", pa.int32()),
        ("aligned_tokens", pa.int32()),
        ("unaligned_tokens", pa.int32()),
        ("whitespace_only_count", pa.int32()),
        ("cross_token_count", pa.int32()),
        ("overlapping_count", pa.int32()),
        ("multiword_token_count", pa.int32()),
        ("missing_upos_count", pa.int32()),
    ]
)


class ArtifactError(RuntimeError):
    pass


def run_dir(run_id: str) -> Path:
    if not run_id or Path(run_id).name != run_id:
        raise ArtifactError("run ID must be a single non-empty path component")
    return OUTPUTS / run_id


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def read_run(run_id: str) -> dict[str, Any]:
    path = run_dir(run_id) / "run.json"
    if not path.exists():
        raise ArtifactError("single scoring must create run.json first")
    return json.loads(path.read_text(encoding="utf-8"))


def create_run(run_id: str, config: Any, provenance: dict[str, Any]) -> dict[str, Any]:
    path = run_dir(run_id) / "run.json"
    run = {
        "run_id": run_id,
        "profile": config.profile,
        "effective_limit": config.effective_limit,
        "config_sha256": config.sha256,
        "canonical": config.canonical,
        "compile_enabled": bool(config.data["runtime"]["compile"]),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "provenance": provenance,
    }
    if path.exists():
        existing = read_run(run_id)
        if {
            key: existing.get(key)
            for key in ("profile", "effective_limit", "config_sha256", "compile_enabled")
        } != {
            key: run[key]
            for key in ("profile", "effective_limit", "config_sha256", "compile_enabled")
        }:
            raise ArtifactError("refusing to overwrite a different configuration run directory")
        return existing
    write_json_atomic(path, run)
    return run


def write_parquet_atomic(path: Path, rows: Iterable[dict[str, Any]], schema: pa.Schema) -> None:
    data = list(rows)
    table = pa.Table.from_pylist(data, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


def read_validated_shard(path: Path, schema: pa.Schema, config_sha256: str) -> pa.Table:
    table = pq.read_table(path)
    if table.schema != schema:
        raise ArtifactError(f"invalid schema: {path}")
    hashes = set(table.column("config_sha256").to_pylist())
    if hashes != {config_sha256}:
        raise ArtifactError(f"invalid configuration hash: {path}")
    return table


def expected_shard_path(
    run_id: str, experiment: str, language: str, first_id: int, last_id: int
) -> Path:
    return run_dir(run_id) / experiment / language / f"part-{first_id:06d}-{last_id:06d}.parquet"


def inventory() -> dict[str, str]:
    import importlib.metadata

    packages = (
        "torch",
        "transformers",
        "datasets",
        "numpy",
        "pandas",
        "pyarrow",
        "stanza",
        "reparo",
    )
    return {name: importlib.metadata.version(name) for name in packages}
