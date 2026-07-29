"""Immutable experiment configuration and canonical configuration hashing."""

from __future__ import annotations

import csv
import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


class ConfigurationError(ValueError):
    """Raised when a profile or resolved experiment is invalid."""


@dataclass(frozen=True)
class ResolvedConfig:
    profile: str
    effective_limit: int
    languages: tuple[dict[str, str], ...]
    data: dict[str, Any]
    sha256: str
    canonical: bool


def _toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_languages() -> list[dict[str, str]]:
    with (CONFIG_DIR / "languages.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "order",
        "flores_code",
        "display_name",
        "iso639_3",
        "script",
        "wals_id",
        "wals_name",
        "glottocode",
        "mapping_basis",
        "mapping_note",
        "stanza_lang",
        "pos_supported",
        "wals_family",
        "wals_genus",
        "wals_macroarea",
        "wals_latitude",
        "wals_longitude",
    }
    if not rows or set(rows[0]) != required:
        raise ConfigurationError("config/languages.csv has an invalid schema")
    codes = [row["flores_code"] for row in rows]
    if len(codes) != len(set(codes)):
        raise ConfigurationError("duplicate FLORES code in language manifest")
    orders = [int(row["order"]) for row in rows]
    if orders != list(range(1, len(rows) + 1)):
        raise ConfigurationError("language manifest order must be contiguous and canonical")
    return rows


def resolve(
    profile: str, limit: int | None = None, *, compile_enabled: bool = True
) -> ResolvedConfig:
    experiment = _toml(CONFIG_DIR / "experiment.toml")
    profiles = _toml(CONFIG_DIR / "profiles.toml")["profiles"]
    if profile not in profiles:
        raise ConfigurationError(f"unknown profile: {profile}")
    profile_data = profiles[profile]
    canonical_limit = int(profile_data["limit"])
    if limit is not None and limit <= 0:
        raise ConfigurationError("--limit must be positive")
    effective_limit = canonical_limit if limit is None else min(int(limit), canonical_limit)
    manifest = {row["flores_code"]: row for row in load_languages()}
    missing = [code for code in profile_data["languages"] if code not in manifest]
    if missing:
        raise ConfigurationError(f"profile references unknown languages: {', '.join(missing)}")
    selected = tuple(manifest[code] for code in profile_data["languages"])
    runtime = dict(experiment["runtime"])
    runtime["compile"] = compile_enabled
    merged: dict[str, Any] = {
        "experiment": experiment["experiment"],
        "runtime": runtime,
        "deletion": experiment["deletion"],
        "typology": experiment["typology"],
        "profile": profile,
        "effective_limit": effective_limit,
        "languages": list(selected),
    }
    encoded = json.dumps(merged, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return ResolvedConfig(
        profile=profile,
        effective_limit=effective_limit,
        languages=selected,
        data=merged,
        sha256=hashlib.sha256(encoded).hexdigest(),
        canonical=effective_limit == canonical_limit and compile_enabled,
    )


def config_for_run(profile: str, run: dict[str, Any]) -> ResolvedConfig:
    """Resolve a consumer configuration from the immutable single-score manifest."""
    if run.get("profile") != profile:
        raise ConfigurationError("run profile does not match supplied --profile")
    config = resolve(
        profile, int(run["effective_limit"]), compile_enabled=bool(run["compile_enabled"])
    )
    if config.sha256 != run.get("config_sha256"):
        raise ConfigurationError("run manifest configuration hash is inconsistent")
    return config
