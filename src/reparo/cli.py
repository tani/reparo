"""Single argparse workflow for preparing, scoring, analyzing, and plotting runs."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from typing import Any

from . import artifacts
from .config import ConfigurationError, config_for_run, resolve


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reparo")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--resource", required=True, choices=("flores", "pos", "wals"))
    prepare.add_argument("--profile", choices=("phase1", "full"))
    prepare.add_argument("--limit", type=int)
    score = sub.add_parser("score")
    score.add_argument("--profile", required=True, choices=("phase1", "full"))
    score.add_argument("--experiment", required=True, choices=("single", "curves", "pos"))
    score.add_argument("--run-id", required=True)
    score.add_argument("--limit", type=int)
    score.add_argument("--no-compile", action="store_true")
    for name in ("aggregate", "analyze", "plot"):
        command = sub.add_parser(name)
        command.add_argument("--profile", required=True, choices=("phase1", "full"))
        command.add_argument("--run-id", required=True)
    return parser


def _sidecar(run_id: str, command: str, config: Any, extra: dict[str, Any] | None = None) -> None:
    payload = {
        "command": command,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "profile": config.profile,
        "effective_limit": config.effective_limit,
        "config_sha256": config.sha256,
        "inventory": artifacts.inventory(),
        **(extra or {}),
    }
    artifacts.write_json_atomic(artifacts.run_dir(run_id) / f"{command}.json", payload)


def _run_config(args: argparse.Namespace):
    run = artifacts.read_run(args.run_id)
    config = config_for_run(args.profile, run)
    if getattr(args, "limit", None) is not None and args.limit != config.effective_limit:
        raise ConfigurationError("consumer --limit conflicts with run manifest effective limit")
    if getattr(args, "no_compile", False) and run["compile_enabled"]:
        raise ConfigurationError("--no-compile conflicts with compiled run manifest")
    return config, run


def _single_rows(run_id: str, config: Any) -> dict[tuple[str, int], list[dict[str, Any]]]:
    result: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for path in sorted((artifacts.run_dir(run_id) / "single").rglob("*.parquet")):
        table = artifacts.read_validated_shard(path, artifacts.SINGLE_SCHEMA, config.sha256)
        for row in table.to_pylist():
            result.setdefault((row["language"], row["flores_id"]), []).append(row)
    if not result:
        raise artifacts.ArtifactError("single score shards are required before POS scoring")
    for rows in result.values():
        rows.sort(key=lambda row: row["token_index"])
    return result


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "doctor":
            from .runtime import doctor

            details = doctor(resolve("phase1"))
            print(json.dumps(details, sort_keys=True, indent=2))
            return 0
        if args.command == "prepare":
            if args.resource == "wals":
                if args.profile is not None or args.limit is not None:
                    raise ConfigurationError("WALS preparation takes no profile or limit")
                from .typology import prepare_wals

                print(json.dumps(prepare_wals(resolve("full")), sort_keys=True))
                return 0
            if args.profile is None:
                raise ConfigurationError("--profile is required for FLORES and POS preparation")
            config = resolve(args.profile, args.limit)
            if args.resource == "flores":
                from .flores import load_aligned

                datasets = load_aligned(config)
                print(
                    json.dumps({code: len(data) for code, data in datasets.items()}, sort_keys=True)
                )
                return 0
            from .pos import prepare_resources

            prepare_resources(config)
            return 0
        if args.command == "score":
            if args.experiment == "single":
                config = resolve(args.profile, args.limit, compile_enabled=not args.no_compile)
                from .runtime import load_model

                model, tokenizer, provenance = load_model(config)
                run = artifacts.create_run(args.run_id, config, provenance)
            else:
                config, run = _run_config(args)
                model = tokenizer = None
            from .flores import load_aligned

            datasets = load_aligned(config)
            if args.experiment in ("single", "curves"):
                if args.experiment == "curves":
                    from .runtime import load_model

                    model, tokenizer, provenance = load_model(
                        config, compile_encoder=bool(run["compile_enabled"])
                    )
                from .scoring import write_experiment_shards

                write_experiment_shards(
                    model, tokenizer, datasets, args.run_id, config, args.experiment
                )
                _sidecar(
                    args.run_id, f"score-{args.experiment}", config, {"provenance": provenance}
                )
            else:
                from .pos import score_pos

                score_pos(datasets, _single_rows(args.run_id, config), args.run_id, config)
                _sidecar(args.run_id, "score-pos", config)
            return 0
        config, run = _run_config(args)
        if args.command == "aggregate":
            from .metrics import aggregate

            aggregate(args.run_id, config)
            _sidecar(args.run_id, "aggregate", config)
            return 0
        if args.command == "analyze":
            from .analysis import analyze

            analyze(args.run_id, config)
            _sidecar(args.run_id, "analyze", config)
            return 0
        if args.command == "plot":
            from .plotting import plot

            plot(args.run_id, config)
            _sidecar(args.run_id, "plot", config)
            return 0
    except (ConfigurationError, artifacts.ArtifactError, RuntimeError) as error:
        raise SystemExit(f"reparo: {error}") from error
    raise AssertionError("unreachable")
