"""Memory-bounded all-position and deletion-curve masked-token scoring."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch

from .artifacts import (
    CURVE_SCHEMA,
    SINGLE_SCHEMA,
    expected_shard_path,
    read_validated_shard,
    write_parquet_atomic,
)
from .config import ResolvedConfig


class ScoringError(RuntimeError):
    pass


def masked_logits(
    model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor, target_mask: torch.Tensor
) -> torch.Tensor:
    """Return logits only for selected positions, preserving boolean row-major order."""
    output = model.model(input_ids=input_ids, attention_mask=attention_mask)
    hidden = output.last_hidden_state[target_mask]
    return model.decoder(model.head(hidden))


def nll_bits(logits: torch.Tensor, gold_ids: torch.Tensor) -> torch.Tensor:
    log_z = torch.logsumexp(logits.float(), dim=-1)
    gold = logits.float().gather(1, gold_ids[:, None]).squeeze(1)
    return (log_z - gold) / math.log(2)


def _device(model: Any) -> torch.device:
    """Use the model's device; production models are always preflighted CUDA."""
    return next(model.parameters()).device


def tokenize_sentence(tokenizer: Any, sentence: str, config: ResolvedConfig) -> dict[str, Any]:
    encoded = tokenizer(
        sentence,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=True,
        return_special_tokens_mask=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    ids = encoded["input_ids"][0]
    attention = encoded["attention_mask"][0]
    special = encoded["special_tokens_mask"][0]
    offsets = encoded["offset_mapping"][0]
    if int(attention.sum()) > config.data["experiment"]["max_sequence_length"]:
        raise ScoringError("tokenized sentence exceeds 8192 positions; refusing truncation")
    eligible = attention.bool() & ~special.bool()
    for token_id in tokenizer.all_special_ids:
        eligible &= ids.ne(token_id)
    positions = eligible.nonzero(as_tuple=False).flatten()
    if not len(positions):
        raise ScoringError("sentence has no eligible target tokens")
    if len(positions) > config.data["experiment"]["max_single_mask_batch"]:
        raise ScoringError("sentence exceeds all-position mask batch ceiling")
    return {
        "input_ids": ids,
        "attention_mask": attention,
        "offsets": offsets,
        "positions": positions,
    }


def score_single_sentence(
    model: Any, tokenizer: Any, sentence: str, config: ResolvedConfig
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    tokenized = tokenize_sentence(tokenizer, sentence, config)
    device = _device(model)
    ids = tokenized["input_ids"].to(device)
    attention = tokenized["attention_mask"].to(device)
    positions = tokenized["positions"].to(device)
    count, length = len(positions), ids.numel()
    batch_ids = ids.expand(count, length).clone()
    rows = torch.arange(count, device=device)
    gold = ids[positions]
    batch_ids[rows, positions] = tokenizer.mask_token_id
    target_mask = torch.zeros((count, length), dtype=torch.bool, device=device)
    target_mask[rows, positions] = True
    with torch.inference_mode():
        logits = masked_logits(model, batch_ids, attention.expand(count, length), target_mask)
        predicted = logits.argmax(dim=-1)
        scores = nll_bits(logits, gold)
    return tokenized, gold.cpu(), predicted.cpu(), scores.cpu()


def single_records(
    model: Any,
    tokenizer: Any,
    language: str,
    row: dict[str, Any],
    run_id: str,
    config: ResolvedConfig,
) -> list[dict[str, Any]]:
    tokenized, gold, predicted, scores = score_single_sentence(
        model, tokenizer, row["sentence"], config
    )
    positions = tokenized["positions"].tolist()
    offsets = tokenized["offsets"].tolist()
    chars, byte_count, eligible = (
        len(row["sentence"]),
        len(row["sentence"].encode("utf-8")),
        len(positions),
    )
    return [
        {
            "run_id": run_id,
            "profile": config.profile,
            "config_sha256": config.sha256,
            "flores_id": int(row["id"]),
            "language": language,
            "token_index": index,
            "char_start": int(offsets[position][0]),
            "char_end": int(offsets[position][1]),
            "gold_id": int(gold[index]),
            "predicted_id": int(predicted[index]),
            "exact_match": bool(gold[index] == predicted[index]),
            "nll_bits": float(scores[index]),
            "sentence_chars": chars,
            "sentence_bytes": byte_count,
            "eligible_tokens": eligible,
        }
        for index, position in enumerate(positions)
    ]


def _curve_seed(language: str, flores_id: int, replicate: int) -> int:
    payload = f"20260729|{language}|{flores_id}|{replicate}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def curve_records(
    model: Any,
    tokenizer: Any,
    language: str,
    row: dict[str, Any],
    run_id: str,
    config: ResolvedConfig,
) -> list[dict[str, Any]]:
    tokenized = tokenize_sentence(tokenizer, row["sentence"], config)
    device = _device(model)
    ids, attention, positions = (
        tokenized[key].to(device) for key in ("input_ids", "attention_mask", "positions")
    )
    rates = config.data["deletion"]["proportions"]
    replicates = config.data["deletion"]["replicates"]
    count, length = len(positions), ids.numel()
    selections: list[tuple[float, int, torch.Tensor]] = []
    for rate in rates:
        selected_count = max(1, math.floor(rate * count + 0.5))
        for replicate in replicates:
            rng = np.random.Generator(
                np.random.PCG64(_curve_seed(language, int(row["id"]), replicate))
            )
            order = torch.tensor(rng.permutation(count), dtype=torch.long, device=device)
            selections.append((rate, replicate, positions[order[:selected_count]]))
    total_targets = sum(len(selected) for _, _, selected in selections)
    if total_targets > config.data["experiment"]["max_curve_targets"]:
        raise ScoringError("curve target count exceeds predeclared batch ceiling")
    batch_ids = ids.expand(len(selections), length).clone()
    target_mask = torch.zeros((len(selections), length), dtype=torch.bool, device=device)
    for index, (_, _, selected) in enumerate(selections):
        batch_ids[index, selected] = tokenizer.mask_token_id
        target_mask[index, selected] = True
    with torch.inference_mode():
        logits = masked_logits(
            model, batch_ids, attention.expand(len(selections), length), target_mask
        )
        gold = ids.expand(len(selections), length)[target_mask]
        predicted = logits.argmax(dim=-1)
        scores = nll_bits(logits, gold)
    records: list[dict[str, Any]] = []
    offset = 0
    for rate, replicate, selected in selections:
        span = len(selected)
        records.append(
            {
                "run_id": run_id,
                "profile": config.profile,
                "config_sha256": config.sha256,
                "flores_id": int(row["id"]),
                "language": language,
                "deletion_rate": float(rate),
                "replicate": int(replicate),
                "eligible_tokens": count,
                "selected_tokens": span,
                "correct_tokens": int(
                    (predicted[offset : offset + span] == gold[offset : offset + span]).sum()
                ),
                "nll_bits": float(scores[offset : offset + span].sum()),
            }
        )
        offset += span
    return records


def _single_work(
    tokenizer: Any, language: str, row: dict[str, Any], config: ResolvedConfig
) -> dict[str, Any]:
    tokenized = tokenize_sentence(tokenizer, row["sentence"], config)
    return {
        "language": language,
        "row": row,
        "tokenized": tokenized,
        "rows": len(tokenized["positions"]),
        "length": tokenized["input_ids"].numel(),
    }


def _curve_work(
    tokenizer: Any, language: str, row: dict[str, Any], config: ResolvedConfig
) -> dict[str, Any]:
    tokenized = tokenize_sentence(tokenizer, row["sentence"], config)
    positions = tokenized["positions"]
    selections: list[tuple[float, int, list[int]]] = []
    for rate in config.data["deletion"]["proportions"]:
        selected_count = max(1, math.floor(rate * len(positions) + 0.5))
        for replicate in config.data["deletion"]["replicates"]:
            rng = np.random.Generator(
                np.random.PCG64(_curve_seed(language, int(row["id"]), replicate))
            )
            selected = positions[
                torch.tensor(rng.permutation(len(positions))[:selected_count], dtype=torch.long)
            ]
            selections.append((rate, replicate, selected.tolist()))
    return {
        "language": language,
        "row": row,
        "tokenized": tokenized,
        "selections": selections,
        "rows": len(selections),
        "targets": sum(len(selected) for _, _, selected in selections),
        "length": tokenized["input_ids"].numel(),
    }


def _microbatches(
    work: list[dict[str, Any]], config: ResolvedConfig, *, curves: bool
) -> list[list[dict[str, Any]]]:
    """Pack independent padded sequences without ever joining their contexts."""
    maximum = config.data["experiment"]["microbatch_max_positions"]
    target_limit = config.data["experiment"]["max_curve_targets"]
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    rows = targets = length = 0
    for item in work:
        next_rows = rows + item["rows"]
        next_targets = targets + item.get("targets", 0)
        next_length = max(length, item["length"])
        overflow = next_rows * next_length > maximum or (curves and next_targets > target_limit)
        if current and overflow:
            batches.append(current)
            current, rows, targets, length = [], 0, 0, 0
        if not current and (
            item["rows"] * item["length"] > maximum
            or (curves and item.get("targets", 0) > target_limit)
        ):
            raise ScoringError("one sentence exceeds the configured microbatch ceiling")
        current.append(item)
        rows += item["rows"]
        targets += item.get("targets", 0)
        length = max(length, item["length"])
    if current:
        batches.append(current)
    return batches


def _single_microbatch_records(
    model: Any, tokenizer: Any, work: list[dict[str, Any]], run_id: str, config: ResolvedConfig
) -> list[dict[str, Any]]:
    device = _device(model)
    total_rows = sum(item["rows"] for item in work)
    length = max(item["length"] for item in work)
    input_ids = torch.full(
        (total_rows, length),
        int(getattr(tokenizer, "pad_token_id", 0) or 0),
        dtype=torch.long,
        device=device,
    )
    attention = torch.zeros((total_rows, length), dtype=torch.long, device=device)
    target_mask = torch.zeros((total_rows, length), dtype=torch.bool, device=device)
    gold: list[torch.Tensor] = []
    offset = 0
    for item in work:
        tokenized = item["tokenized"]
        rows, sentence_length = item["rows"], item["length"]
        ids = tokenized["input_ids"].to(device)
        positions = tokenized["positions"].to(device)
        input_ids[offset : offset + rows, :sentence_length] = ids.expand(rows, sentence_length)
        attention[offset : offset + rows, :sentence_length] = (
            tokenized["attention_mask"].to(device).expand(rows, sentence_length)
        )
        row_indices = torch.arange(offset, offset + rows, device=device)
        input_ids[row_indices, positions] = tokenizer.mask_token_id
        target_mask[row_indices, positions] = True
        gold.append(ids[positions])
        offset += rows
    gold_ids = torch.cat(gold)
    with torch.inference_mode():
        logits = masked_logits(model, input_ids, attention, target_mask)
        predicted = logits.argmax(dim=-1).cpu()
        scores = nll_bits(logits, gold_ids).cpu()
    gold = gold_ids.cpu()
    records: list[dict[str, Any]] = []
    offset = 0
    for item in work:
        row, tokenized, count = item["row"], item["tokenized"], item["rows"]
        positions, offsets = tokenized["positions"].tolist(), tokenized["offsets"].tolist()
        chars, byte_count = len(row["sentence"]), len(row["sentence"].encode("utf-8"))
        for index, position in enumerate(positions):
            records.append(
                {
                    "run_id": run_id,
                    "profile": config.profile,
                    "config_sha256": config.sha256,
                    "flores_id": int(row["id"]),
                    "language": item["language"],
                    "token_index": index,
                    "char_start": int(offsets[position][0]),
                    "char_end": int(offsets[position][1]),
                    "gold_id": int(gold[offset + index]),
                    "predicted_id": int(predicted[offset + index]),
                    "exact_match": bool(gold[offset + index] == predicted[offset + index]),
                    "nll_bits": float(scores[offset + index]),
                    "sentence_chars": chars,
                    "sentence_bytes": byte_count,
                    "eligible_tokens": count,
                }
            )
        offset += count
    return records


def _curve_microbatch_records(
    model: Any, tokenizer: Any, work: list[dict[str, Any]], run_id: str, config: ResolvedConfig
) -> list[dict[str, Any]]:
    device = _device(model)
    total_rows = sum(item["rows"] for item in work)
    length = max(item["length"] for item in work)
    input_ids = torch.full(
        (total_rows, length),
        int(getattr(tokenizer, "pad_token_id", 0) or 0),
        dtype=torch.long,
        device=device,
    )
    attention = torch.zeros((total_rows, length), dtype=torch.long, device=device)
    target_mask = torch.zeros((total_rows, length), dtype=torch.bool, device=device)
    gold: list[torch.Tensor] = []
    offset = 0
    for item in work:
        tokenized, rows, sentence_length = item["tokenized"], item["rows"], item["length"]
        ids = tokenized["input_ids"].to(device)
        input_ids[offset : offset + rows, :sentence_length] = ids.expand(rows, sentence_length)
        attention[offset : offset + rows, :sentence_length] = (
            tokenized["attention_mask"].to(device).expand(rows, sentence_length)
        )
        for row_index, (_, _, selected) in enumerate(item["selections"]):
            indices = torch.tensor(selected, dtype=torch.long, device=device)
            input_ids[offset + row_index, indices] = tokenizer.mask_token_id
            target_mask[offset + row_index, indices] = True
        gold.append(
            ids.expand(rows, sentence_length)[target_mask[offset : offset + rows, :sentence_length]]
        )
        offset += rows
    gold_ids = torch.cat(gold)
    with torch.inference_mode():
        logits = masked_logits(model, input_ids, attention, target_mask)
        predicted = logits.argmax(dim=-1).cpu()
        scores = nll_bits(logits, gold_ids).cpu()
    gold = gold_ids.cpu()
    records: list[dict[str, Any]] = []
    offset = 0
    for item in work:
        selected_offset = 0
        eligible = item["rows"] and len(item["tokenized"]["positions"])
        for rate, replicate, selected in item["selections"]:
            span = len(selected)
            records.append(
                {
                    "run_id": run_id,
                    "profile": config.profile,
                    "config_sha256": config.sha256,
                    "flores_id": int(item["row"]["id"]),
                    "language": item["language"],
                    "deletion_rate": float(rate),
                    "replicate": int(replicate),
                    "eligible_tokens": eligible,
                    "selected_tokens": span,
                    "correct_tokens": int(
                        (
                            predicted[offset + selected_offset : offset + selected_offset + span]
                            == gold[offset + selected_offset : offset + selected_offset + span]
                        ).sum()
                    ),
                    "nll_bits": float(
                        scores[offset + selected_offset : offset + selected_offset + span].sum()
                    ),
                }
            )
            selected_offset += span
        offset += selected_offset
    return records


def write_experiment_shards(
    model: Any,
    tokenizer: Any,
    datasets: dict[str, Any],
    run_id: str,
    config: ResolvedConfig,
    experiment: str,
) -> None:
    schema = SINGLE_SCHEMA if experiment == "single" else CURVE_SCHEMA
    make_work = _single_work if experiment == "single" else _curve_work
    score_batch = (
        _single_microbatch_records if experiment == "single" else _curve_microbatch_records
    )
    shard_size = config.data["experiment"]["single_shard_rows"]
    for language in config.languages:
        code = language["flores_code"]
        dataset = datasets[code]
        for start in range(0, len(dataset), shard_size):
            source = dataset.select(range(start, min(start + shard_size, len(dataset))))
            first_id, last_id = int(source["id"][0]), int(source["id"][-1])
            path = expected_shard_path(run_id, experiment, code, first_id, last_id)
            if path.exists():
                read_validated_shard(path, schema, config.sha256)
                continue
            work = [make_work(tokenizer, code, row, config) for row in source]
            records = [
                record
                for microbatch in _microbatches(work, config, curves=experiment == "curves")
                for record in score_batch(model, tokenizer, microbatch, run_id, config)
            ]
            write_parquet_atomic(path, records, schema)
