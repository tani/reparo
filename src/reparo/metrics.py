"""Deterministic sentence/language metrics, curves, and aligned bootstrap intervals."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .artifacts import CURVE_SCHEMA, POS_AUDIT_SCHEMA, POS_LABEL_SCHEMA, SINGLE_SCHEMA, run_dir
from .config import ResolvedConfig


class MetricsError(RuntimeError):
    pass


def _read_shards(
    directory: Path, schema: Any, config_sha256: str, prefix: str | None = None
) -> pd.DataFrame:
    paths = sorted(
        path
        for path in directory.rglob("*.parquet")
        if prefix is None or path.name.startswith(prefix)
    )
    if not paths:
        raise MetricsError(f"no result shards below {directory}")
    frames = []
    for path in paths:
        table = pq.read_table(path)
        if table.schema != schema or (
            table.num_rows and set(table.column("config_sha256").to_pylist()) != {config_sha256}
        ):
            raise MetricsError(f"invalid shard: {path}")
        frames.append(table.to_pandas())
    return pd.concat(frames, ignore_index=True)


def sentence_metrics(single: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (language, flores_id), group in single.groupby(["language", "flores_id"], sort=False):
        constants = ("sentence_chars", "sentence_bytes", "eligible_tokens")
        if any(group[column].nunique() != 1 for column in constants):
            raise MetricsError("inconsistent sentence denominators")
        eligible = int(group["eligible_tokens"].iloc[0])
        if len(group) != eligible:
            raise MetricsError("single score count does not equal eligible token count")
        rows.append(
            {
                "language": language,
                "flores_id": int(flores_id),
                "target_tokens": eligible,
                "correct_tokens": int(group["exact_match"].sum()),
                "nll_bits": float(group["nll_bits"].sum()),
                "sentence_chars": int(group["sentence_chars"].iloc[0]),
                "sentence_bytes": int(group["sentence_bytes"].iloc[0]),
                "micro_sentence_em": float(group["exact_match"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _curve_auc(curves: pd.DataFrame, language: str) -> tuple[float, float]:
    rates = sorted(curves["deletion_rate"].unique())
    if rates != [0.1, 0.2, 0.3, 0.4, 0.5]:
        raise MetricsError(f"missing deletion rates for {language}")
    means = []
    for rate in rates:
        group = curves[curves["deletion_rate"] == rate]
        denominator = group["selected_tokens"].sum()
        if denominator == 0:
            raise MetricsError("zero deletion denominator")
        means.append(group["correct_tokens"].sum() / denominator)
    raw = float(sum((means[i] + means[i + 1]) / 2 * (rates[i + 1] - rates[i]) for i in range(4)))
    return raw, raw / 0.40


def language_metrics(
    sentences: pd.DataFrame, curves: pd.DataFrame, language_order: list[str]
) -> pd.DataFrame:
    rows = []
    for language in language_order:
        group = sentences[sentences.language == language]
        if group.empty:
            raise MetricsError(f"no sentence metrics for {language}")
        target = int(group.target_tokens.sum())
        auc_raw, auc_normalized = _curve_auc(curves[curves.language == language], language)
        rows.append(
            {
                "language": language,
                "sentences": len(group),
                "target_tokens": target,
                "correct_tokens": int(group.correct_tokens.sum()),
                "micro_em": group.correct_tokens.sum() / target,
                "macro_sentence_em": float((group.correct_tokens / group.target_tokens).mean()),
                "nll_bits": float(group.nll_bits.sum()),
                "bits_per_char": float(group.nll_bits.sum() / group.sentence_chars.sum()),
                "bits_per_byte": float(group.nll_bits.sum() / group.sentence_bytes.sum()),
                "tokens_per_byte": float(target / group.sentence_bytes.sum()),
                "auc_em_raw": auc_raw,
                "auc_em_normalized": auc_normalized,
                "auc_interval_min": 0.1,
                "auc_interval_max": 0.5,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_indices(
    sentence_ids: list[int], config: ResolvedConfig, destination: Path
) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(config.data["experiment"]["bootstrap_seed"]))
    indices = rng.integers(
        0,
        len(sentence_ids),
        size=(config.data["experiment"]["bootstrap_samples"], len(sentence_ids)),
        dtype=np.int32,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, indices)
    return indices


def _sample_auc(curves: pd.DataFrame, flores_ids: np.ndarray) -> float:
    sampled = curves.set_index("flores_id").loc[flores_ids]
    by_rate = sampled.groupby("deletion_rate")[["correct_tokens", "selected_tokens"]].sum()
    rates = sorted(by_rate.index.tolist())
    if rates != [0.1, 0.2, 0.3, 0.4, 0.5] or (by_rate.selected_tokens == 0).any():
        raise MetricsError("incomplete bootstrap deletion curve")
    em = (by_rate.correct_tokens / by_rate.selected_tokens).tolist()
    return sum((em[index] + em[index + 1]) / 2 * 0.1 for index in range(4)) / 0.40


def _bootstrap_metric_samples(
    pivot: pd.DataFrame, curves: pd.DataFrame, languages: list[str], indices: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute all per-language bootstrap estimates before forming language pairs."""
    sample_count = len(indices)
    language_count = len(languages)
    points = {
        "micro_em": np.empty(language_count),
        "bits_per_byte": np.empty(language_count),
        "auc_em_normalized": np.empty(language_count),
    }
    samples = {name: np.empty((sample_count, language_count)) for name in points}
    rates = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    for column, language in enumerate(languages):
        sentence = pivot.xs(language, axis=1, level=1)
        correct = sentence.correct_tokens.to_numpy(dtype=np.float64)
        targets = sentence.target_tokens.to_numpy(dtype=np.float64)
        nll_bits = sentence.nll_bits.to_numpy(dtype=np.float64)
        byte_count = sentence.sentence_bytes.to_numpy(dtype=np.float64)
        points["micro_em"][column] = correct.sum() / targets.sum()
        points["bits_per_byte"][column] = nll_bits.sum() / byte_count.sum()
        samples["micro_em"][:, column] = correct[indices].sum(axis=1) / targets[indices].sum(axis=1)
        samples["bits_per_byte"][:, column] = nll_bits[indices].sum(axis=1) / byte_count[
            indices
        ].sum(axis=1)

        curve = (
            curves[curves.language == language]
            .groupby(["flores_id", "deletion_rate"], as_index=False)[
                ["correct_tokens", "selected_tokens"]
            ]
            .sum()
            .pivot(
                index="flores_id",
                columns="deletion_rate",
                values=["correct_tokens", "selected_tokens"],
            )
            .reindex(sentence.index)
        )
        correct_by_rate = curve["correct_tokens"].reindex(columns=rates).to_numpy(dtype=np.float64)
        selected_by_rate = (
            curve["selected_tokens"].reindex(columns=rates).to_numpy(dtype=np.float64)
        )
        if np.isnan(correct_by_rate).any() or np.isnan(selected_by_rate).any():
            raise MetricsError(f"incomplete deletion curve for {language}")
        point_em = correct_by_rate.sum(axis=0) / selected_by_rate.sum(axis=0)
        sample_em = correct_by_rate[indices].sum(axis=1) / selected_by_rate[indices].sum(axis=1)
        points["auc_em_normalized"][column] = np.trapezoid(point_em, rates) / 0.40
        samples["auc_em_normalized"][:, column] = np.trapezoid(sample_em, rates, axis=1) / 0.40
    return points, samples


def paired_differences(
    sentences: pd.DataFrame, curves: pd.DataFrame, languages: list[str], indices: np.ndarray
) -> pd.DataFrame:
    pivot = sentences.pivot(
        index="flores_id",
        columns="language",
        values=["correct_tokens", "target_tokens", "nll_bits", "sentence_bytes"],
    )
    points, samples = _bootstrap_metric_samples(pivot, curves, languages, indices)
    rows = []
    for first, second in combinations(enumerate(languages), 2):
        first_index, first_language = first
        second_index, second_language = second
        for metric, point_values in points.items():
            differences = samples[metric][:, first_index] - samples[metric][:, second_index]
            rows.append(
                {
                    "first_language": first_language,
                    "second_language": second_language,
                    "metric": metric,
                    "difference": point_values[first_index] - point_values[second_index],
                    "ci_low": float(np.quantile(differences, 0.025)),
                    "ci_high": float(np.quantile(differences, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def pos_metrics(
    directory: Path, single: pd.DataFrame, sentences: pd.DataFrame, config: ResolvedConfig
) -> pd.DataFrame:
    labels = _read_shards(directory / "pos", POS_LABEL_SCHEMA, config.sha256, "labels-")
    audits = _read_shards(directory / "pos", POS_AUDIT_SCHEMA, config.sha256, "audit-")
    keys = ["language", "flores_id", "token_index", "char_start", "char_end"]
    joined = labels.merge(
        single[keys + ["exact_match", "nll_bits"]],
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    if len(joined) != len(labels):
        raise MetricsError("POS labels do not have matching single-token scores")
    coverage = audits.groupby("language", as_index=False).agg(
        eligible_tokens=("eligible_tokens", "sum"),
        aligned_tokens=("aligned_tokens", "sum"),
    )
    denominators = sentences.groupby("language", as_index=False).agg(
        scored_sentence_bytes=("sentence_bytes", "sum")
    )
    grouped = joined.groupby(["language", "upos", "group"], as_index=False).agg(
        target_tokens=("token_index", "size"),
        correct_tokens=("exact_match", "sum"),
        nll_bits=("nll_bits", "sum"),
    )
    grouped = grouped.merge(coverage, on="language", how="left", validate="many_to_one")
    grouped = grouped.merge(denominators, on="language", how="left", validate="many_to_one")
    grouped["alignment_coverage"] = grouped.aligned_tokens / grouped.eligible_tokens
    grouped["micro_em"] = grouped.correct_tokens / grouped.target_tokens
    grouped["mean_nll_bits"] = grouped.nll_bits / grouped.target_tokens
    grouped["nll_contribution_bits_per_byte"] = grouped.nll_bits / grouped.scored_sentence_bytes
    return grouped


def _validate_curves(curves: pd.DataFrame, expected_sentences: int) -> None:
    expected_pairs = 25
    if len(curves) != expected_sentences * expected_pairs:
        raise MetricsError("curve result count does not match rate/replicate protocol")
    grouped = curves.groupby(["language", "flores_id"], sort=False)
    for _, group in grouped:
        if len(group) != expected_pairs or group[["deletion_rate", "replicate"]].duplicated().any():
            raise MetricsError("incomplete or overlapping curve records")


def aggregate(run_id: str, config: ResolvedConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    directory = run_dir(run_id)
    single = _read_shards(directory / "single", SINGLE_SCHEMA, config.sha256)
    curves = _read_shards(directory / "curves", CURVE_SCHEMA, config.sha256)
    sentences = sentence_metrics(single)
    languages = [item["flores_code"] for item in config.languages]
    expected = config.effective_limit * len(languages)
    _validate_curves(curves, expected)
    if len(sentences) != expected:
        raise MetricsError(f"expected {expected} sentence summaries, found {len(sentences)}")
    summary = language_metrics(sentences, curves, languages)
    out = directory / "summaries"
    out.mkdir(parents=True, exist_ok=True)
    sentences.to_parquet(out / "sentences.parquet", index=False)
    summary.to_csv(out / "languages.csv", index=False)
    summary.to_parquet(out / "languages.parquet", index=False)
    pos_metrics(directory, single, sentences, config).to_csv(out / "pos.csv", index=False)
    ids = sentences[sentences.language == languages[0]].flores_id.tolist()
    indices = bootstrap_indices(ids, config, out / "bootstrap_indices.npy")
    paired_differences(sentences, curves, languages, indices).to_csv(
        out / "paired_differences.csv", index=False
    )
    return sentences, summary
