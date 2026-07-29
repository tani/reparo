"""Matplotlib-only auditable experiment figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

from .artifacts import run_dir
from .config import ResolvedConfig


def _save(fig, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=180)
    fig.savefig(directory / f"{name}.pdf")
    plt.close(fig)


def plot(run_id: str, config: ResolvedConfig) -> None:
    directory = run_dir(run_id)
    figures = directory / "figures"
    summary = pd.read_parquet(directory / "summaries" / "languages.parquet").sort_values("micro_em")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(summary.language, summary.micro_em)
    ax.set(xlabel="Token micro-EM", title="Masked-token reparability")
    _save(fig, figures, "ranked_micro_em")
    auc = summary.sort_values("auc_em_normalized")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(auc.language, auc.auc_em_normalized)
    ax.set(xlabel="Normalized deletion AUC", title="Masked-corruption tolerance")
    _save(fig, figures, "ranked_normalized_auc")
    curve_paths = sorted((directory / "curves").rglob("*.parquet"))
    curves = pd.concat([pq.read_table(path).to_pandas() for path in curve_paths], ignore_index=True)
    curve = curves.groupby(["language", "deletion_rate"], as_index=False).agg(
        correct=("correct_tokens", "sum"), selected=("selected_tokens", "sum")
    )
    curve["micro_em"] = curve.correct / curve.selected
    fig, ax = plt.subplots(figsize=(8, 5))
    for language, data in curve.groupby("language", sort=False):
        ax.plot(data.deletion_rate, data.micro_em, marker="o", label=language)
    ax.set(
        xlabel="Masked proportion",
        ylabel="Selected-token micro-EM",
        title="Nested masked-corruption curves",
    )
    ax.legend(fontsize=7, ncol=2)
    _save(fig, figures, "deletion_curves")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(summary.bits_per_byte, summary.micro_em)
    axes[1].scatter(summary.bits_per_byte, summary.auc_em_normalized)
    axes[0].set(xlabel="Bits per UTF-8 byte", ylabel="Micro-EM")
    axes[1].set(xlabel="Bits per UTF-8 byte", ylabel="Normalized AUC")
    _save(fig, figures, "bits_per_byte_relationships")
    if config.profile == "full":
        analysis = directory / "analysis" / "feature_coverage.csv"
        if not analysis.exists():
            raise RuntimeError("run reparo analyze before full-profile WALS plots")
        coverage = pd.read_csv(analysis)
        observed = coverage[coverage.state == "observed"]
        for feature, data in observed.groupby("feature"):
            joined = data.merge(summary, on="language")
            fig, ax = plt.subplots(figsize=(8, 4))
            groups = [group.micro_em for _, group in joined.groupby("wals_label")]
            ax.boxplot(groups, tick_labels=[label for label, _ in joined.groupby("wals_label")])
            ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
            ax.set(
                ylabel="Micro-EM",
                title=f"WALS {feature}: observed/{len(summary)} = {len(joined)}/{len(summary)}",
            )
            _save(fig, figures, f"wals_{feature}")
        manifest = pd.DataFrame(config.languages)
        map_data = manifest.merge(summary, left_on="flores_code", right_on="language")
        map_data[["flores_code", "wals_latitude", "wals_longitude", "micro_em"]].to_csv(
            figures / "map_rows.csv", index=False
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        scatter = ax.scatter(
            map_data.wals_longitude.astype(float),
            map_data.wals_latitude.astype(float),
            c=map_data.micro_em,
            cmap="viridis",
        )
        ax.set(
            xlabel="WALS reference-variety longitude",
            ylabel="WALS reference-variety latitude",
            title="WALS reference varieties colored by micro-EM",
        )
        fig.colorbar(scatter, ax=ax, label="Micro-EM")
        _save(fig, figures, "wals_reference_variety_map")
