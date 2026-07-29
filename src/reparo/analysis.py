"""Feature-wise, equal-language-weight exploratory WALS models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from .artifacts import read_run, run_dir
from .config import ResolvedConfig
from .typology import feature_values


class AnalysisError(RuntimeError):
    pass


def analyze(run_id: str, config: ResolvedConfig) -> None:
    if config.profile != "full":
        raise AnalysisError("WALS analysis is only defined for the full profile")
    run = read_run(run_id)
    if run["config_sha256"] != config.sha256:
        raise AnalysisError("mixed configuration hashes are not allowed")
    summaries = pd.read_parquet(run_dir(run_id) / "summaries" / "languages.parquet")
    features = (
        config.data["typology"]["primary_features"] + config.data["typology"]["secondary_features"]
    )
    wals = feature_values(config, features)
    out = run_dir(run_id) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    wals.to_csv(out / "feature_coverage.csv", index=False)
    records: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for feature in config.data["typology"]["primary_features"]:
        observations = wals[(wals.feature == feature) & (wals.state == "observed")].merge(
            summaries, on="language", how="inner"
        )
        counts = observations.wals_code.value_counts()
        for outcome in ("micro_em", "auc_em_normalized", "bits_per_byte"):
            if observations.empty or counts.empty or (counts < 3).any():
                exclusions.append(
                    {
                        "feature": feature,
                        "outcome": outcome,
                        "reason": "insufficient_support",
                        "complete_cases": len(observations),
                    }
                )
                continue
            reference = min(counts[counts == counts.max()].index)
            model_data = observations.copy()
            model_data["wals_code"] = pd.Categorical(
                model_data.wals_code,
                categories=[reference] + sorted(code for code in counts.index if code != reference),
            )
            coefficient_count = len(counts) + 1
            if len(model_data) < 3 * coefficient_count:
                exclusions.append(
                    {
                        "feature": feature,
                        "outcome": outcome,
                        "reason": "insufficient_support",
                        "complete_cases": len(model_data),
                    }
                )
                continue
            try:
                result = smf.ols(
                    f"{outcome} ~ C(wals_code, Treatment(reference='{reference}')) + tokens_per_byte",
                    data=model_data,
                ).fit(cov_type="HC3")
            except (np.linalg.LinAlgError, ValueError):
                exclusions.append(
                    {
                        "feature": feature,
                        "outcome": outcome,
                        "reason": "rank_deficient",
                        "complete_cases": len(model_data),
                    }
                )
                continue
            if int(result.df_model) + 1 != coefficient_count:
                exclusions.append(
                    {
                        "feature": feature,
                        "outcome": outcome,
                        "reason": "rank_deficient",
                        "complete_cases": len(model_data),
                    }
                )
                continue
            intervals = result.conf_int()
            wald_terms = result.wald_test_terms(skip_single=False).table
            category_term = f"C(wals_code, Treatment(reference='{reference}'))"
            global_p = float(wald_terms.loc[category_term, "pvalue"])
            for name, coefficient in result.params.items():
                records.append(
                    {
                        "feature": feature,
                        "outcome": outcome,
                        "term": name,
                        "coefficient": coefficient,
                        "ci_low": intervals.loc[name, 0],
                        "ci_high": intervals.loc[name, 1],
                        "global_wald_p": global_p,
                        "reference": reference,
                        "complete_cases": ";".join(sorted(model_data.language)),
                        "category_counts": ";".join(
                            f"{key}:{value}" for key, value in sorted(counts.items())
                        ),
                    }
                )
    results = pd.DataFrame(records)
    if not results.empty:
        p_values = results.drop_duplicates(["feature", "outcome"])[
            ["feature", "outcome", "global_wald_p"]
        ].dropna()
        if not p_values.empty:
            p_values["bh_q"] = multipletests(p_values.global_wald_p, method="fdr_bh")[1]
            results = results.merge(
                p_values, on=["feature", "outcome", "global_wald_p"], how="left"
            )
    results.to_csv(out / "regressions.csv", index=False)
    pd.DataFrame(exclusions).to_csv(out / "exclusions.csv", index=False)
    wals.merge(summaries, on="language", how="left").to_csv(
        out / "descriptive_groups.csv", index=False
    )
