import pandas as pd

from reparo import artifacts
from reparo.analysis import analyze
from reparo.config import resolve


def test_full_analysis_writes_auditable_wals_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "OUTPUTS", tmp_path)
    config = resolve("full", compile_enabled=False)
    artifacts.create_run("full-fixture", config, {})
    summaries = pd.DataFrame(
        {
            "language": [language["flores_code"] for language in config.languages],
            "micro_em": [0.1 + index / 1000 for index in range(len(config.languages))],
            "auc_em_normalized": [0.2 + index / 1000 for index in range(len(config.languages))],
            "bits_per_byte": [1.0 + index / 100 for index in range(len(config.languages))],
            "tokens_per_byte": [0.5 + index / 1000 for index in range(len(config.languages))],
        }
    )
    directory = artifacts.run_dir("full-fixture") / "summaries"
    directory.mkdir(parents=True)
    summaries.to_parquet(directory / "languages.parquet", index=False)
    analyze("full-fixture", config)
    analysis = artifacts.run_dir("full-fixture") / "analysis"
    assert (analysis / "feature_coverage.csv").exists()
    assert (analysis / "regressions.csv").exists()
    assert (analysis / "exclusions.csv").exists()
