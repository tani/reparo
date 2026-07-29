import pandas as pd

from reparo import artifacts
from reparo.config import resolve
from reparo.metrics import aggregate
from reparo.plotting import plot


def test_aggregate_writes_sentence_language_pos_and_paired_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "OUTPUTS", tmp_path)
    config = resolve("phase1", limit=1, compile_enabled=False)
    artifacts.create_run("fixture", config, {})
    for language in config.languages:
        code = language["flores_code"]
        single = [
            {
                "run_id": "fixture",
                "profile": "phase1",
                "config_sha256": config.sha256,
                "flores_id": 1,
                "language": code,
                "token_index": 0,
                "char_start": 0,
                "char_end": 1,
                "gold_id": 10,
                "predicted_id": 10,
                "exact_match": True,
                "nll_bits": 2.0,
                "sentence_chars": 1,
                "sentence_bytes": 1,
                "eligible_tokens": 1,
            }
        ]
        curves = [
            {
                "run_id": "fixture",
                "profile": "phase1",
                "config_sha256": config.sha256,
                "flores_id": 1,
                "language": code,
                "deletion_rate": rate,
                "replicate": replicate,
                "eligible_tokens": 1,
                "selected_tokens": 1,
                "correct_tokens": 1,
                "nll_bits": 2.0,
            }
            for rate in (0.1, 0.2, 0.3, 0.4, 0.5)
            for replicate in range(5)
        ]
        labels = [
            {
                "run_id": "fixture",
                "profile": "phase1",
                "config_sha256": config.sha256,
                "flores_id": 1,
                "language": code,
                "token_index": 0,
                "char_start": 0,
                "char_end": 1,
                "stanza_word_index": 1,
                "stanza_word_start": 0,
                "stanza_word_end": 1,
                "upos": "NOUN",
                "group": "content",
            }
        ]
        audits = [
            {
                "run_id": "fixture",
                "profile": "phase1",
                "config_sha256": config.sha256,
                "flores_id": 1,
                "language": code,
                "status": "supported",
                "eligible_tokens": 1,
                "aligned_tokens": 1,
                "unaligned_tokens": 0,
                "whitespace_only_count": 0,
                "cross_token_count": 0,
                "overlapping_count": 0,
                "multiword_token_count": 0,
                "missing_upos_count": 0,
            }
        ]
        artifacts.write_parquet_atomic(
            artifacts.expected_shard_path("fixture", "single", code, 1, 1),
            single,
            artifacts.SINGLE_SCHEMA,
        )
        artifacts.write_parquet_atomic(
            artifacts.expected_shard_path("fixture", "curves", code, 1, 1),
            curves,
            artifacts.CURVE_SCHEMA,
        )
        directory = artifacts.run_dir("fixture") / "pos" / code
        artifacts.write_parquet_atomic(
            directory / "labels-000001-000001.parquet", labels, artifacts.POS_LABEL_SCHEMA
        )
        artifacts.write_parquet_atomic(
            directory / "audit-000001-000001.parquet", audits, artifacts.POS_AUDIT_SCHEMA
        )
    _, languages = aggregate("fixture", config)
    summary = artifacts.run_dir("fixture") / "summaries"
    assert len(languages) == 5
    assert (languages.auc_em_normalized == 1).all()
    assert len(pd.read_csv(summary / "paired_differences.csv")) == 30
    assert (summary / "pos.csv").exists()
    plot("fixture", config)
    figures = artifacts.run_dir("fixture") / "figures"
    assert (figures / "ranked_micro_em.png").exists()
    assert (figures / "deletion_curves.pdf").exists()
