from reparo import artifacts
from reparo.config import resolve
from reparo.metrics import _read_shards


def test_empty_unsupported_pos_labels_are_schema_valid(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "OUTPUTS", tmp_path)
    config = resolve("phase1", limit=1, compile_enabled=False)
    path = artifacts.run_dir("fixture") / "pos" / "unsupported" / "labels-000001-000001.parquet"
    artifacts.write_parquet_atomic(path, [], artifacts.POS_LABEL_SCHEMA)
    result = _read_shards(path.parent.parent, artifacts.POS_LABEL_SCHEMA, config.sha256, "labels-")
    assert result.empty
