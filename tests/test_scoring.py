from types import SimpleNamespace
from typing import ClassVar

import torch

from reparo.config import resolve
from reparo.scoring import (
    _curve_microbatch_records,
    _curve_work,
    _single_microbatch_records,
    _single_work,
    curve_records,
    score_single_sentence,
    single_records,
)


class Tokenizer:
    all_special_ids: ClassVar = (1, 2, 4)
    mask_token_id: ClassVar = 4

    def __call__(self, sentence, **kwargs):
        return {
            "input_ids": torch.tensor([[1, 10, 11, 2]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1]]),
            "special_tokens_mask": torch.tensor([[1, 0, 0, 1]]),
            "offset_mapping": torch.tensor([[[0, 0], [0, 1], [1, 2], [0, 0]]]),
        }


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.model = self._encoder
        self.head = torch.nn.Identity()
        self.decoder = torch.nn.Identity()

    @staticmethod
    def _encoder(input_ids, attention_mask):
        return SimpleNamespace(
            last_hidden_state=torch.nn.functional.one_hot(input_ids, num_classes=16).float()
        )


def test_all_position_masking_preserves_gold_row_order():
    config = resolve("phase1", limit=1, compile_enabled=False)
    _, gold, predicted, scores = score_single_sentence(Model(), Tokenizer(), "ab", config)
    assert gold.tolist() == [10, 11]
    assert predicted.tolist() == [4, 4]
    assert scores.shape == (2,)


def test_curve_protocol_has_twenty_five_rate_replicate_records():
    config = resolve("phase1", limit=1, compile_enabled=False)
    records = curve_records(
        Model(), Tokenizer(), "eng_Latn", {"id": 7, "sentence": "ab"}, "run", config
    )
    assert [(record["deletion_rate"], record["replicate"]) for record in records] == [
        (rate, replicate) for rate in (0.1, 0.2, 0.3, 0.4, 0.5) for replicate in range(5)
    ]
    assert {record["selected_tokens"] for record in records} == {1}


def test_sentence_microbatch_matches_independent_single_and_curve_records():
    config = resolve("phase1", limit=1, compile_enabled=False)
    rows = [{"id": 7, "sentence": "ab"}, {"id": 8, "sentence": "ab"}]
    serial_single = [
        record
        for row in rows
        for record in single_records(Model(), Tokenizer(), "eng_Latn", row, "run", config)
    ]
    micro_single = _single_microbatch_records(
        Model(),
        Tokenizer(),
        [_single_work(Tokenizer(), "eng_Latn", row, config) for row in rows],
        "run",
        config,
    )
    assert micro_single == serial_single
    serial_curves = [
        record
        for row in rows
        for record in curve_records(Model(), Tokenizer(), "eng_Latn", row, "run", config)
    ]
    micro_curves = _curve_microbatch_records(
        Model(),
        Tokenizer(),
        [_curve_work(Tokenizer(), "eng_Latn", row, config) for row in rows],
        "run",
        config,
    )
    assert micro_curves == serial_curves


def test_diagnostic_limit_has_a_distinct_hash():
    canonical = resolve("phase1")
    diagnostic = resolve("phase1", limit=1)
    assert canonical.sha256 != diagnostic.sha256
    assert canonical.canonical and not diagnostic.canonical
