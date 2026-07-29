from types import SimpleNamespace

from reparo.pos import align_sentence


class Pipeline:
    def __call__(self, sentence):
        word = SimpleNamespace(id=1, start_char=0, end_char=2, upos="NOUN")
        token = SimpleNamespace(start_char=0, end_char=2, words=[word])
        return SimpleNamespace(sentences=[SimpleNamespace(tokens=[token])])


def test_offset_conservative_pos_alignment_accounts_for_every_token():
    rows = [
        {"token_index": 0, "char_start": 0, "char_end": 2},
        {"token_index": 1, "char_start": 2, "char_end": 3},
    ]
    base = {
        "run_id": "run",
        "profile": "phase1",
        "config_sha256": "hash",
        "flores_id": 1,
        "language": "eng_Latn",
    }
    labels, audit = align_sentence(Pipeline(), "ab ", rows, base)
    assert labels[0]["upos"] == "NOUN"
    assert labels[0]["group"] == "content"
    assert audit["aligned_tokens"] == 1
    assert audit["whitespace_only_count"] == 1
    assert audit["unaligned_tokens"] == 1
