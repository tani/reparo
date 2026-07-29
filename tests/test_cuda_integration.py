import pytest
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from reparo.config import resolve
from reparo.scoring import _single_microbatch_records, _single_work, masked_logits, nll_bits

MODEL = "jhu-clsp/mmBERT-base"
REVISION = "c5955035435e2bf121cde7f3c8863ef52ff35d82"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sparse_logits_match_dense_eager_and_compiled():
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    model = (
        AutoModelForMaskedLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda")
        .eval()
    )
    encoded = tokenizer("A short fixed checkpoint input.", return_tensors="pt")
    ids = encoded["input_ids"].to("cuda")
    attention = encoded["attention_mask"].to("cuda")
    target = torch.zeros_like(ids, dtype=torch.bool)
    target[0, 1] = True
    gold = ids[target]
    masked = ids.clone()
    masked[target] = tokenizer.mask_token_id
    with torch.inference_mode():
        sparse = masked_logits(model, masked, attention, target)
        dense = model(input_ids=masked, attention_mask=attention).logits[target]
    torch.testing.assert_close(sparse, dense, rtol=0.01, atol=0.05)
    assert sparse.argmax(-1).tolist() == dense.argmax(-1).tolist()
    assert abs(float(nll_bits(sparse, gold) - nll_bits(dense, gold))) <= 0.05
    model.model = torch.compile(model.model, dynamic=True, fullgraph=True, mode="reduce-overhead")
    with torch.inference_mode():
        compiled_sparse = masked_logits(model, masked, attention, target)
        compiled_dense = model(input_ids=masked, attention_mask=attention).logits[target]
        torch.cuda.synchronize()
    torch.testing.assert_close(compiled_sparse, compiled_dense, rtol=0.01, atol=0.05)
    assert compiled_sparse.argmax(-1).tolist() == compiled_dense.argmax(-1).tolist()
    assert abs(float(nll_bits(compiled_sparse, gold) - nll_bits(compiled_dense, gold))) <= 0.05
    config = resolve("phase1", limit=2, compile_enabled=False)
    rows = [
        {"id": 1, "sentence": "A short fixed checkpoint input."},
        {"id": 2, "sentence": "A differently sized fixed checkpoint input for padding."},
    ]
    work = [_single_work(tokenizer, "eng_Latn", row, config) for row in rows]
    microbatch = _single_microbatch_records(model, tokenizer, work, "run", config)
    altered = _single_work(tokenizer, "eng_Latn", rows[1], config)
    altered["tokenized"]["input_ids"][1] = 42
    altered_batch = _single_microbatch_records(model, tokenizer, [work[0], altered], "run", config)
    first_sentence = work[0]["rows"]
    assert microbatch[:first_sentence] == altered_batch[:first_sentence]
    assert len(microbatch) == sum(item["rows"] for item in work)
    assert all(record["gold_id"] > 0 for record in microbatch)
    with (
        torch.inference_mode(),
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler,
    ):
        model.model(input_ids=masked, attention_mask=attention)
        torch.cuda.synchronize()
    forbidden = (
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "cudnn_attention",
    )
    assert not [
        event.key
        for event in profiler.key_averages()
        if any(item in event.key for item in forbidden)
    ]
