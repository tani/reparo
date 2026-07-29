"""CUDA-only eager ModernBERT runtime with a fail-closed compile gate."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from typing import Any

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from .config import ROOT, ResolvedConfig


class RuntimeError_(RuntimeError):
    pass


def set_sdp_policy() -> dict[str, bool]:
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    flags = {
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        "math": torch.backends.cuda.math_sdp_enabled(),
    }
    if flags != {"flash": False, "mem_efficient": False, "cudnn": False, "math": True}:
        raise RuntimeError_(f"unsafe CUDA SDP policy: {flags}")
    return flags


def _token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError_(
            "HF_TOKEN is required for the gated FLORES dataset and model provenance"
        )
    return token


def _driver_version() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def preflight(config: ResolvedConfig) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError_("CUDA is required")
    if torch.version.cuda != "13.0":
        raise RuntimeError_(f"torch CUDA runtime must be 13.0, got {torch.version.cuda}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError_("CUDA BF16 support is required")
    if importlib.util.find_spec("flash_attn") is not None:
        raise RuntimeError_("flash_attn must not be installed or importable")
    lock = ROOT / "uv.lock"
    if lock.exists() and "flash-attn" in lock.read_text(encoding="utf-8").lower():
        raise RuntimeError_("flash-attn must not appear in uv.lock")
    flags = set_sdp_policy()
    return {
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_driver": _driver_version(),
        "gpu_name": torch.cuda.get_device_name(),
        "gpu_capability": list(torch.cuda.get_device_capability()),
        "bf16": True,
        "dataset_revision": config.data["experiment"]["flores_revision"],
        "sdp_flags": flags,
    }


def load_model(
    config: ResolvedConfig, *, compile_encoder: bool | None = None
) -> tuple[Any, Any, dict[str, Any]]:
    details = preflight(config)
    _token()
    model_config = config.data["experiment"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["model_id"],
        revision=model_config["model_revision"],
        use_fast=True,
    )
    if not tokenizer.is_fast or tokenizer.mask_token_id is None:
        raise RuntimeError_("model tokenizer must be fast and expose a mask token")
    model = (
        AutoModelForMaskedLM.from_pretrained(
            model_config["model_id"],
            revision=model_config["model_revision"],
            dtype=torch.bfloat16,
            attn_implementation="eager",
            trust_remote_code=False,
        )
        .to("cuda")
        .eval()
    )
    if type(model).__name__ != "ModernBertForMaskedLM":
        raise RuntimeError_(f"expected ModernBertForMaskedLM, got {type(model).__name__}")
    if getattr(model.config, "_attn_implementation", None) != "eager":
        raise RuntimeError_("model attention implementation is not eager")
    enabled = config.data["runtime"]["compile"] if compile_encoder is None else compile_encoder
    details.update(
        {
            "model_class": type(model).__name__,
            "tokenizer_class": type(tokenizer).__name__,
            "model_revision": model_config["model_revision"],
            "attention_backend": "eager",
            "compile_enabled": bool(enabled),
            "fullgraph": bool(enabled),
            "rejected_profiler_events": [],
        }
    )
    if enabled:
        torch._dynamo.config.suppress_errors = False
        model.model = torch.compile(
            model.model, dynamic=True, fullgraph=True, mode="reduce-overhead"
        )
        encoded = tokenizer(["warmup", "compile check"], padding=True, return_tensors="pt")
        with torch.inference_mode():
            model.model(
                input_ids=encoded["input_ids"].to("cuda"),
                attention_mask=encoded["attention_mask"].to("cuda"),
            )
            torch.cuda.synchronize()
        details["rejected_profiler_events"] = profile_compiled_encoder(model, tokenizer)
    return model, tokenizer, details


def profile_compiled_encoder(model: Any, tokenizer: Any) -> list[str]:
    encoded = tokenizer(["profile"], padding=True, return_tensors="pt")
    with (
        torch.inference_mode(),
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler,
    ):
        model.model(
            input_ids=encoded["input_ids"].to("cuda"),
            attention_mask=encoded["attention_mask"].to("cuda"),
        )
        torch.cuda.synchronize()
    forbidden = (
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "cudnn_attention",
    )
    rejected = [
        event.key
        for event in profiler.key_averages()
        if any(name in event.key for name in forbidden)
    ]
    if rejected:
        raise RuntimeError_(f"forbidden fused attention event(s): {rejected}")
    return rejected


def doctor(config: ResolvedConfig) -> dict[str, Any]:
    model, tokenizer, details = load_model(config)
    context = min(
        int(getattr(tokenizer, "model_max_length", 0)),
        int(getattr(model.config, "max_position_embeddings", 0)),
    )
    if context < config.data["experiment"]["max_sequence_length"]:
        raise RuntimeError_(f"context limit below 8192: {context}")
    details["context_limit"] = context
    return details
