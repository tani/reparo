"""Pinned Stanza UD-UPOS preparation and offset-conservative alignment."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from urllib.request import urlretrieve

import stanza
from stanza.pipeline.core import DownloadMethod

from .artifacts import POS_AUDIT_SCHEMA, POS_LABEL_SCHEMA, run_dir, write_parquet_atomic
from .config import ROOT, ResolvedConfig

STANZA_ROOT = ROOT / "data" / "external" / "stanza-1.14.0"
RESOURCES_BASE_URL = "https://raw.githubusercontent.com/stanfordnlp/stanza-resources/f2976f2de7509a59c964c23fccbda2ec5d0852e3"
RESOURCES_URL = f"{RESOURCES_BASE_URL}/resources_1.14.0.json"
FUNCTION = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}
CONTENT = {"ADJ", "ADV", "NOUN", "NUM", "PROPN", "VERB"}


class PosError(RuntimeError):
    pass


def group_for(upos: str) -> str:
    return "function" if upos in FUNCTION else "content" if upos in CONTENT else "other"


def prepare_resources(config: ResolvedConfig) -> None:
    STANZA_ROOT.mkdir(parents=True, exist_ok=True)
    resources = STANZA_ROOT / "resources.json"
    urlretrieve(RESOURCES_URL, resources)
    expected = json.loads(resources.read_text(encoding="utf-8"))
    for language in config.languages:
        if language["pos_supported"].lower() != "true":
            continue
        code = language["stanza_lang"]
        stanza.download(
            lang=code,
            model_dir=str(STANZA_ROOT),
            resources_url=RESOURCES_BASE_URL,
            resources_version="1.14.0",
            processors="tokenize,pos",
            package="default_fast",
        )
        _verify_language_md5(expected, code)


def _verify_language_md5(resources: dict[str, Any], language: str) -> None:
    """Verify every Stanza package actually downloaded for this language."""
    downloaded = list((STANZA_ROOT / language).rglob("*.pt"))
    if not downloaded:
        raise PosError(f"no downloaded Stanza resources for {language}")
    for path in downloaded:
        processor, filename = path.relative_to(STANZA_ROOT / language).parts
        package = filename.removesuffix(".pt")
        details = resources.get(language, {}).get(processor, {}).get(package, {})
        md5 = details.get("md5")
        if not md5:
            raise PosError(f"no pinned MD5 for Stanza resource: {path}")
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest != md5:
            raise PosError(f"Stanza MD5 mismatch: {path}")


def _trim_whitespace(sentence: str, start: int, end: int) -> tuple[int, int]:
    while start < end and sentence[start].isspace():
        start += 1
    while end > start and sentence[end - 1].isspace():
        end -= 1
    return start, end


def align_sentence(
    pipeline: Any, sentence: str, token_rows: list[dict[str, Any]], base: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    document = pipeline(sentence)
    token_spans = [
        (token.start_char, token.end_char, token)
        for sent in document.sentences
        for token in sent.tokens
    ]
    labels: list[dict[str, Any]] = []
    reasons = {
        key: 0
        for key in (
            "whitespace_only_count",
            "cross_token_count",
            "overlapping_count",
            "multiword_token_count",
            "missing_upos_count",
        )
    }
    for token in token_rows:
        start, end = _trim_whitespace(sentence, token["char_start"], token["char_end"])
        if start == end:
            reasons["whitespace_only_count"] += 1
            continue
        containing = [item for item in token_spans if item[0] <= start and end <= item[1]]
        overlap = [item for item in token_spans if item[0] < end and start < item[1]]
        if len(containing) != 1:
            reasons["cross_token_count" if overlap else "overlapping_count"] += 1
            continue
        _, _, stanza_token = containing[0]
        if len(stanza_token.words) != 1:
            reasons["multiword_token_count"] += 1
            continue
        word = stanza_token.words[0]
        if not word.upos:
            reasons["missing_upos_count"] += 1
            continue
        labels.append(
            {
                **base,
                "token_index": token["token_index"],
                "char_start": token["char_start"],
                "char_end": token["char_end"],
                "stanza_word_index": int(word.id) if isinstance(word.id, int) else -1,
                "stanza_word_start": int(word.start_char),
                "stanza_word_end": int(word.end_char),
                "upos": word.upos,
                "group": group_for(word.upos),
            }
        )
    eligible = len(token_rows)
    unaligned = eligible - len(labels)
    audit = {
        **base,
        "status": "supported",
        "eligible_tokens": eligible,
        "aligned_tokens": len(labels),
        "unaligned_tokens": unaligned,
        **reasons,
    }
    if sum(reasons.values()) != unaligned:
        raise PosError("POS alignment reason accounting mismatch")
    return labels, audit


def score_pos(
    datasets: dict[str, Any],
    single_rows: dict[tuple[str, int], list[dict[str, Any]]],
    run_id: str,
    config: ResolvedConfig,
) -> None:
    for language in config.languages:
        code = language["flores_code"]
        labels: list[dict[str, Any]] = []
        audits: list[dict[str, Any]] = []
        supported = language["pos_supported"].lower() == "true"
        pipeline = (
            stanza.Pipeline(
                lang=language["stanza_lang"],
                processors="tokenize,pos",
                package="default_fast",
                dir=str(STANZA_ROOT),
                download_method=DownloadMethod.NONE,
            )
            if supported
            else None
        )
        for row in datasets[code]:
            tokens = single_rows[(code, int(row["id"]))]
            base = {
                "run_id": run_id,
                "profile": config.profile,
                "config_sha256": config.sha256,
                "flores_id": int(row["id"]),
                "language": code,
            }
            if not supported:
                audits.append(
                    {
                        **base,
                        "status": "unsupported",
                        "eligible_tokens": len(tokens),
                        "aligned_tokens": 0,
                        "unaligned_tokens": len(tokens),
                        "whitespace_only_count": 0,
                        "cross_token_count": 0,
                        "overlapping_count": 0,
                        "multiword_token_count": 0,
                        "missing_upos_count": 0,
                    }
                )
            else:
                found, audit = align_sentence(pipeline, row["sentence"], tokens, base)
                labels.extend(found)
                audits.append(audit)
        directory = run_dir(run_id) / "pos" / code
        write_parquet_atomic(
            directory
            / f"labels-{int(datasets[code]['id'][0]):06d}-{int(datasets[code]['id'][-1]):06d}.parquet",
            labels,
            POS_LABEL_SCHEMA,
        )
        write_parquet_atomic(
            directory
            / f"audit-{int(datasets[code]['id'][0]):06d}-{int(datasets[code]['id'][-1]):06d}.parquet",
            audits,
            POS_AUDIT_SCHEMA,
        )
