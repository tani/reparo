"""Pinned, aligned FLORES-200 loading without corpus fallbacks."""

from __future__ import annotations

import os

from datasets import Dataset, load_dataset, load_dataset_builder

from .config import ROOT, ResolvedConfig

EXPECTED_COLUMNS = ("id", "URL", "domain", "topic", "has_image", "has_hyperlink", "sentence")
EXPECTED_DTYPES = {
    "id": "int32",
    "URL": "string",
    "domain": "string",
    "topic": "string",
    "has_image": "int32",
    "has_hyperlink": "int32",
    "sentence": "string",
}
ALIGNMENT_COLUMNS = EXPECTED_COLUMNS[:-1]


class FloresError(RuntimeError):
    pass


def configure_cache() -> None:
    os.environ.setdefault("HF_HOME", str(ROOT / "data" / "cache" / "huggingface"))


def _is_access_error(error: BaseException) -> bool:
    """Recognize Hub/datasets authorization wrappers without masking other failures."""
    current: BaseException | None = error
    while current is not None:
        message = str(current).lower()
        if (
            current.__class__.__module__.startswith(("datasets", "huggingface_hub"))
            or "403 forbidden" in message
            or "401 unauthorized" in message
            or "gated dataset" in message
            or "public gated repositories" in message
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def load_aligned(config: ResolvedConfig) -> dict[str, Dataset]:
    configure_cache()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise FloresError("HF_TOKEN is required; accept FLORES terms in a browser first")
    experiment = config.data["experiment"]
    loaded: dict[str, Dataset] = {}
    for language in config.languages:
        code = language["flores_code"]
        try:
            builder = load_dataset_builder(
                experiment["flores_id"],
                name=code,
                revision=experiment["flores_revision"],
                token=token,
            )
            split = builder.info.splits.get(experiment["flores_split"])
            if split is None or split.num_examples != 1012:
                raise FloresError(f"{code} devtest count is not 1012")
            dataset = load_dataset(
                experiment["flores_id"],
                name=code,
                revision=experiment["flores_revision"],
                token=token,
                split=f"{experiment['flores_split']}[:{config.effective_limit}]",
            )
        except Exception as error:
            if _is_access_error(error):
                raise FloresError(
                    "FLORES access was rejected; accept the dataset terms in a browser and provide an authorized HF_TOKEN"
                ) from error
            raise
        _validate_language(code, dataset, config.effective_limit)
        loaded[code] = dataset
    _validate_alignment(loaded)
    return loaded


def _validate_language(code: str, dataset: Dataset, expected_size: int) -> None:
    if (
        tuple(dataset.column_names) != EXPECTED_COLUMNS
        or {column: dataset.features[column].dtype for column in EXPECTED_COLUMNS}
        != EXPECTED_DTYPES
    ):
        raise FloresError(f"{code} schema mismatch")
    if len(dataset) != expected_size:
        raise FloresError(f"{code} slice has {len(dataset)} rows, expected {expected_size}")
    ids = dataset["id"]
    sentences = dataset["sentence"]
    if any(not isinstance(value, int) for value in ids):
        raise FloresError(f"{code} IDs are not int32-compatible")
    if len(ids) != len(set(ids)):
        raise FloresError(f"{code} has duplicate IDs")
    if any(not isinstance(text, str) or not text for text in sentences):
        raise FloresError(f"{code} has null or empty sentences")


def _validate_alignment(datasets: dict[str, Dataset]) -> None:
    if not datasets:
        raise FloresError("no configured languages")
    iterator = iter(datasets.items())
    first_code, first = next(iterator)
    reference = [
        tuple(first[column][index] for column in ALIGNMENT_COLUMNS) for index in range(len(first))
    ]
    for code, dataset in iterator:
        candidate = [
            tuple(dataset[column][index] for column in ALIGNMENT_COLUMNS)
            for index in range(len(dataset))
        ]
        if candidate != reference:
            raise FloresError(f"FLORES alignment mismatch between {first_code} and {code}")


def source_rows(datasets: dict[str, Dataset], language: str):
    """Yield retained source rows transiently; callers must not persist sentence text."""
    yield from datasets[language]
