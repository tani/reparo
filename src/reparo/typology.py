"""Pinned WALS CLDF acquisition, validation, and categorical feature joins."""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from urllib.request import urlretrieve

import pandas as pd
from pycldf import Dataset

from .config import ROOT, ResolvedConfig

WALS_ROOT = ROOT / "data" / "external" / "wals-v2020.5"


class WalsError(RuntimeError):
    pass


def prepare_wals(config: ResolvedConfig) -> dict[str, int]:
    experiment = config.data["experiment"]
    archive = WALS_ROOT.with_suffix(".zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(experiment["wals_url"], archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != experiment["wals_md5"]:
        raise WalsError("WALS archive MD5 mismatch")
    temporary = WALS_ROOT.with_name(WALS_ROOT.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (temporary / member.filename).resolve()
            if not target.is_relative_to(temporary.resolve()):
                raise WalsError("unsafe WALS archive member")
        z.extractall(temporary)
    roots = [path for path in temporary.iterdir() if path.is_dir()]
    if len(roots) != 1:
        raise WalsError("unexpected WALS archive layout")
    if WALS_ROOT.exists():
        shutil.rmtree(WALS_ROOT)
    roots[0].replace(WALS_ROOT)
    temporary.rmdir()
    metadata = WALS_ROOT / "cldf" / "StructureDataset-metadata.json"
    cldf = Dataset.from_metadata(metadata)
    if not metadata.exists():
        raise WalsError("missing WALS CLDF metadata")
    manifest = pd.DataFrame(config.languages)
    mapped = manifest[manifest.wals_id.notna() & manifest.wals_id.ne("")]
    languages = pd.read_csv(WALS_ROOT / "cldf" / "languages.csv", dtype=str)
    joined = mapped.merge(
        languages, left_on="wals_id", right_on="ID", how="left", validate="one_to_one"
    )
    if (
        joined.ID.isna().any()
        or (joined.glottocode != joined.Glottocode).any()
        or (joined.wals_name != joined.Name).any()
    ):
        raise WalsError("language manifest does not match pinned WALS rows")
    return {table.url.string: sum(1 for _ in table) for table in cldf.tables}


def feature_values(config: ResolvedConfig, features: list[str]) -> pd.DataFrame:
    root = WALS_ROOT / "cldf"
    if not root.exists():
        raise WalsError("run reparo prepare --resource wals first")
    manifest = pd.DataFrame(config.languages)
    languages = pd.read_csv(root / "languages.csv", dtype=str)
    values = pd.read_csv(root / "values.csv", dtype=str)
    parameters = pd.read_csv(root / "parameters.csv", dtype=str)
    codes = pd.read_csv(root / "codes.csv", dtype=str)
    selected = manifest[["flores_code", "wals_id"]].merge(
        languages[["ID", "Glottocode"]],
        left_on="wals_id",
        right_on="ID",
        how="left",
        validate="many_to_one",
    )
    selected["wals_match"] = selected.ID.notna()
    base = (
        pd.MultiIndex.from_product([selected.flores_code, features], names=["language", "feature"])
        .to_frame(index=False)
        .merge(
            selected[["flores_code", "wals_match"]],
            left_on="language",
            right_on="flores_code",
            how="left",
            validate="many_to_one",
        )
        .drop(columns="flores_code")
    )
    observations = (
        values[values.Parameter_ID.isin(features)]
        .merge(parameters[["ID", "Name"]], left_on="Parameter_ID", right_on="ID", how="left")
        .merge(
            codes[["ID", "Name"]],
            left_on="Code_ID",
            right_on="ID",
            how="left",
            suffixes=("_parameter", "_code"),
        )
        .merge(
            selected[["flores_code", "wals_id"]],
            left_on="Language_ID",
            right_on="wals_id",
            how="inner",
        )
        .rename(
            columns={
                "flores_code": "language",
                "Parameter_ID": "feature",
                "Code_ID": "wals_code",
                "Name_code": "wals_label",
                "Language_ID": "value_language_id",
            }
        )
    )
    result = base.merge(
        observations[["language", "feature", "value_language_id", "wals_code", "wals_label"]],
        on=["language", "feature"],
        how="left",
    )
    result["state"] = "observed"
    result.loc[~result.wals_match, "state"] = "no_wals_match"
    result.loc[result.wals_match & result.value_language_id.isna(), "state"] = "no_value_row"
    result.loc[
        result.wals_match
        & result.value_language_id.notna()
        & (result.wals_code.isna() | result.wals_label.isna()),
        "state",
    ] = "null_code_or_value"
    return result
