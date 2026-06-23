from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
LABEL_HINTS = ("label", "class", "cell_line", "celltype", "cell_type", "type", "category", "target", "y")
CELL_ID_HINTS = ("cell_id", "cellid", "cell", "cell_no", "cell_number", "sample_id", "sample", "id")
EFFECTIVE_CELL_ID_COL = "__cell_group_id"


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def infer_label_col(df: pd.DataFrame, configured: str | None = None) -> str:
    if configured:
        if configured not in df.columns:
            raise ValueError(f"Configured label column '{configured}' not found. Please update configs/config.yaml.")
        return configured
    lower_map = {c.lower(): c for c in df.columns}
    for hint in LABEL_HINTS:
        if hint in lower_map:
            return lower_map[hint]
    candidates = []
    for col in df.columns:
        nunique = df[col].nunique(dropna=True)
        if 2 <= nunique <= 10 and (df[col].dtype == "object" or not pd.api.types.is_float_dtype(df[col])):
            candidates.append(col)
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        "Could not infer label column. Please set columns.label in configs/config.yaml."
    )


def infer_cell_id_col(df: pd.DataFrame, label_col: str, configured: str | None = None) -> str:
    if configured:
        if configured not in df.columns:
            raise ValueError(f"Configured cell_id column '{configured}' not found. Please update configs/config.yaml.")
        return configured
    lower_map = {c.lower(): c for c in df.columns}
    for hint in CELL_ID_HINTS:
        if hint in lower_map and lower_map[hint] != label_col:
            return lower_map[hint]
    n_rows = len(df)
    candidates = []
    for col in df.columns:
        if col == label_col:
            continue
        counts = df.groupby(col, dropna=False).size()
        if 1 < counts.shape[0] < n_rows and counts.mode().iloc[0] == 10:
            candidates.append(col)
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        "Could not infer Cell ID column. Please set columns.cell_id in configs/config.yaml."
    )


def validate_feature_cols(df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing AFM feature columns: {missing}. Please update configs/config.yaml.")
    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"AFM feature columns must be numeric, got non-numeric columns: {non_numeric}.")
    return feature_cols


def load_dataset(config_path: str | Path = DEFAULT_CONFIG_PATH, drop_missing: bool = True):
    config = load_config(config_path)
    data_path = resolve_path(config["data_path"])
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    df = pd.read_csv(data_path)
    label_col = infer_label_col(df, config.get("columns", {}).get("label"))
    cell_id_col = infer_cell_id_col(df, label_col, config.get("columns", {}).get("cell_id"))
    effective_cell_id_col = make_effective_cell_id(df, label_col, cell_id_col)
    feature_cols = validate_feature_cols(df, list(config["features"]))
    required = feature_cols + [label_col, cell_id_col, effective_cell_id_col]
    missing_counts = df[required].isna().sum()
    if missing_counts.sum() > 0:
        if not drop_missing:
            raise ValueError(f"Missing values found:\n{missing_counts[missing_counts > 0]}")
        before = len(df)
        df = df.dropna(subset=required).copy()
        print(f"Warning: dropped {before - len(df)} rows with missing required values.")
    return df, feature_cols, label_col, effective_cell_id_col, config


def make_effective_cell_id(df: pd.DataFrame, label_col: str, cell_id_col: str) -> str:
    label_per_id = df.groupby(cell_id_col)[label_col].nunique(dropna=True)
    if (label_per_id > 1).any():
        df[EFFECTIVE_CELL_ID_COL] = df[label_col].astype(str) + "__cell_" + df[cell_id_col].astype(str)
        return EFFECTIVE_CELL_ID_COL
    return cell_id_col


def analyze_data(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config = load_config(config_path)
    data_path = resolve_path(config["data_path"])
    df = pd.read_csv(data_path)
    inferred_label = None
    inferred_cell = None
    inference_errors = []
    try:
        inferred_label = infer_label_col(df, config.get("columns", {}).get("label"))
    except Exception as exc:
        inference_errors.append(str(exc))
    try:
        if inferred_label is not None:
            inferred_cell = infer_cell_id_col(df, inferred_label, config.get("columns", {}).get("cell_id"))
    except Exception as exc:
        inference_errors.append(str(exc))
    feature_cols = [c for c in config["features"] if c in df.columns]
    effective_cell = make_effective_cell_id(df, inferred_label, inferred_cell) if inferred_label and inferred_cell else None
    cell_counts = df.groupby(effective_cell).size() if effective_cell else pd.Series(dtype=int)
    class_dist = df[inferred_label].value_counts().sort_index() if inferred_label else pd.Series(dtype=int)
    cells_per_class = (
        df.groupby(inferred_label)[effective_cell].nunique().sort_index()
        if inferred_label and effective_cell
        else pd.Series(dtype=int)
    )
    return {
        "data_path": data_path,
        "df": df,
        "rows": len(df),
        "cols": df.shape[1],
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "label_candidates": get_label_candidates(df),
        "cell_id_candidates": get_cell_id_candidates(df),
        "class_distribution": class_dist,
        "cell_observation_counts": cell_counts,
        "cells_per_class": cells_per_class,
        "all_cells_have_10_observations": bool((cell_counts == 10).all()) if inferred_cell else False,
        "all_classes_have_30_cells": bool((cells_per_class == 30).all()) if inferred_label and inferred_cell else False,
        "inferred_cell_id_col": inferred_cell,
        "effective_cell_id_col": effective_cell,
        "inferred_label_col": inferred_label,
        "inferred_feature_cols": feature_cols,
        "inference_errors": inference_errors,
    }


def get_label_candidates(df: pd.DataFrame) -> list[str]:
    candidates = []
    for col in df.columns:
        nunique = df[col].nunique(dropna=True)
        if col.lower() in LABEL_HINTS or (2 <= nunique <= 10 and df[col].dtype == "object"):
            candidates.append(col)
    return candidates


def get_cell_id_candidates(df: pd.DataFrame) -> list[str]:
    candidates = []
    for col in df.columns:
        counts = df.groupby(col, dropna=False).size()
        if col.lower() in CELL_ID_HINTS or (1 < counts.shape[0] < len(df) and counts.mode().iloc[0] == 10):
            candidates.append(col)
    return candidates


def write_data_analysis_report(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    analysis = analyze_data(config_path)
    out = PROJECT_ROOT / "outputs" / "reports" / "data_analysis_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = analysis["df"]
    lines = [
        "# Data Analysis Report",
        "",
        f"- File path: `{analysis['data_path']}`",
        f"- Rows: {analysis['rows']}",
        f"- Columns: {analysis['cols']}",
        "",
        "## Columns",
        "",
        "\n".join(f"- `{c}`" for c in analysis["columns"]),
        "",
        "## Data Types",
        "",
        analysis["dtypes"].to_markdown(),
        "",
        "## Missing Values",
        "",
        analysis["missing"].to_markdown(),
        "",
        "## Column Candidates",
        "",
        f"- Label column candidates: {analysis['label_candidates']}",
        f"- Cell ID column candidates: {analysis['cell_id_candidates']}",
        "",
        "## Class Distribution",
        "",
        analysis["class_distribution"].to_markdown() if len(analysis["class_distribution"]) else "Label column not inferred.",
        "",
        "## Observations Per Cell",
        "",
        analysis["cell_observation_counts"].describe().to_markdown() if len(analysis["cell_observation_counts"]) else "Cell ID column not inferred.",
        "",
        f"- Every Cell has 10 observations: {analysis['all_cells_have_10_observations']}",
        f"- Every class has 30 Cells: {analysis['all_classes_have_30_cells']}",
        "",
        "## Inferred Schema",
        "",
        f"- Cell ID column: `{analysis['inferred_cell_id_col']}`",
        f"- Effective Cell grouping column used by code: `{analysis['effective_cell_id_col']}`",
        f"- Label column: `{analysis['inferred_label_col']}`",
        f"- AFM feature columns: {analysis['inferred_feature_cols']}",
    ]
    if len(analysis["cell_observation_counts"]):
        lines += ["", "## Cell Observation Count Table", "", analysis["cell_observation_counts"].to_frame("n_observations").to_markdown()]
    if len(analysis["cells_per_class"]):
        lines += ["", "## Cells Per Class", "", analysis["cells_per_class"].to_frame("n_cells").to_markdown()]
    if analysis["inference_errors"]:
        lines += [
            "",
            "## Inference Errors",
            "",
            *[f"- {err}" for err in analysis["inference_errors"]],
            "",
            "Please set `columns.cell_id` and/or `columns.label` in `configs/config.yaml`.",
        ]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
