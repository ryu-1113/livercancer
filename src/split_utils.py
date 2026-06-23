from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import PROJECT_ROOT


def stratified_group_split(
    df: pd.DataFrame,
    label_col: str,
    cell_id_col: str,
    test_cells_per_class: int = 6,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    train_cells = []
    test_cells = []
    details = []
    cell_label = df[[cell_id_col, label_col]].drop_duplicates()
    inconsistent = cell_label.groupby(cell_id_col)[label_col].nunique()
    bad_cells = inconsistent[inconsistent > 1]
    if not bad_cells.empty:
        raise ValueError(f"Cells with multiple labels found: {bad_cells.index.tolist()}")
    for label in sorted(df[label_col].dropna().unique()):
        cells = sorted(df.loc[df[label_col] == label, cell_id_col].unique())
        if len(cells) <= test_cells_per_class:
            raise ValueError(f"Class {label} has only {len(cells)} cells, cannot hold out {test_cells_per_class}.")
        chosen_test = sorted(rng.choice(cells, size=test_cells_per_class, replace=False).tolist())
        chosen_train = [c for c in cells if c not in set(chosen_test)]
        test_cells.extend(chosen_test)
        train_cells.extend(chosen_train)
        details.append({"label": label, "train_cells": len(chosen_train), "test_cells": len(chosen_test), "test_cell_ids": chosen_test})
    train_df = df[df[cell_id_col].isin(train_cells)].copy()
    test_df = df[df[cell_id_col].isin(test_cells)].copy()
    validate_split(train_df, test_df, label_col, cell_id_col, test_cells_per_class)
    info = {
        "seed": seed,
        "test_cells_per_class": test_cells_per_class,
        "details": details,
        "train_cell_ids": sorted(train_cells),
        "test_cell_ids": sorted(test_cells),
    }
    write_split_report(train_df, test_df, label_col, cell_id_col, info)
    return train_df, test_df, info


def validate_split(train_df: pd.DataFrame, test_df: pd.DataFrame, label_col: str, cell_id_col: str, test_cells_per_class: int) -> None:
    train_cells = set(train_df[cell_id_col].unique())
    test_cells = set(test_df[cell_id_col].unique())
    overlap = train_cells & test_cells
    if overlap:
        raise ValueError(f"Train/test Cell ID overlap detected: {sorted(overlap)}")
    expected_train = {}
    expected_test = {}
    for label in sorted(pd.concat([train_df[label_col], test_df[label_col]]).dropna().unique()):
        train_n = train_df.loc[train_df[label_col] == label, cell_id_col].nunique()
        test_n = test_df.loc[test_df[label_col] == label, cell_id_col].nunique()
        expected_train[label] = train_n
        expected_test[label] = test_n
        if test_n != test_cells_per_class:
            raise ValueError(f"Class {label}: expected {test_cells_per_class} test cells, got {test_n}.")
        if train_n != 30 - test_cells_per_class:
            raise ValueError(f"Class {label}: expected {30 - test_cells_per_class} train cells, got {train_n}.")


def write_split_report(train_df: pd.DataFrame, test_df: pd.DataFrame, label_col: str, cell_id_col: str, info: dict) -> Path:
    out = PROJECT_ROOT / "outputs" / "reports" / "split_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    train_counts = train_df.groupby(label_col)[cell_id_col].nunique().to_frame("train_cells")
    test_counts = test_df.groupby(label_col)[cell_id_col].nunique().to_frame("test_cells")
    obs_counts = pd.concat(
        [
            train_df[label_col].value_counts().sort_index().rename("train_observations"),
            test_df[label_col].value_counts().sort_index().rename("test_observations"),
        ],
        axis=1,
    )
    lines = [
        "# Split Report",
        "",
        f"- Seed: {info['seed']}",
        f"- Test cells per class: {info['test_cells_per_class']}",
        f"- Train observations: {len(train_df)}",
        f"- Test observations: {len(test_df)}",
        f"- Train cells: {train_df[cell_id_col].nunique()}",
        f"- Test cells: {test_df[cell_id_col].nunique()}",
        f"- Cell ID overlap: {len(set(train_df[cell_id_col]) & set(test_df[cell_id_col]))}",
        "",
        "## Cells Per Class",
        "",
        train_counts.join(test_counts).to_markdown(),
        "",
        "## Observations Per Class",
        "",
        obs_counts.to_markdown(),
        "",
        "## Test Cell IDs",
        "",
    ]
    for item in info["details"]:
        lines.append(f"- {item['label']}: {item['test_cell_ids']}")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
