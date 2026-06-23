from __future__ import annotations

import numpy as np
import pandas as pd


def cell_level_aggregate(
    df: pd.DataFrame,
    pred_labels,
    cell_id_col: str,
    label_col: str,
    class_labels: list[str],
    pred_proba=None,
    method: str = "auto",
) -> pd.DataFrame:
    work = df[[cell_id_col, label_col]].copy()
    work["pred"] = pred_labels
    use_proba = pred_proba is not None and method in {"auto", "probability", "average_probability"}
    if use_proba:
        proba = np.asarray(pred_proba)
        for idx, label in enumerate(class_labels):
            work[f"prob_{label}"] = proba[:, idx]
    rows = []
    for cell_id, group in work.groupby(cell_id_col):
        true_label = group[label_col].mode().iloc[0]
        if use_proba:
            avg = group[[f"prob_{label}" for label in class_labels]].mean()
            pred = avg.idxmax().replace("prob_", "", 1)
            row = {cell_id_col: cell_id, "true_label": true_label, "pred_label": pred}
            row.update(avg.to_dict())
        else:
            pred = group["pred"].value_counts().sort_values(ascending=False).index[0]
            row = {cell_id_col: cell_id, "true_label": true_label, "pred_label": pred}
            for label in class_labels:
                row[f"prob_{label}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)
