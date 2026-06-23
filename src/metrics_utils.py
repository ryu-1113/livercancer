from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data_utils import PROJECT_ROOT


def compute_metrics(
    y_true,
    y_pred,
    labels: list[str],
    cell_true=None,
    cell_pred=None,
) -> dict[str, Any]:
    metrics = {
        "observation_accuracy": float(accuracy_score(y_true, y_pred)),
        "observation_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "observation_classification_report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "observation_confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }
    if cell_true is not None and cell_pred is not None:
        metrics.update(
            {
                "cell_accuracy": float(accuracy_score(cell_true, cell_pred)),
                "cell_macro_f1": float(f1_score(cell_true, cell_pred, labels=labels, average="macro", zero_division=0)),
                "cell_classification_report": classification_report(cell_true, cell_pred, labels=labels, output_dict=True, zero_division=0),
                "cell_confusion_matrix": confusion_matrix(cell_true, cell_pred, labels=labels).tolist(),
            }
        )
    return metrics


def save_metrics(metrics: dict[str, Any], model_name: str) -> tuple[Path, Path]:
    out_dir = PROJECT_ROOT / "outputs" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{model_name}_metrics.json"
    csv_path = out_dir / f"{model_name}_metrics.csv"
    json_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = {
        k: v
        for k, v in metrics.items()
        if isinstance(v, (int, float, str, bool, np.integer, np.floating))
    }
    pd.DataFrame([flat]).to_csv(csv_path, index=False)
    return json_path, csv_path


def append_summary(model_name: str, metrics: dict[str, Any]) -> Path:
    out = PROJECT_ROOT / "outputs" / "metrics" / "summary_baselines.csv"
    row = {
        "model": model_name,
        "observation_accuracy": metrics.get("observation_accuracy"),
        "observation_macro_f1": metrics.get("observation_macro_f1"),
        "cell_accuracy": metrics.get("cell_accuracy"),
        "cell_macro_f1": metrics.get("cell_macro_f1"),
    }
    if out.exists():
        df = pd.read_csv(out)
        df = df[df["model"] != model_name]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(out, index=False)
    return out
