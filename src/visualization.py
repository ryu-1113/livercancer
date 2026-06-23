from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from data_utils import PROJECT_ROOT


def save_confusion_matrix(y_true, y_pred, labels: list[str], title: str, filename: str) -> Path:
    out = PROJECT_ROOT / "outputs" / "figures" / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out


def save_pca_plot(X, y, title: str, filename: str) -> Path:
    out = PROJECT_ROOT / "outputs" / "figures" / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    emb = PCA(n_components=2, random_state=42).fit_transform(X)
    plot_df = pd.DataFrame({"PC1": emb[:, 0], "PC2": emb[:, 1], "label": y})
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="label", s=45, alpha=0.85)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out


def save_model_performance_comparison() -> Path | None:
    summary_path = PROJECT_ROOT / "outputs" / "metrics" / "summary_baselines.csv"
    if not summary_path.exists():
        return None
    summary = pd.read_csv(summary_path)
    metric_cols = [
        "observation_accuracy",
        "observation_macro_f1",
        "cell_accuracy",
        "cell_macro_f1",
    ]
    long_df = summary.melt(id_vars="model", value_vars=metric_cols, var_name="metric", value_name="score")
    out = PROJECT_ROOT / "outputs" / "figures" / "model_performance_comparison.png"
    plt.figure(figsize=(11, 5.5))
    sns.barplot(data=long_df, x="model", y="score", hue="metric")
    plt.ylim(0, 1.05)
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.title("Classification Performance Across Models")
    plt.xticks(rotation=20, ha="right")
    plt.legend(loc="lower left", ncol=2)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out


def save_loss_curve(losses: list[float], title: str, filename: str) -> Path:
    out = PROJECT_ROOT / "outputs" / "figures" / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, len(losses) + 1), losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out
