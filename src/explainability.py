from __future__ import annotations

from pathlib import Path
from typing import Callable
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data_utils import PROJECT_ROOT


warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but StandardScaler was fitted with feature names",
)


def _save_importance(values, feature_cols: list[str], model_name: str, method: str) -> Path:
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) != len(feature_cols):
        raise ValueError(f"Expected {len(feature_cols)} importance values, got {len(values)}.")
    out_csv = PROJECT_ROOT / "outputs" / "metrics" / f"{model_name}_{method}_importance.csv"
    out_png = PROJECT_ROOT / "outputs" / "figures" / f"{model_name}_{method}_importance.png"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    imp = pd.DataFrame({"feature": feature_cols, "importance": values}).sort_values("importance", ascending=False)
    imp.to_csv(out_csv, index=False)
    plt.figure(figsize=(7, 4.5))
    sns.barplot(data=imp, x="importance", y="feature", color="#2878B5")
    plt.title(f"{model_name}: {method.replace('_', ' ').title()} Importance")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    return out_csv


def save_native_importance(model, feature_cols: list[str], model_name: str) -> Path | None:
    if not hasattr(model, "feature_importances_"):
        print(f"Warning: {model_name} does not expose native feature importances.")
        return None
    return _save_importance(model.feature_importances_, feature_cols, model_name, "native")


def save_permutation_importance(
    predict_fn: Callable,
    X,
    y,
    feature_cols: list[str],
    model_name: str,
    seed: int = 42,
    n_repeats: int = 30,
) -> Path:
    input_has_columns = isinstance(X, pd.DataFrame)
    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y)

    def predict(values):
        model_input = pd.DataFrame(values, columns=feature_cols) if input_has_columns else values
        return np.asarray(predict_fn(model_input))

    baseline = float(np.mean(predict(X_array) == y_array))
    rng = np.random.default_rng(seed)
    importances = []
    for feature_idx in range(X_array.shape[1]):
        drops = []
        for _ in range(n_repeats):
            shuffled = X_array.copy()
            shuffled[:, feature_idx] = rng.permutation(shuffled[:, feature_idx])
            score = float(np.mean(predict(shuffled) == y_array))
            drops.append(baseline - score)
        importances.append(max(0.0, float(np.mean(drops))))
    return _save_importance(importances, feature_cols, model_name, "permutation")


def _aggregate_shap_values(shap_values, n_features: int) -> np.ndarray:
    values = shap_values.values if hasattr(shap_values, "values") else shap_values
    if isinstance(values, list):
        arrays = [np.asarray(v) for v in values]
        return np.mean([np.mean(np.abs(v), axis=0) for v in arrays], axis=0)
    arr = np.asarray(values)
    if arr.ndim == 2:
        return np.mean(np.abs(arr), axis=0)
    feature_axes = [axis for axis, size in enumerate(arr.shape) if size == n_features]
    feature_axis = 1 if arr.ndim > 1 and arr.shape[1] == n_features else feature_axes[-1]
    moved = np.moveaxis(arr, feature_axis, -1)
    return np.mean(np.abs(moved), axis=tuple(range(moved.ndim - 1)))


def save_tree_shap_importance(model, X_sample, feature_cols: list[str], model_name: str) -> Path | None:
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_sample)
        values = _aggregate_shap_values(shap_values, len(feature_cols))
        return _save_importance(values, feature_cols, model_name, "shap")
    except Exception as exc:
        print(f"Warning: SHAP failed for {model_name} ({exc}); native/permutation results remain available.")
        return None


def save_model_agnostic_shap_importance(
    predict_proba_fn: Callable,
    X_background,
    X_explain,
    feature_cols: list[str],
    model_name: str,
    seed: int = 42,
) -> Path | None:
    try:
        import shap

        rng = np.random.default_rng(seed)
        background = np.asarray(X_background, dtype=float)
        explain = np.asarray(X_explain, dtype=float)
        if len(background) > 50:
            background = background[rng.choice(len(background), size=50, replace=False)]
        if len(explain) > 60:
            explain = explain[rng.choice(len(explain), size=60, replace=False)]
        masker = shap.maskers.Independent(background, max_samples=50)
        def named_predict(values):
            return predict_proba_fn(pd.DataFrame(values, columns=feature_cols))

        explainer = shap.Explainer(
            named_predict,
            masker,
            algorithm="permutation",
            feature_names=feature_cols,
            seed=seed,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            shap_values = explainer(explain, max_evals=2 * len(feature_cols) + 1)
        values = _aggregate_shap_values(shap_values, len(feature_cols))
        return _save_importance(values, feature_cols, model_name, "shap")
    except Exception as exc:
        print(f"Warning: model-agnostic SHAP failed for {model_name} ({exc}); permutation results remain available.")
        return None


def save_explainability_comparison(model_names: list[str]) -> Path | None:
    tables = []
    for model_name in model_names:
        path = PROJECT_ROOT / "outputs" / "metrics" / f"{model_name}_permutation_importance.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path).set_index("feature")[["importance"]]
        total = df["importance"].sum()
        df[model_name] = df["importance"] / total if total > 0 else 0.0
        tables.append(df[[model_name]])
    if not tables:
        return None
    comparison = pd.concat(tables, axis=1).fillna(0.0)
    csv_path = PROJECT_ROOT / "outputs" / "metrics" / "model_explainability_comparison.csv"
    png_path = PROJECT_ROOT / "outputs" / "figures" / "model_explainability_comparison.png"
    comparison.to_csv(csv_path)
    plt.figure(figsize=(8, 5))
    sns.heatmap(comparison, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1)
    plt.title("Normalized Permutation Importance Across Models")
    plt.xlabel("Model")
    plt.ylabel("AFM feature")
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()
    return csv_path


def write_model_comparison_report() -> Path | None:
    summary_path = PROJECT_ROOT / "outputs" / "metrics" / "summary_baselines.csv"
    importance_path = PROJECT_ROOT / "outputs" / "metrics" / "model_explainability_comparison.csv"
    if not summary_path.exists() or not importance_path.exists():
        return None
    summary = pd.read_csv(summary_path)
    importance = pd.read_csv(importance_path, index_col="feature")
    models = summary[summary["model"].isin(importance.columns)].copy()
    best_observation = models.sort_values("observation_macro_f1", ascending=False).iloc[0]
    best_cell = models.sort_values("cell_macro_f1", ascending=False).iloc[0]
    lines = [
        "# Model Performance and Explainability Comparison",
        "",
        "## Discrimination Performance",
        "",
        models.to_markdown(index=False),
        "",
        f"- Highest observation-level macro-F1: `{best_observation['model']}` ({best_observation['observation_macro_f1']:.4f}).",
        f"- Highest cell-level macro-F1: `{best_cell['model']}` ({best_cell['cell_macro_f1']:.4f}).",
        "",
        "## Explainability Comparison",
        "",
        "Permutation importance is used as the common model-agnostic comparison scale. Values are normalized within each model.",
        "",
        importance.to_markdown(),
        "",
    ]
    for model_name in importance.columns:
        top = importance[model_name].sort_values(ascending=False).head(3)
        ranking = ", ".join(f"`{feature}` ({value:.3f})" for feature, value in top.items())
        lines.append(f"- {model_name}: {ranking}")
    lines += [
        "",
        "## Interpretation Notes",
        "",
        "- Permutation importance measures the test accuracy decrease after shuffling one feature. It is used only for post-hoc explanation, not model selection.",
        "- SHAP importance is saved for every evaluated model. Tree baselines additionally retain native feature importance.",
        "- SupCon explanations are end-to-end: original AFM features are propagated through the training-only scaler, frozen encoder, and downstream classifier.",
        "- Correlated AFM features can share or mask importance, so rankings should be interpreted together with domain knowledge and repeated splits.",
    ]
    out = PROJECT_ROOT / "outputs" / "reports" / "model_comparison_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
