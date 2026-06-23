from __future__ import annotations

import sys
from pathlib import Path

import joblib
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parents[0]
PROJECT_ROOT = THIS_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from data_utils import load_dataset
from explainability import (
    save_explainability_comparison,
    save_model_agnostic_shap_importance,
    save_permutation_importance,
    write_model_comparison_report,
)
from metrics_utils import append_summary, compute_metrics, save_metrics
from split_utils import stratified_group_split
from visualization import save_confusion_matrix, save_model_performance_comparison, save_pca_plot
from vote_utils import cell_level_aggregate
from model import SupConEncoder


def _embed(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).numpy()


def _refresh_model_comparisons():
    model_names = ["random_forest", "svm_rbf", "xgboost", "mlp", "supcon_svm", "supcon_xgboost"]
    save_explainability_comparison(model_names)
    save_model_performance_comparison()
    write_model_comparison_report()


def evaluate_supcon(config_path=PROJECT_ROOT / "configs" / "config.yaml"):
    df, feature_cols, label_col, cell_id_col, config = load_dataset(config_path)
    train_df, test_df, _ = stratified_group_split(df, label_col, cell_id_col, config["test_cells_per_class"], config["seed"])
    ckpt_path = PROJECT_ROOT / "outputs" / "models" / "supcon_encoder.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError("SupCon encoder not found. Run: python src/supcon/train_supcon.py")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    scaler = ckpt["scaler"]
    sup = ckpt["config"]
    encoder = SupConEncoder(len(feature_cols), sup["hidden_dim"], sup["embedding_dim"])
    encoder.load_state_dict(ckpt["model_state"])
    X_train = scaler.transform(train_df[feature_cols])
    X_test = scaler.transform(test_df[feature_cols])
    Z_train = _embed(encoder, X_train)
    Z_test = _embed(encoder, X_test)
    labels = sorted(train_df[label_col].unique())
    save_pca_plot(Z_test, test_df[label_col], "SupCon embedding PCA", "supcon_embedding_pca.png")

    svm = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=config["seed"])
    svm.fit(Z_train, train_df[label_col])
    pred = svm.predict(Z_test)
    proba = svm.predict_proba(Z_test)
    cell_df = cell_level_aggregate(test_df, pred, cell_id_col, label_col, labels, proba)
    metrics = compute_metrics(test_df[label_col], pred, labels, cell_df["true_label"], cell_df["pred_label"])
    save_metrics(metrics, "supcon_svm")
    append_summary("supcon_svm", metrics)
    save_confusion_matrix(test_df[label_col], pred, labels, "SupCon+SVM Observation Confusion Matrix", "supcon_svm_observation_confusion_matrix.png")
    save_confusion_matrix(cell_df["true_label"], cell_df["pred_label"], labels, "SupCon+SVM Cell Confusion Matrix", "supcon_svm_cell_confusion_matrix.png")
    joblib.dump(svm, PROJECT_ROOT / "outputs" / "models" / "supcon_svm.pkl")

    def supcon_svm_proba(raw_X):
        scaled = scaler.transform(raw_X)
        return svm.predict_proba(_embed(encoder, scaled))

    def supcon_svm_predict(raw_X):
        scaled = scaler.transform(raw_X)
        return svm.predict(_embed(encoder, scaled))

    save_permutation_importance(
        supcon_svm_predict,
        test_df[feature_cols],
        test_df[label_col],
        feature_cols,
        "supcon_svm",
        config["seed"],
    )
    save_model_agnostic_shap_importance(
        supcon_svm_proba,
        train_df[feature_cols],
        test_df[feature_cols],
        feature_cols,
        "supcon_svm",
        config["seed"],
    )

    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        print(f"Warning: xgboost is not installed or failed to import ({exc}); skipping SupCon+XGBoost.")
        _refresh_model_comparisons()
        return {"supcon_svm": metrics, "supcon_xgboost": None}
    le = LabelEncoder()
    y_train_enc = le.fit_transform(train_df[label_col])
    xgb = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, objective="multi:softprob", eval_metric="mlogloss", random_state=config["seed"])
    xgb.fit(Z_train, y_train_enc)
    pred_x = le.inverse_transform(xgb.predict(Z_test).astype(int))
    proba_x = xgb.predict_proba(Z_test)
    cell_x = cell_level_aggregate(test_df, pred_x, cell_id_col, label_col, labels, proba_x)
    metrics_x = compute_metrics(test_df[label_col], pred_x, labels, cell_x["true_label"], cell_x["pred_label"])
    save_metrics(metrics_x, "supcon_xgboost")
    append_summary("supcon_xgboost", metrics_x)
    save_confusion_matrix(test_df[label_col], pred_x, labels, "SupCon+XGBoost Observation Confusion Matrix", "supcon_xgboost_observation_confusion_matrix.png")
    save_confusion_matrix(cell_x["true_label"], cell_x["pred_label"], labels, "SupCon+XGBoost Cell Confusion Matrix", "supcon_xgboost_cell_confusion_matrix.png")
    joblib.dump({"model": xgb, "label_encoder": le}, PROJECT_ROOT / "outputs" / "models" / "supcon_xgboost.pkl")

    def supcon_xgb_proba(raw_X):
        scaled = scaler.transform(raw_X)
        return xgb.predict_proba(_embed(encoder, scaled))

    def supcon_xgb_predict(raw_X):
        scaled = scaler.transform(raw_X)
        pred_encoded = xgb.predict(_embed(encoder, scaled)).astype(int)
        return le.inverse_transform(pred_encoded)

    save_permutation_importance(
        supcon_xgb_predict,
        test_df[feature_cols],
        test_df[label_col],
        feature_cols,
        "supcon_xgboost",
        config["seed"],
    )
    save_model_agnostic_shap_importance(
        supcon_xgb_proba,
        train_df[feature_cols],
        test_df[feature_cols],
        feature_cols,
        "supcon_xgboost",
        config["seed"],
    )
    _refresh_model_comparisons()
    return {"supcon_svm": metrics, "supcon_xgboost": metrics_x}


if __name__ == "__main__":
    evaluate_supcon()
