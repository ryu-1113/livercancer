from __future__ import annotations

import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from data_utils import PROJECT_ROOT
from explainability import save_model_agnostic_shap_importance, save_native_importance, save_permutation_importance
from metrics_utils import append_summary, compute_metrics, save_metrics
from visualization import save_confusion_matrix
from vote_utils import cell_level_aggregate


def train_xgboost(train_df, test_df, feature_cols, label_col, cell_id_col, seed=42):
    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        print(f"Warning: xgboost is not installed or failed to import ({exc}); skipping XGBoost.")
        return None
    labels = sorted(train_df[label_col].unique())
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(train_df[label_col])
    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=seed,
    )
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]
    pipe.fit(X_train, y_train_enc)
    pred_enc = pipe.predict(X_test)
    pred = encoder.inverse_transform(pred_enc.astype(int))
    proba = pipe.predict_proba(X_test)
    cell_df = cell_level_aggregate(test_df, pred, cell_id_col, label_col, labels, proba)
    metrics = compute_metrics(test_df[label_col], pred, labels, cell_df["true_label"], cell_df["pred_label"])
    save_metrics(metrics, "xgboost")
    append_summary("xgboost", metrics)
    save_confusion_matrix(test_df[label_col], pred, labels, "XGBoost Observation Confusion Matrix", "xgboost_observation_confusion_matrix.png")
    save_confusion_matrix(cell_df["true_label"], cell_df["pred_label"], labels, "XGBoost Cell Confusion Matrix", "xgboost_cell_confusion_matrix.png")
    save_native_importance(pipe.named_steps["model"], feature_cols, "xgboost")
    save_permutation_importance(
        lambda X: encoder.inverse_transform(pipe.predict(X).astype(int)),
        X_test,
        test_df[label_col],
        feature_cols,
        "xgboost",
        seed,
    )
    save_model_agnostic_shap_importance(
        pipe.predict_proba, X_train, X_test, feature_cols, "xgboost", seed
    )
    model_path = PROJECT_ROOT / "outputs" / "models" / "xgboost.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "label_encoder": encoder}, model_path)
    return metrics
