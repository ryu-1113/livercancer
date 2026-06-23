from __future__ import annotations

import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_utils import PROJECT_ROOT
from explainability import save_model_agnostic_shap_importance, save_permutation_importance
from metrics_utils import append_summary, compute_metrics, save_metrics
from visualization import save_confusion_matrix
from vote_utils import cell_level_aggregate


def train_svm_rbf(train_df, test_df, feature_cols, label_col, cell_id_col, seed=42):
    labels = sorted(train_df[label_col].unique())
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed)),
        ]
    )
    X_train, y_train = train_df[feature_cols], train_df[label_col]
    X_test, y_test = test_df[feature_cols], test_df[label_col]
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)
    cell_df = cell_level_aggregate(test_df, pred, cell_id_col, label_col, labels, proba)
    metrics = compute_metrics(y_test, pred, labels, cell_df["true_label"], cell_df["pred_label"])
    save_metrics(metrics, "svm_rbf")
    append_summary("svm_rbf", metrics)
    save_confusion_matrix(y_test, pred, labels, "SVM-RBF Observation Confusion Matrix", "svm_rbf_observation_confusion_matrix.png")
    save_confusion_matrix(cell_df["true_label"], cell_df["pred_label"], labels, "SVM-RBF Cell Confusion Matrix", "svm_rbf_cell_confusion_matrix.png")
    save_permutation_importance(pipe.predict, X_test, y_test, feature_cols, "svm_rbf", seed)
    save_model_agnostic_shap_importance(
        pipe.predict_proba, X_train, X_test, feature_cols, "svm_rbf", seed
    )
    model_path = PROJECT_ROOT / "outputs" / "models" / "svm_rbf.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    return metrics
