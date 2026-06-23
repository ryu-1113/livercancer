from __future__ import annotations

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_utils import PROJECT_ROOT
from explainability import save_native_importance, save_permutation_importance, save_tree_shap_importance
from metrics_utils import append_summary, compute_metrics, save_metrics
from visualization import save_confusion_matrix, save_pca_plot
from vote_utils import cell_level_aggregate


def train_random_forest(train_df, test_df, feature_cols, label_col, cell_id_col, seed=42):
    labels = sorted(train_df[label_col].unique())
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced")),
        ]
    )
    X_train, y_train = train_df[feature_cols], train_df[label_col]
    X_test, y_test = test_df[feature_cols], test_df[label_col]
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)
    cell_df = cell_level_aggregate(test_df, pred, cell_id_col, label_col, labels, proba)
    metrics = compute_metrics(y_test, pred, labels, cell_df["true_label"], cell_df["pred_label"])
    save_metrics(metrics, "random_forest")
    append_summary("random_forest", metrics)
    save_confusion_matrix(y_test, pred, labels, "Random Forest Observation Confusion Matrix", "random_forest_observation_confusion_matrix.png")
    save_confusion_matrix(cell_df["true_label"], cell_df["pred_label"], labels, "Random Forest Cell Confusion Matrix", "random_forest_cell_confusion_matrix.png")
    scaler = pipe.named_steps["scaler"]
    save_pca_plot(scaler.transform(X_test), y_test, "Random Forest test PCA", "random_forest_test_pca.png")
    save_native_importance(pipe.named_steps["model"], feature_cols, "random_forest")
    save_permutation_importance(pipe.predict, X_test, y_test, feature_cols, "random_forest", seed)
    save_tree_shap_importance(
        pipe.named_steps["model"], scaler.transform(X_test), feature_cols, "random_forest"
    )
    model_path = PROJECT_ROOT / "outputs" / "models" / "random_forest.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    return metrics
