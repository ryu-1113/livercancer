from __future__ import annotations

import random

import numpy as np

from baselines.mlp import train_mlp
from baselines.random_forest import train_random_forest
from baselines.svm_rbf import train_svm_rbf
from baselines.xgboost_model import train_xgboost
from data_utils import DEFAULT_CONFIG_PATH, load_dataset, write_data_analysis_report
from explainability import save_explainability_comparison, write_model_comparison_report
from split_utils import stratified_group_split
from visualization import save_model_performance_comparison


def main():
    write_data_analysis_report(DEFAULT_CONFIG_PATH)
    df, feature_cols, label_col, cell_id_col, config = load_dataset(DEFAULT_CONFIG_PATH)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    train_df, test_df, _ = stratified_group_split(df, label_col, cell_id_col, config["test_cells_per_class"], seed)
    enabled = config["baseline_models"]
    if enabled.get("random_forest", True):
        print("Running Random Forest...")
        train_random_forest(train_df, test_df, feature_cols, label_col, cell_id_col, seed)
    if enabled.get("svm_rbf", True):
        print("Running SVM-RBF...")
        train_svm_rbf(train_df, test_df, feature_cols, label_col, cell_id_col, seed)
    if enabled.get("xgboost", True):
        print("Running XGBoost...")
        train_xgboost(train_df, test_df, feature_cols, label_col, cell_id_col, seed)
    if enabled.get("mlp", True):
        print("Running MLP...")
        sup = config.get("supcon", {})
        train_mlp(
            train_df,
            test_df,
            feature_cols,
            label_col,
            cell_id_col,
            seed,
            epochs=int(sup.get("epochs", 200)),
            batch_size=int(sup.get("batch_size", 64)),
            lr=float(sup.get("learning_rate", 0.001)),
        )
    enabled_names = [name for name in ["random_forest", "svm_rbf", "xgboost", "mlp"] if enabled.get(name, True)]
    enabled_names.extend(["supcon_svm", "supcon_xgboost"])
    save_explainability_comparison(enabled_names)
    save_model_performance_comparison()
    write_model_comparison_report()
    print("All enabled baselines finished. Metrics are in outputs/metrics.")


if __name__ == "__main__":
    main()
