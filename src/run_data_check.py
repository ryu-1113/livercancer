from __future__ import annotations

from data_utils import DEFAULT_CONFIG_PATH, load_dataset, write_data_analysis_report
from split_utils import stratified_group_split


def main():
    report = write_data_analysis_report(DEFAULT_CONFIG_PATH)
    df, feature_cols, label_col, cell_id_col, config = load_dataset(DEFAULT_CONFIG_PATH)
    stratified_group_split(df, label_col, cell_id_col, config["test_cells_per_class"], config["seed"])
    print(f"Data analysis report saved to {report}")
    print("Split check passed. Report saved to outputs/reports/split_report.md")
    print(f"Features: {feature_cols}")
    print(f"Label column: {label_col}; Cell ID column: {cell_id_col}")


if __name__ == "__main__":
    main()
