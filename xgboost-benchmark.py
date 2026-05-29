import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, GroupKFold, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# --- 1. Environment Setup ---
OUTPUT_DIR = 'xg_info'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 2. Data Loading & Stratified Cell-Wise Splitting ---
print("--- Loading and Splitting Data ---")
df = pd.read_csv('data/processed_cells.csv')
df = df.dropna()  # Ensure no missing values for modeling

# Encode target labels to 0, 1, 2
le = LabelEncoder()
df['target'] = le.fit_transform(df['label'])

# Create global unique ID for each cell to prevent identity overlap
df['global_cell_id'] = df['label'].astype(str) + "_" + df['cell_id'].astype(str)

X = df[['height', 'roughness', 'length', 'width', 'aspect_ratio', 'adhesion', 'modulus']]
y = df['target']
groups = df['global_cell_id']

# Extract unique cells and their matching labels for stratified splitting
unique_cells_info = df[['global_cell_id', 'label']].drop_duplicates()

# Stratified split: 80% (72 cells/24 per type) for development, 20% (18 cells/6 per type) for testing
train_cells, test_cells = train_test_split(
    unique_cells_info['global_cell_id'],
    test_size=0.2,
    stratify=unique_cells_info['label'],
    random_state=42
)

train_mask = groups.isin(train_cells)
test_mask = groups.isin(test_cells)

X_train, y_train, groups_train = X[train_mask], y[train_mask], groups[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"Total cells: {len(unique_cells_info)}")
print(f"Training on: {len(train_cells)} cells (24 per type)")
print(f"Testing on: {len(test_cells)} cells (6 per type)")

# --- 3. Hyperparameter Tuning with GroupKFold ---
print("\n--- Starting Hyperparameter Search ---")
# Use GroupKFold to ensure cells are kept intact within CV folds
gkf = GroupKFold(n_splits=4)

xgb_base = XGBClassifier(eval_metric='mlogloss', random_state=42)

param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 300, 500],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

grid_search = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid,
    cv=gkf,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train, y_train, groups=groups_train)
best_params = grid_search.best_params_
print(f"Best Hyperparameters: {best_params}")

# --- 4. Final Training & History Logging ---
print("\n--- Training Best Model with Evaluation Logging ---")
# Retrain with evaluation set to capture training curves/logs
best_xgb = XGBClassifier(**best_params, eval_metric='mlogloss', random_state=42)
best_xgb.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    verbose=False
)

# Extract logs
eval_logs = best_xgb.evals_result()

# --- 5. Evaluation & Metrics Generation ---
# Predictions for both sets to monitor generalization and overfitting
y_train_pred = best_xgb.predict(X_train)
y_test_pred = best_xgb.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"Final Train Accuracy: {train_acc:.4f}")
print(f"Final Test Accuracy: {test_acc:.4f}")

train_report = classification_report(y_train, y_train_pred, target_names=le.classes_)
test_report = classification_report(y_test, y_test_pred, target_names=le.classes_)

# Save reports and best params to a text file
summary_path = os.path.join(OUTPUT_DIR, 'execution_summary.txt')
with open(summary_path, 'w') as f:
    f.write("=== XGBOOST BENCHMARK SUMMARY ===\n\n")
    f.write(f"Best Hyperparameters:\n{best_params}\n\n")
    f.write(f"Train Accuracy: {train_acc:.4f}\n")
    f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
    f.write("=== CLASSIFICATION REPORT (TRAIN SET) ===\n")
    f.write(train_report)
    f.write("\n=== CLASSIFICATION REPORT (HOLD-OUT TEST SET) ===\n")
    f.write(test_report)

print(f"Metrics saved to: {summary_path}")

# --- 6. Data Visualization & Export ---
# Plot 1: Learning Curves (Loss Log)
plt.figure(figsize=(10, 5))
plt.plot(eval_logs['validation_0']['mlogloss'], label='Train Loss')
plt.plot(eval_logs['validation_1']['mlogloss'], label='Test Loss (Hold-out)')
plt.title('XGBoost Training Log-Loss Curve')
plt.xlabel('Boosting Rounds (Epochs)')
plt.ylabel('Multi-class LogLoss')
plt.legend()
plt.grid(True)
curve_path = os.path.join(OUTPUT_DIR, 'learning_curve.png')
plt.savefig(curve_path, dpi=300, bbox_inches='tight')
plt.close()

# Plot 2: Confusion Matrix (Test Set)
cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix - Hold-out Test Set')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
matrix_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
plt.savefig(matrix_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Visualizations saved to '{OUTPUT_DIR}' folder successfully.")