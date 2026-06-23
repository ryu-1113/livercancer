from __future__ import annotations

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils import PROJECT_ROOT
from explainability import save_model_agnostic_shap_importance, save_permutation_importance
from metrics_utils import append_summary, compute_metrics, save_metrics
from visualization import save_confusion_matrix, save_loss_curve
from vote_utils import cell_level_aggregate


class SmallMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(train_df, test_df, feature_cols, label_col, cell_id_col, seed=42, epochs=200, batch_size=64, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    labels = sorted(train_df[label_col].unique())
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df[label_col])
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols])
    X_test = scaler.transform(test_df[feature_cols])
    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    model = SmallMLP(len(feature_cols), len(labels))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    model.train()
    for _ in range(epochs):
        batch_losses = []
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        losses.append(float(np.mean(batch_losses)))
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32))
        proba = torch.softmax(logits, dim=1).numpy()
        pred = label_encoder.inverse_transform(proba.argmax(axis=1))
    cell_df = cell_level_aggregate(test_df, pred, cell_id_col, label_col, labels, proba)
    metrics = compute_metrics(test_df[label_col], pred, labels, cell_df["true_label"], cell_df["pred_label"])
    save_metrics(metrics, "mlp")
    append_summary("mlp", metrics)
    save_confusion_matrix(test_df[label_col], pred, labels, "MLP Observation Confusion Matrix", "mlp_observation_confusion_matrix.png")
    save_confusion_matrix(cell_df["true_label"], cell_df["pred_label"], labels, "MLP Cell Confusion Matrix", "mlp_cell_confusion_matrix.png")
    save_loss_curve(losses, "MLP training loss", "mlp_loss_curve.png")
    def predict_proba(raw_X):
        model.eval()
        scaled = scaler.transform(np.asarray(raw_X, dtype=float))
        with torch.no_grad():
            return torch.softmax(model(torch.tensor(scaled, dtype=torch.float32)), dim=1).numpy()

    def predict_labels(raw_X):
        return label_encoder.inverse_transform(predict_proba(raw_X).argmax(axis=1))

    save_permutation_importance(predict_labels, test_df[feature_cols], test_df[label_col], feature_cols, "mlp", seed)
    save_model_agnostic_shap_importance(
        predict_proba, train_df[feature_cols], test_df[feature_cols], feature_cols, "mlp", seed
    )
    model_path = PROJECT_ROOT / "outputs" / "models" / "mlp.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "scaler": scaler, "label_encoder": label_encoder, "feature_cols": feature_cols}, model_path)
    return metrics
