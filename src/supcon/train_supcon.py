from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parents[0]
PROJECT_ROOT = THIS_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from data_utils import load_dataset
from split_utils import stratified_group_split
from visualization import save_loss_curve
from dataset import AFMObservationDataset
from loss import SupervisedContrastiveLoss
from model import SupConEncoder


def train_supcon(config_path=PROJECT_ROOT / "configs" / "config.yaml"):
    df, feature_cols, label_col, cell_id_col, config = load_dataset(config_path)
    train_df, _, _ = stratified_group_split(df, label_col, cell_id_col, config["test_cells_per_class"], config["seed"])
    sup = config["supcon"]
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols])
    encoder_y = LabelEncoder()
    y_train = encoder_y.fit_transform(train_df[label_col])
    dataset = AFMObservationDataset(X_train, y_train, train_df[cell_id_col].tolist())
    loader = DataLoader(dataset, batch_size=sup["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(config["seed"]))
    model = SupConEncoder(len(feature_cols), sup["hidden_dim"], sup["embedding_dim"])
    criterion = SupervisedContrastiveLoss(sup["temperature"])
    opt = torch.optim.Adam(model.parameters(), lr=sup["learning_rate"], weight_decay=1e-4)
    losses = []
    model.train()
    for _ in range(sup["epochs"]):
        batch_losses = []
        for xb, yb, _ in loader:
            opt.zero_grad()
            z = model(xb)
            loss = criterion(z, yb)
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        losses.append(float(np.mean(batch_losses)))
    out = PROJECT_ROOT / "outputs" / "models" / "supcon_encoder.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "scaler": scaler,
            "label_encoder": encoder_y,
            "feature_cols": feature_cols,
            "label_col": label_col,
            "cell_id_col": cell_id_col,
            "config": sup,
        },
        out,
    )
    save_loss_curve(losses, "SupCon training loss", "supcon_loss_curve.png")
    print(f"Saved SupCon encoder to {out}")
    return out


if __name__ == "__main__":
    train_supcon()
