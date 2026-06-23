from __future__ import annotations

import torch
from torch.utils.data import Dataset


class AFMObservationDataset(Dataset):
    def __init__(self, X, y, cell_ids):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.cell_ids = list(cell_ids)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.cell_ids[idx]
