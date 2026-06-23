from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SupConEncoder(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 64, embedding_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return F.normalize(z, dim=1)
