"""Static letter classifier used for Arabic fingerspelling."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

HAND_DIM = 128  # two hands x (21 landmarks x 3 + presence flag)


class LetterMLP(nn.Module):
    def __init__(self, num_classes: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(HAND_DIM),
            nn.Linear(HAND_DIM, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def load_letters(path: str | Path, device: str = "cpu"):
    payload = torch.load(path, map_location=device, weights_only=False)
    classes = payload["classes"]
    model = LetterMLP(len(classes))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, classes, payload.get("meta", {})
