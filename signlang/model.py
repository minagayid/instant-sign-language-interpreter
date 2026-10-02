from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def build_model(num_classes: int) -> nn.Module:
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def save_checkpoint(model: nn.Module, classes: Sequence[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": list(classes), "architecture": "mobilenet_v3_small"}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, list[str]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    classes = payload["classes"]
    model = build_model(len(classes))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, classes
