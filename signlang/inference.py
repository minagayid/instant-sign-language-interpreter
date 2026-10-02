from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .model import load_checkpoint


class PredictionSmoother:
    def __init__(self, window: int = 5):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.values: deque[str] = deque(maxlen=window)

    def update(self, label: str) -> str:
        self.values.append(label)
        counts = {item: self.values.count(item) for item in set(self.values)}
        return max(counts, key=counts.get)


class SignPredictor:
    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        self.device = device
        self.model, self.classes = load_checkpoint(checkpoint, device)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict[str, Any]:
        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        confidence, index = probabilities.max(dim=0)
        return {"label": self.classes[index.item()], "confidence": float(confidence.item())}


def image_from_bytes(content: bytes) -> Image.Image:
    from io import BytesIO
    return Image.open(BytesIO(content)).convert("RGB")
