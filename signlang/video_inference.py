from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
import torch

from .continuous import collapse_glosses, glosses_to_text
from .temporal import load_temporal_checkpoint
from .video import sample_video


class VideoPredictor:
    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        self.device = device
        self.model, self.classes = load_temporal_checkpoint(str(checkpoint), device)
        self.frames = self.model.frames

    @torch.inference_mode()
    def predict_clip(self, clip: torch.Tensor) -> dict[str, Any]:
        probabilities = torch.softmax(self.model(clip.unsqueeze(0).to(self.device)), dim=1)[0]
        confidence, index = probabilities.max(0)
        return {"label": self.classes[index.item()], "confidence": float(confidence.item())}

    def predict_file(self, path: str | Path) -> dict[str, Any]:
        return self.predict_clip(sample_video(path, self.frames))

    def translate_file(self, path: str | Path, stride: int | None = None) -> dict[str, Any]:
        path = str(path); stride = stride or max(1, self.frames // 2)
        capture = cv2.VideoCapture(path); total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)); capture.release()
        if total <= 0: raise ValueError("Video has no readable frames")
        results = []
        starts = list(range(0, max(1, total - self.frames + 1), stride))
        if not starts or starts[-1] + self.frames < total: starts.append(max(0, total - self.frames))
        for start in starts:
            results.append(self.predict_clip(sample_video(path, self.frames, start, min(total - 1, start + self.frames - 1))))
        glosses = collapse_glosses(results)
        return {"glosses": glosses, "text": glosses_to_text(glosses), "windows": len(results)}


def temporary_upload(content: bytes, suffix: str = ".mp4") -> str:
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    handle.write(content); handle.close(); return handle.name


def get_video_predictor() -> VideoPredictor | None:
    checkpoint = Path(os.getenv("VIDEO_MODEL", "artifacts/wlasl_transformer.pt"))
    return VideoPredictor(checkpoint, os.getenv("TORCH_DEVICE", "cpu")) if checkpoint.exists() else None
