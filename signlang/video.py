from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

VIDEO_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def sample_video(path: str | Path, num_frames: int = 16, start: int = 0, end: int = -1) -> torch.Tensor:
    """Uniformly sample RGB frames. Returned shape is [T,C,H,W]."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        capture.release(); raise ValueError("Video has no readable frames")
    last = total - 1 if end < 0 else min(end, total - 1)
    first = max(0, min(start, last))
    indices = np.linspace(first, last, num_frames).round().astype(int)
    frames: list[torch.Tensor] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            frames.append(VIDEO_TRANSFORM(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
    capture.release()
    if not frames:
        raise ValueError("Could not decode any video frames")
    while len(frames) < num_frames:
        frames.append(frames[-1].clone())
    return torch.stack(frames[:num_frames])
