"""One recogniser, used by the server, the offline evaluator and the benchmark.

Keeping this in one place is what makes the reported numbers mean something:
the thing measured on held-out signers is byte-for-byte the thing that runs on
the webcam.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import FEATURE_DIM, hands_only
from .letters import HAND_DIM, load_letters
from .model import load_checkpoint
from .streaming import DecoderConfig, FrameBuffer, SignDecoder
from .text import arabic_text, asl_text

WINDOW = 32  # frames of context for the word model (~2.1 s at 15 fps)


class Recognizer:
    def __init__(self, lang: str, model, classes: list[str], meta: dict | None = None):
        self.lang = lang
        self.static = lang == "arsl"
        self.model = model
        self.classes = list(classes)
        self.meta = meta or {}
        self.window = 1 if self.static else WINDOW
        self.buffer = FrameBuffer(size=self.window, dim=HAND_DIM if self.static else FEATURE_DIM)
        self.decoder = SignDecoder(
            self.classes,
            DecoderConfig(
                threshold=0.60 if self.static else 0.55,
                partial_threshold=0.75 if self.static else 0.70,
                min_window=1 if self.static else 20,
                stable_frames=8 if self.static else 6,
                cooldown_frames=10 if self.static else 12,
            ),
        )

    @classmethod
    def from_checkpoint(cls, lang: str, path: str | Path) -> "Recognizer":
        if lang == "arsl":
            model, classes, meta = load_letters(path)
        else:
            model, classes, meta = load_checkpoint(path)
        return cls(lang, model, classes, meta)

    def reset(self) -> None:
        self.decoder.reset()
        self.buffer = FrameBuffer(size=self.window, dim=self.buffer.dim)

    def push(self, feature: np.ndarray) -> dict:
        import torch

        vec = hands_only(feature) if self.static else feature
        self.buffer.push(vec)
        if len(self.buffer.frames) < self.decoder.cfg.min_window:
            return dict(status="warming_up", label="", confidence=0.0, text=self.render(), emitted=None)
        x = torch.tensor(self.buffer.array()[None, :, :])
        with torch.no_grad():
            probs = self.model(x).softmax(1)[0].numpy()
        self.decoder.cfg.threshold = (
            self.decoder.cfg.threshold if self.buffer.full() else self.decoder.cfg.partial_threshold
        )
        out = self.decoder.step(probs)
        out["text"] = self.render()
        return out

    def render(self) -> str:
        return arabic_text(self.decoder.words) if self.static else asl_text(self.decoder.words)
