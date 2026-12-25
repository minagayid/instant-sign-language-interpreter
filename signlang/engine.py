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
from .text import render_stream

WINDOW = 32  # frames of context for the word model (~2.1 s at 15 fps)


class Recognizer:
    def __init__(self, lang: str, model, classes: list[str], meta: dict | None = None):
        self.lang = lang
        self.static = lang == "arsl"
        self.model = model
        self.classes = list(classes)
        self.meta = meta or {}
        self.motion_window = True
        self.motion_keep = 24
        self.window = 1 if self.static else WINDOW
        self.buffer = FrameBuffer(size=self.window, dim=HAND_DIM if self.static else FEATURE_DIM)
        self.decoder = SignDecoder(
            self.classes,
            thresholds=self.meta.get("class_thresholds") or None,
            config=DecoderConfig(
                # ASL commit threshold chosen by scripts/commit_tradeoff.py: the
                # point where a wrong committed word (6.8% of signs, 7-13% of
                # unknown signs) is far rarer than a missed sign (34%).
                # ASL: 0.90, chosen from the policy table in
                # docs/abstention_policy.json - at 0.75, 5.4% of unknown signs
                # were stated as fact; at 0.90, 0.6%, and 93% of the words it
                # does state are right. Arabic keeps its own numbers.
                threshold=0.55 if self.static else 0.90,
                partial_threshold=0.70 if self.static else 0.90,
                min_window=1 if self.static else 16,
                stable_frames=6 if self.static else 5,
                cooldown_frames=8 if self.static else 8,
                guess_threshold=0.30,
                weak_frames=10,
                min_segment_frames=6,
            ),
        )

    @classmethod
    def from_checkpoint(cls, lang: str, path: str | Path) -> "Recognizer":
        if lang == "arsl":
            model, classes, meta = load_letters(path)
        else:
            model, classes, meta = load_checkpoint(path)
        return cls(lang, model, classes, meta)

    @staticmethod
    def _most_active(window: np.ndarray, keep: int = 24) -> np.ndarray:
        """Pick the busiest sub-window.

        Training clips are cropped to the sign, but a live buffer is a fixed
        window that drifts in and out of the sign: the same model sees far more
        rest frames than it ever saw in training and loses confidence. Choosing
        the busiest `keep` frames puts it back on the distribution it was
        trained on, without touching the commit threshold.
        """
        if len(window) <= keep:
            return window
        coords = list(range(0, 21)) + list(range(22, 85)) + list(range(86, 149)) + list(range(150, 156))
        energy = np.abs(np.diff(window[:, coords], axis=0)).sum(axis=1)
        best, best_score = 0, -1.0
        for start in range(0, len(window) - keep + 1):
            score = float(energy[start : start + keep - 1].sum())
            if score > best_score:
                best, best_score = start, score
        return window[best : best + keep]

    def reset(self) -> None:
        self.decoder.reset()
        self.buffer = FrameBuffer(size=self.window, dim=self.buffer.dim)

    def push(self, feature: np.ndarray) -> dict:
        import torch

        vec = hands_only(feature) if self.static else feature
        self.buffer.push(vec)
        if len(self.buffer.frames) < self.decoder.cfg.min_window:
            return dict(status="warming_up", label="", confidence=0.0, text=self.render(), emitted=None)
        window = self.buffer.array()
        if not self.static and self.motion_window and len(window) == self.window:
            window = self._most_active(window, keep=self.motion_keep)
        if self.static:
            # the letter model takes a single frame as (batch, features); feeding
            # it (batch, 1, features) made softmax run over the wrong axis and
            # every prediction collapsed onto one class
            x = torch.tensor(window[-1:])
        else:
            x = torch.tensor(window[None, :, :])
        with torch.no_grad():
            probs = self.model(x).softmax(-1)[0].numpy()
        # A partly filled window is easier to fool, so it keeps the higher bar;
        # the class-specific threshold is applied inside the decoder.
        self.decoder.partial = not self.buffer.full()
        out = self.decoder.step(probs)
        out["text"] = self.render()
        return out

    def render(self) -> str:
        return render_stream(self.decoder.words, self.decoder.tiers, self.decoder.confidences, self.lang)
