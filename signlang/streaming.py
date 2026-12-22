"""Turn a stream of per-frame class probabilities into a readable text stream.

The decoder is deliberately conservative: a sign is only committed to the
transcript when the model has been stable on it for several consecutive frames
and its confidence clears a threshold. Everything else is either held back or
reported as "uncertain", which is what a second person reading the caption
needs in order to trust it.
"""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field


@dataclass
class FrameBuffer:
    """Fixed-length window of recent feature frames."""

    size: int = 32
    dim: int = 156
    frames: collections.deque = field(default_factory=collections.deque)

    def push(self, vec) -> None:
        self.frames.append(vec)
        while len(self.frames) > self.size:
            self.frames.popleft()

    def full(self) -> bool:
        return len(self.frames) == self.size

    def array(self):
        import numpy as np

        if not self.frames:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack(self.frames).astype(np.float32)


@dataclass
class DecoderConfig:
    threshold: float = 0.55
    # Early decisions are allowed on a partly filled window, but only at higher
    # confidence: a short window is easier to fool.
    partial_threshold: float = 0.70
    min_window: int = 20
    stable_frames: int = 6
    cooldown_frames: int = 10
    idle_labels: tuple[str, ...] = ("idle",)
    other_labels: tuple[str, ...] = ("other",)


class SignDecoder:
    """Stability-gated decoder with explicit uncertain / out-of-vocabulary states."""

    def __init__(self, classes: list[str], config: DecoderConfig | None = None):
        self.classes = list(classes)
        self.cfg = config or DecoderConfig()
        self.reset()

    def reset(self) -> None:
        self._last = None
        self._streak = 0
        self._cooldown = 0
        self._armed = True
        self._release = 0
        self.words: list[str] = []
        self.last_emitted: str | None = None

    def step(self, probs) -> dict:
        """Feed one frame's probability vector; returns the decoder state."""
        import numpy as np

        probs = np.asarray(probs, dtype=np.float32).reshape(-1)
        idx = int(probs.argmax())
        label = self.classes[idx]
        conf = float(probs[idx])

        if self._cooldown > 0:
            self._cooldown -= 1

        if label == self._last:
            self._streak += 1
        else:
            self._last, self._streak = label, 1

        emitted = None
        status = "listening"
        if label in self.cfg.other_labels:
            status = "out_of_vocabulary"
        elif label in self.cfg.idle_labels or conf < self.cfg.threshold:
            status = "uncertain" if conf < self.cfg.threshold else "idle"

        # Re-arming rule: after a word is committed, the signer has to come back
        # to rest (idle / uncertain / out of vocabulary) before another word can
        # be committed. Without this, one sign fires two or three times as the
        # window slides through it.
        if status in ("idle", "uncertain", "out_of_vocabulary"):
            self._release += 1
            if self._release >= max(3, self.cfg.stable_frames // 2):
                self._armed = True
        else:
            self._release = 0

        if (
            status == "listening"
            and self._streak >= self.cfg.stable_frames
            and self._cooldown == 0
            and self._armed
        ):
            if not self.words or self.words[-1] != label:
                self.words.append(label)
                emitted = label
                self.last_emitted = label
            self._cooldown = self.cfg.cooldown_frames
            self._armed = False
            self._release = 0
            status = "committed"

        return dict(
            label=label,
            confidence=conf,
            status=status,
            emitted=emitted,
            text=" ".join(self.words),
        )


class LatencyMeter:
    """Rolling latency statistics for the live loop."""

    def __init__(self, window: int = 60):
        self.samples: collections.deque = collections.deque(maxlen=window)

    def add(self, seconds: float) -> None:
        self.samples.append(seconds)

    def stats(self) -> dict:
        if not self.samples:
            return {}
        vals = sorted(self.samples)
        n = len(vals)
        return dict(
            n=n,
            mean_ms=round(1000 * sum(vals) / n, 1),
            p50_ms=round(1000 * vals[n // 2], 1),
            p95_ms=round(1000 * vals[min(n - 1, int(0.95 * n))], 1),
            max_ms=round(1000 * vals[-1], 1),
            fps=round(1.0 / (sum(vals) / n), 1) if sum(vals) > 0 else None,
        )
