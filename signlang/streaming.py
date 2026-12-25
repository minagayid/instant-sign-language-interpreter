"""Turn a stream of per-frame class probabilities into a readable text stream.

Two things matter for a reader on the other end of a video call: the text has to
appear, and the reader has to know which words are solid and which are guesses.

So the decoder has two tiers:

* **committed** - the model has been stable on the sign for several frames in a
  row at high confidence, and the signer has come back to rest since the last
  word. These are printed as normal words.
* **guessed** - the signer signed something and then stopped, the model never
  cleared the commit bar, but it did agree on one sign across the whole segment.
  These are printed as "(maybe: word)" so the reader can see it is a guess.

Silence is reserved for the case where there is really nothing to say.
"""

from __future__ import annotations

import collections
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
    threshold: float = 0.50
    # Early decisions are allowed on a partly filled window, but only at higher
    # confidence: a short window is easier to fool.
    partial_threshold: float = 0.65
    min_window: int = 16
    stable_frames: int = 5
    cooldown_frames: int = 8
    # Exponential smoothing of the probability stream; cuts single-frame flicker
    # without adding latency the reader would notice.
    ema: float = 0.55
    # End-of-segment best effort: emit a marked guess rather than nothing.
    guess_threshold: float = 0.25
    min_segment_frames: int = 6
    weak_frames: int = 8
    rest_frames: int = 3
    idle_labels: tuple[str, ...] = ("idle",)
    other_labels: tuple[str, ...] = ("other",)


class SignDecoder:
    """Stability-gated decoder with committed words, marked guesses and abstention."""

    def __init__(self, classes: list[str], config: DecoderConfig | None = None,
                 thresholds: dict[str, float] | None = None):
        self.classes = list(classes)
        self.cfg = config or DecoderConfig()
        # Per-class commit thresholds. A single number cannot be right for a
        # vocabulary where one sign is easy and another is one of five similar
        # hand shapes: the easy sign is committed too late, the hard one too
        # early. Classes missing from this map fall back to cfg.threshold.
        self.thresholds = dict(thresholds or {})
        # True while the window is still filling; the partial (higher) bar applies.
        self.partial = False
        self.reset()

    def reset(self) -> None:
        self._last = None
        self._streak = 0
        self._cooldown = 0
        self._armed = True
        self._release = 0
        self._ema = None
        self._seg: list = []
        self._idle_run = 0
        self._weak_run = 0
        self._segment_has_word = False
        self.words: list[str] = []
        self.tiers: list[str] = []  # "commit" or "guess", parallel to words
        self.confidences: list[float] = []  # confidence at the moment the word was written
        self.last_emitted: str | None = None

    # -- internals ---------------------------------------------------------
    def _append(self, label: str, tier: str, confidence: float = 0.0) -> None:
        self.words.append(label)
        self.tiers.append(tier)
        self.confidences.append(float(confidence))
        self.last_emitted = label
        self._segment_has_word = True

    def threshold_for(self, label: str) -> float:
        """Commit bar for one class, with the partial-window floor on top."""
        thr = float(self.thresholds.get(label, self.cfg.threshold))
        if self.partial:
            thr = max(thr, float(self.cfg.partial_threshold))
        return thr

    def _vocab_mean(self):
        """Mean smoothed probability over the current segment, with its argmax."""
        import numpy as np

        if not self._seg:
            return None, 0.0
        mean = np.mean(np.stack(self._seg), axis=0)
        idx = int(mean.argmax())
        label = self.classes[idx]
        if label in self.cfg.idle_labels or label in self.cfg.other_labels:
            return None, 0.0
        return label, float(mean[idx])

    # -- main step ---------------------------------------------------------
    def flush(self) -> str | None:
        """End of stream: emit a marked guess for a segment that never resolved."""
        if self._segment_has_word:
            return None
        guess, gconf = self._vocab_mean()
        if guess and gconf >= self.cfg.guess_threshold:
            self._append(guess, "guess", gconf)
            return guess
        return None

    def step(self, probs) -> dict:
        """Feed one frame's probability vector; returns the decoder state."""
        import numpy as np

        probs = np.asarray(probs, dtype=np.float32).reshape(-1)
        if self._ema is None:
            self._ema = probs.copy()
        else:
            a = self.cfg.ema
            self._ema = a * self._ema + (1.0 - a) * probs
        smooth = self._ema

        idx = int(smooth.argmax())
        label = self.classes[idx]
        conf = float(smooth[idx])

        if self._cooldown > 0:
            self._cooldown -= 1

        if label == self._last:
            self._streak += 1
        else:
            self._last, self._streak = label, 1

        threshold = self.threshold_for(label)
        status = "listening"
        if label in self.cfg.other_labels:
            status = "out_of_vocabulary"
        elif label in self.cfg.idle_labels:
            status = "idle"
        elif conf < threshold:
            status = "uncertain"

        # Two different ideas of "rest":
        #  * re-arming only needs the model to stop asserting a sign, so any
        #    non-signing state counts;
        #  * a segment ends when the signer actually drops out of the sign
        #    (hands down / out of frame), which is where a guess is judged.
        rest_for_rearm = status in ("idle", "uncertain", "out_of_vocabulary")
        segment_end = status == "idle"

        if rest_for_rearm:
            self._release += 1
            if self._release >= self.cfg.rest_frames:
                self._armed = True
        else:
            self._release = 0

        if segment_end:
            self._idle_run += 1
            if (
                self._idle_run == self.cfg.rest_frames
                and not self._segment_has_word
                and len(self._seg) >= self.cfg.min_segment_frames
            ):
                guess, gconf = self._vocab_mean()
                if guess and gconf >= self.cfg.guess_threshold:
                    self._append(guess, "guess", gconf)
                    status = "guessed"
                    self._cooldown = self.cfg.cooldown_frames
            if self._idle_run >= self.cfg.rest_frames:
                self._seg = []
                self._segment_has_word = False
        else:
            self._idle_run = 0
            self._seg.append(smooth)

        # Weak-but-sustained: the model keeps choosing the same sign at a
        # confidence too low to commit, for long enough that it is worth showing
        # as a marked guess rather than dropping it.
        if status == "uncertain" and conf >= self.cfg.guess_threshold:
            self._weak_run += 1
        else:
            self._weak_run = 0

        if (
            self._weak_run >= self.cfg.weak_frames
            and self._armed
            and self._cooldown == 0
            and not self._segment_has_word
        ):
            guess, gconf = self._vocab_mean()
            if guess and gconf >= self.cfg.guess_threshold:
                self._append(guess, "guess")
                status = "guessed"
                self._cooldown = self.cfg.cooldown_frames
                self._armed = False
                self._weak_run = 0

        if (
            status == "listening"
            and self._streak >= self.cfg.stable_frames
            and self._cooldown == 0
            and self._armed
        ):
            if not self.words or self.words[-1] != label:
                self._append(label, "commit", conf)
            self._cooldown = self.cfg.cooldown_frames
            self._armed = False
            self._release = 0
            status = "committed"

        return dict(
            label=label,
            confidence=conf,
            status=status,
            emitted=self.last_emitted if status in ("committed", "guessed") else None,
            tier=self.tiers[-1] if self.tiers else None,
            text=" ".join(self.words),
            words=list(self.words),
            tiers=list(self.tiers),
            confidences=list(self.confidences),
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
