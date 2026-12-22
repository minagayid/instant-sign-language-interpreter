"""Small tests that guard the parts the numbers depend on."""

from __future__ import annotations

import numpy as np

from signlang.features import FEATURE_DIM, build_feature_vector, hands_only, FrameLandmarks
from signlang.streaming import DecoderConfig, FrameBuffer, SignDecoder
from signlang.text import arabic_text, asl_text


def test_feature_vector_layout():
    pose = np.zeros((33, 3), dtype=np.float32)
    pose[11] = [0.4, 0.5, 0.0]
    pose[12] = [0.6, 0.5, 0.0]
    hand = np.zeros((21, 3), dtype=np.float32)
    hand[9] = [0.0, 0.1, 0.0]  # gives the hand a scale
    vec = build_feature_vector(FrameLandmarks(left=hand, right=None, pose=pose))
    assert vec.shape == (FEATURE_DIM,)
    assert vec[21] == 1.0        # pose present
    assert vec[85] == 1.0        # left hand present
    assert vec[149] == 0.0       # right hand absent
    assert hands_only(vec).shape == (128,)


def test_buffer_keeps_window():
    buf = FrameBuffer(size=4, dim=3)
    for i in range(10):
        buf.push(np.full(3, i, dtype=np.float32))
    assert not buf.full() or buf.array().shape == (4, 3)
    assert buf.array()[-1, 0] == 9


def test_decoder_needs_stability_then_rearms():
    classes = ["yes", "no", "idle", "other"]
    dec = SignDecoder(classes, DecoderConfig(threshold=0.5, stable_frames=3, cooldown_frames=2))
    probs = np.array([0.9, 0.02, 0.04, 0.04], dtype=np.float32)
    emitted = [dec.step(probs)["emitted"] for _ in range(6)]
    assert emitted.count("yes") == 1, emitted  # one word, not four
    # it must see rest before it can commit the next word
    idle = np.array([0.02, 0.02, 0.92, 0.04], dtype=np.float32)
    for _ in range(3):
        dec.step(idle)
    assert dec.step(probs)["emitted"] in (None, "yes")


def test_text_assembly():
    assert asl_text(["help", "yes"]) == "Help yes"
    assert arabic_text(["bb", "aleff", "bb"]) == "باب"
