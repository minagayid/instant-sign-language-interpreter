"""Small tests that guard the parts the numbers depend on."""

from __future__ import annotations

import numpy as np

from signlang.features import FEATURE_DIM, build_feature_vector, hands_only, FrameLandmarks
from signlang.streaming import DecoderConfig, FrameBuffer, SignDecoder
from signlang.text import arabic_text, asl_text, render_stream, render_words, word_view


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
    dec = SignDecoder(classes, DecoderConfig(threshold=0.5, stable_frames=3, cooldown_frames=2,
                                             ema=0.0))
    probs = np.array([0.9, 0.02, 0.04, 0.04], dtype=np.float32)
    statuses = [dec.step(probs)["status"] for _ in range(6)]
    assert statuses.count("committed") == 1, statuses  # one word, not four
    # it must see rest before it can commit the next word
    idle = np.array([0.02, 0.02, 0.92, 0.04], dtype=np.float32)
    for _ in range(4):
        dec.step(idle)
    assert dec.words == ["yes"]
    assert dec.tiers == ["commit"]


def test_weak_sign_becomes_a_marked_guess_not_silence():
    classes = ["yes", "no", "idle", "other"]
    dec = SignDecoder(classes, DecoderConfig(threshold=0.6, guess_threshold=0.3, weak_frames=3,
                                             stable_frames=4, ema=0.0))
    weak = np.array([0.45, 0.3, 0.2, 0.05], dtype=np.float32)
    for _ in range(6):
        dec.step(weak)
    assert dec.words == ["yes"], dec.words
    assert dec.tiers == ["guess"], dec.tiers


def test_low_confidence_commit_is_rendered_as_doubt():
    # a word that cleared the commit bar at 55% must not look like a statement
    assert render_stream(["walk"], ["commit"], [0.55]) == "(maybe: walk)"
    assert render_stream(["water"], ["commit"], [0.94]) == "Water"
    assert render_stream(["water", "walk"], ["commit", "commit"], [0.9, 0.55]) == "Water (maybe: walk)"
    assert render_words(["a", "b"], ["commit", "guess"], [0.9, 0.0]) == [("a", False), ("b", True)]


def test_displayed_confidence_is_the_recorded_one():
    # one value per word: the number shown is the number that decided the render
    view = word_view(["work", "water"], ["commit", "commit"], [0.62, 0.94])
    assert view[0] == {"word": "work", "tier": "commit", "doubt": True, "confidence": 0.62}
    assert view[1]["doubt"] is False and view[1]["confidence"] == 0.94
    # a later, higher frame confidence cannot change how a written word is shown
    assert render_stream(["work"], ["commit"], [0.62]) == "(maybe: work)"


def test_static_engine_matches_the_model_it_wraps():
    """A letter prediction must equal the classifier's own top class.

    This is the bug that made every Arabic prediction collapse onto one letter:
    the frame was fed as (1, 1, 128) and softmax ran over the wrong axis.
    """
    import pytest
    import torch
    from pathlib import Path
    from signlang.engine import Recognizer
    from signlang.features import hands_only

    ckpt = Path("models/arsl_letters.pt")
    if not ckpt.exists():
        pytest.skip("letter checkpoint not built")
    rec = Recognizer.from_checkpoint("arsl", ckpt)
    feat = np.zeros(156, dtype=np.float32)
    feat[22:85] = np.linspace(-0.5, 0.5, 63)
    feat[85] = 1.0
    out = rec.push(feat)
    with torch.no_grad():
        raw = rec.model(torch.tensor(hands_only(feat)[None])).softmax(-1)[0].numpy()
    assert out["label"] == rec.classes[int(raw.argmax())]


def test_text_assembly():
    assert asl_text(["help", "yes"]) == "Help yes"
    assert arabic_text(["bb", "aleff", "bb"]) == "باب"
    assert render_stream(["help", "water"], ["commit", "guess"]) == "Help (maybe: water)"
