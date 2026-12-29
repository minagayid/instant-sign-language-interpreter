"""Contracts: the numbers on the README, and the shapes the server promises.

These are not coverage for its own sake. Each one guards a failure this repo has
already shipped or nearly shipped:

* a number on the README that disagreed with the measurement file next to it
  (78% top-3 on the page, 81% in docs/RESULTS.md, both called "the" result);
* a server response whose keys quietly changed, which no accuracy number would
  notice;
* a commit threshold that moved without anyone re-reading the tradeoff;
* an Arabic path that invented a letter out of nothing, which is how the
  one-letter collapse looked from outside.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


MP = ROOT / "models" / "mp"
needs_mediapipe_files = pytest.mark.skipif(
    not all((MP / name).exists() for name in ("hand_landmarker.task", "pose_landmarker_lite.task")),
    reason="MediaPipe task files missing; run scripts/download_models.py",
)


def _json(name: str) -> dict:
    return json.loads((DOCS / name).read_text())


def _pct(x: float) -> int:
    return round(100 * x)


# --------------------------------------------------------------------------
# The numbers on the page must come from the files that measured them
# --------------------------------------------------------------------------
def test_readme_word_numbers_match_the_metrics_file():
    words = _json("asl_words_metrics.json")
    readme = (ROOT / "README.md").read_text()

    m = re.search(r"ASL words: (\d+)% top-1, (\d+)% top-3 over (\d+) signs", readme)
    assert m, "README no longer states the word numbers in the form this test reads"
    top1, top3, signs = (int(g) for g in m.groups())
    assert signs == len(words["vocab"]), (signs, len(words["vocab"]))
    assert abs(top1 - _pct(words["top1"])) <= 1, (top1, _pct(words["top1"]))
    assert abs(top3 - _pct(words["top3"])) <= 1, (top3, _pct(words["top3"]))


def test_readme_end_to_end_numbers_match_the_live_evaluation():
    """Every end-to-end number on the page, read from the file that measured it.

    This used to match the prose word for word ("something appears on screen for
    N%"), so rewriting the paragraph for accuracy on 28 Dec left the guard failing
    against a page whose numbers were right. The numbers are what has to match, not
    the sentence that carries them.
    """
    live = _json("live_eval.json")
    readme = (ROOT / "README.md").read_text()

    m = re.search(r"(\d+) of (\d+) held-out vocabulary clips\s+showed a word or guess\s+\(([\d.]+)%\)", readme)
    assert m, "README no longer states end-to-end coverage"
    shown, clips, pct = int(m.group(1)), int(m.group(2)), float(m.group(3))
    assert clips == live["vocab_clips"], (clips, live["vocab_clips"])
    assert shown == round(live["coverage"] * clips), (shown, live["coverage"] * clips)
    assert abs(pct - _pct(live["coverage"])) <= 0.5, (pct, _pct(live["coverage"]))

    m = re.search(r"showed a plain committed word\s+\(([\d.]+)%\)", readme)
    assert m, "README no longer states the share stated plainly"
    assert abs(float(m.group(1)) - _pct(live["coverage_committed"])) <= 0.5, (
        m.group(1), _pct(live["coverage_committed"]))

    m = re.search(r"were right\s+\(([\d.]+)%\)", readme)
    assert m, "README no longer states how often a committed word is right"
    assert abs(float(m.group(1)) - _pct(live["accuracy_when_committed"])) <= 0.5, (
        m.group(1), _pct(live["accuracy_when_committed"]))

    m = re.search(r"Across all \d+ clips,\s+(\d+) were correct\s+\(([\d.]+)%\)", readme)
    assert m, "README no longer states overall accuracy"
    correct, pct = int(m.group(1)), float(m.group(2))
    assert correct == round(live["accuracy_overall"] * live["vocab_clips"]), (correct, live["accuracy_overall"])
    assert abs(pct - _pct(live["accuracy_overall"])) <= 0.5, (pct, _pct(live["accuracy_overall"]))

    m = re.search(r"([\d.]+)% produce a wrong\s+\*committed\* word", readme)
    assert m, "README no longer states the out-of-vocabulary wrong-commit rate"
    claimed = float(m.group(1))
    measured = 100 * live["oov_false_commit_only_rate"]
    assert abs(claimed - measured) <= 0.6, (claimed, measured)


def test_results_page_agrees_with_the_same_metrics_file():
    words = _json("asl_words_metrics.json")
    results = (DOCS / "RESULTS.md").read_text()

    m = re.search(r"Top-1 accuracy on held-out signers: (\d+)%", results)
    assert m, "RESULTS.md no longer states top-1"
    assert abs(int(m.group(1)) - _pct(words["top1"])) <= 1, (m.group(1), _pct(words["top1"]))

    m = re.search(r"Top-3 accuracy: (\d+)%", results)
    assert m, "RESULTS.md no longer states top-3"
    assert abs(int(m.group(1)) - _pct(words["top3"])) <= 1, (m.group(1), _pct(words["top3"]))

    m = re.search(r"- Signs: (\d+)", results)
    assert m and int(m.group(1)) == len(words["vocab"])


def test_readme_known_limits_match_the_per_sign_table():
    """The limits section names signs that score zero; that list has to be true."""
    words = _json("asl_words_metrics.json")
    readme = (ROOT / "README.md").read_text()

    m = re.search(r"Per-window accuracy is (\d+)%\s+top-1", readme)
    assert m, "README no longer states per-window accuracy in the form this test reads"
    assert abs(int(m.group(1)) - _pct(words["top1"])) <= 1

    m = re.search(r"((?:`[a-z]+`(?:, | and )?)+) scored zero on held-out\s+signers", readme)
    assert m, "README no longer names the signs that score zero"
    claimed_zero = set(re.findall(r"`([a-z]+)`", m.group(1)))
    measured_zero = {g for g, v in words["per_class"].items() if v["top1"] == 0.0}
    assert claimed_zero == measured_zero, (sorted(claimed_zero), sorted(measured_zero))


def test_readme_arabic_numbers_match_the_letter_metrics():
    """The Arabic paragraph had no guard at all: five numbers, checked here.

    The words path had one and the letters path did not, so a change to the letters
    metrics could have left the page claiming accuracy nobody measured.
    """
    data = _json("arsl_letters_metrics.json")
    results = data["results"]
    readme = (ROOT / "README.md").read_text()

    folds = [v["acc"] for name, v in results["leave_one_corpus_out"].items() if not name.startswith("neg_")]
    m = re.search(r"Arabic letters: (\d+)-(\d+)% over (\d+) letters", readme)
    assert m, "README no longer states the leave-one-corpus-out range"
    low, high, letters = (int(g) for g in m.groups())
    assert abs(low - round(100 * min(folds))) <= 1, (low, min(folds))
    assert abs(high - round(100 * max(folds))) <= 1, (high, max(folds))
    # The two abstain classes ship in the model's output layer and are not letters.
    letter_classes = [c for c in data["classes"] if c not in ("other", "idle")]
    assert letters == len(letter_classes), (letters, len(letter_classes))

    m = re.search(r"and (\d+)% when\s+trained on two corpora", readme)
    assert m, "README no longer states the cross-corpus accuracy"
    assert abs(int(m.group(1)) - _pct(results["cross_corpus"]["acc"])) <= 1, (m.group(1), results["cross_corpus"]["acc"])

    m = re.search(r"Same-corpus accuracy is\s+(\d+)%", readme)
    assert m, "README no longer states same-corpus accuracy"
    assert abs(int(m.group(1)) - _pct(results["in_corpus"]["acc"])) <= 1

    m = re.search(r"(\d+)% of held-out non-letters are rejected", readme)
    assert m, "README no longer states the non-letter rejection rate"
    assert abs(int(m.group(1)) - _pct(results["abstention"]["rejected"])) <= 1


def test_the_checkpoint_knows_the_vocabulary_the_metrics_claim():
    """A checkpoint swapped without its report would show up here."""
    import torch

    words = _json("asl_words_metrics.json")
    payload = torch.load(ROOT / "models" / "asl_words.pt", map_location="cpu", weights_only=False)
    assert list(payload["classes"])[: len(words["vocab"])] == list(words["vocab"])
    assert payload["meta"]["vocab"] == words["vocab"]


# --------------------------------------------------------------------------
# The threshold the docs talk about is the threshold the code commits at
# --------------------------------------------------------------------------
def test_shipped_commit_threshold_is_the_documented_one():
    from signlang.engine import Recognizer

    rec = Recognizer("asl", None, ["a"])
    assert rec.decoder.cfg.threshold == 0.90
    assert rec.decoder.cfg.guess_threshold == pytest.approx(0.30)


def test_threshold_boundary_commits_above_and_only_guesses_below():
    from signlang.streaming import DecoderConfig, SignDecoder

    classes = ["yes", "no", "idle", "other"]
    cfg = DecoderConfig(threshold=0.90, partial_threshold=0.90, guess_threshold=0.30,
                        stable_frames=3, cooldown_frames=2, ema=0.0, weak_frames=3,
                        min_window=1)

    def run(p_yes: float):
        dec = SignDecoder(classes, cfg)
        rest = (1.0 - p_yes) / 3.0
        probs = np.array([p_yes, rest, rest, rest], dtype=np.float32)
        for _ in range(6):
            dec.step(probs)
        dec.flush()
        return (dec.tiers[0] if dec.tiers else None), dec.words

    tier, words = run(0.93)
    assert (tier, words) == ("commit", ["yes"]), (tier, words)
    tier, words = run(0.85)
    assert (tier, words) == ("guess", ["yes"]), (tier, words)


# --------------------------------------------------------------------------
# Arabic must refuse to invent a letter
# --------------------------------------------------------------------------
def test_arabic_says_nothing_when_there_are_no_hands():
    from signlang.engine import Recognizer

    ckpt = ROOT / "models" / "arsl_letters.pt"
    if not ckpt.exists():
        pytest.skip("letter checkpoint not built")
    rec = Recognizer.from_checkpoint("arsl", ckpt)
    assert "other" in rec.classes and "idle" in rec.classes

    empty = np.zeros(156, dtype=np.float32)
    for _ in range(12):
        rec.push(empty)
    rec.decoder.flush()
    assert rec.decoder.words == [], rec.decoder.words
    assert rec.render() == ""


def test_arabic_does_not_collapse_onto_one_letter():
    """The bug that made every letter come out the same, caught at the model."""
    import torch

    from signlang.features import hands_only
    from signlang.letters import load_letters

    ckpt = ROOT / "models" / "arsl_letters.pt"
    if not ckpt.exists():
        pytest.skip("letter checkpoint not built")
    model, classes, _ = load_letters(ckpt)

    rng = np.random.default_rng(0)
    batch = []
    for _ in range(8):
        feat = np.zeros(156, dtype=np.float32)
        feat[22:85] = rng.normal(0, 0.4, 63).astype(np.float32)
        feat[85] = 1.0
        feat[86:149] = rng.normal(0, 0.4, 63).astype(np.float32)
        feat[149] = 1.0
        batch.append(hands_only(feat))
    with torch.no_grad():
        pred = model(torch.tensor(np.stack(batch))).argmax(1).tolist()
    assert len(set(pred)) > 1, f"every distinct hand shape got class {classes[pred[0]]}"


# --------------------------------------------------------------------------
# The server's request and response shapes
# --------------------------------------------------------------------------
@needs_mediapipe_files
def test_health_and_metrics_shapes():
    from fastapi.testclient import TestClient

    from server.app import app

    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert set(body["models"]) == {"asl", "arsl"}
    for lang, info in body["models"].items():
        assert info["classes"] > 1, lang
        assert info["checkpoint"].endswith(".pt"), lang

    r = client.get("/metrics")
    assert r.status_code == 200
    metrics = r.json()
    assert "asl" in metrics
    assert metrics["asl"]["top1"] == pytest.approx(_json("asl_words_metrics.json")["top1"])


@needs_mediapipe_files
def test_websocket_answers_a_frame_with_the_documented_fields():
    import cv2
    from fastapi.testclient import TestClient

    from server.app import app

    client = TestClient(app)
    frame = np.full((240, 320, 3), 40, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "set_language", "lang": "asl"})
        hello = ws.receive_json()
        assert hello["type"] == "language" and hello["ok"] is True and hello["lang"] == "asl"

        ws.send_bytes(buf.tobytes())
        out = ws.receive_json()

    assert out["type"] == "prediction"
    for key in ("lang", "label", "confidence", "status", "emitted", "tier", "text",
                "words", "latency_ms", "extract_ms", "infer_ms", "latency"):
        assert key in out, key
    assert out["lang"] == "asl"
    assert 0.0 <= out["confidence"] <= 1.0
    assert isinstance(out["words"], list)
    assert isinstance(out["text"], str)
    for word in out["words"]:
        assert set(word) == {"word", "tier", "doubt", "confidence"}
        assert word["tier"] in ("commit", "guess")
