"""System-level accuracy: what a reader actually gets, not per-window accuracy.

Every held-out clip is replayed through the same path the live server uses
(frame -> landmarks -> window -> decoder). A clip counts as correct only if the
first word the decoder commits is the clip's real gloss. Clips outside the
vocabulary must stay silent (no committed word). Time to first commit is the
delay a reader experiences after the sign ends.

    python scripts/eval_live.py --features /path/features/asl --out docs/live_eval.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signlang.engine import Recognizer  # noqa: E402


def run(feats, rec: Recognizer):
    first_commit_frame = None
    for i, f in enumerate(feats):
        out = rec.push(f)
        if out.get("emitted") and first_commit_frame is None:
            first_commit_frame = i
    rec.decoder.flush()
    return list(rec.decoder.words), list(rec.decoder.tiers), first_commit_frame


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--ckpt", default="models/asl_words.pt")
    ap.add_argument("--out", default="docs/live_eval.json")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the commit threshold for every class (policy comparison)")
    args = ap.parse_args()

    rec = Recognizer.from_checkpoint("asl", ROOT / args.ckpt)
    if args.threshold is not None:
        # Comparing policies: one global number, no per-class overrides.
        rec.decoder.cfg.threshold = args.threshold
        rec.decoder.cfg.partial_threshold = args.threshold
        rec.decoder.thresholds = {}
    index = json.load(open(os.path.join(args.features, "index.json")))
    held = set(json.loads(open(ROOT / "docs/asl_words_metrics.json").read())["held_out_signers"])

    known = set(rec.classes)
    rows = []
    skipped_unknown = 0
    for vid, meta in index.items():
        if meta.get("signer") not in held:
            continue
        # A clip of a sign this checkpoint does not know is not a miss; it is a
        # different question. The feature directory outlives individual checkpoints.
        if meta["kind"] == "vocab" and meta["gloss"] not in known:
            skipped_unknown += 1
            continue
        path = os.path.join(args.features, f"{vid}.npy")
        if not os.path.exists(path):
            continue
        feats = np.load(path)
        if feats.shape[0] < rec.decoder.cfg.min_window:
            continue
        rec.reset()
        words, tiers, commit_at = run(feats, rec)
        fps = meta.get("feat_fps") or 15.0
        rows.append(dict(vid=vid, gloss=meta["gloss"], kind=meta["kind"], words=words, tiers=tiers,
                         first=words[0] if words else None,
                         first_tier=tiers[0] if tiers else None, commit_at=commit_at,
                         commit_delay_s=None if commit_at is None else round(max(0, commit_at - 32) / fps, 2),
                         duration_s=round(feats.shape[0] / fps, 2)))

    vocab = [r for r in rows if r["kind"] == "vocab"]
    other = [r for r in rows if r["kind"] != "vocab"]
    spoken = [r for r in vocab if r["first"]]
    committed = [r for r in spoken if r["first_tier"] == "commit"]
    guessed = [r for r in spoken if r["first_tier"] == "guess"]
    correct = [r for r in spoken if r["first"] == r["gloss"]]
    correct_committed = [r for r in committed if r["first"] == r["gloss"]]
    correct_guessed = [r for r in guessed if r["first"] == r["gloss"]]
    delays = [r["commit_delay_s"] for r in committed if r["commit_delay_s"] is not None]
    per_gloss = collections.defaultdict(lambda: [0, 0])
    for r in vocab:
        per_gloss[r["gloss"]][1] += 1
        if r["first"] == r["gloss"]:
            per_gloss[r["gloss"]][0] += 1
    summary = dict(
        held_out_signers=sorted(held),
        vocab_clips=len(vocab),
        coverage=round(len(spoken) / max(1, len(vocab)), 3),
        coverage_committed=round(len(committed) / max(1, len(vocab)), 3),
        committed_clips=len(committed),
        guessed_clips=len(guessed),
        accuracy_when_committed=round(len(correct_committed) / max(1, len(committed)), 3),
        accuracy_when_guessed=round(len(correct_guessed) / max(1, len(guessed)), 3),
        accuracy_overall=round(len(correct) / max(1, len(vocab)), 3),
        accuracy_overall_committed_only=round(len(correct_committed) / max(1, len(vocab)), 3),
        median_commit_delay_s=round(float(np.median(delays)), 2) if delays else None,
        p95_commit_delay_s=round(float(np.percentile(delays, 95)), 2) if delays else None,
        oov_clips=len(other),
        oov_false_commit_rate=round(sum(1 for r in other if r["first"]) / max(1, len(other)), 3),
        oov_false_commit_only_rate=round(
            sum(1 for r in other if r["first_tier"] == "commit") / max(1, len(other)), 3
        ),
        per_gloss={g: dict(correct=v[0], n=v[1]) for g, v in sorted(per_gloss.items())},
        clips=rows,
    )
    summary["skipped_unknown_signs"] = skipped_unknown
    print(json.dumps({k: v for k, v in summary.items() if k not in ("clips", "per_gloss")}, indent=1))
    json.dump(summary, open(ROOT / args.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
