"""Measure the Arabic letters through the live path, not just the classifier.

Feeds real landmark samples through the same Recognizer the page uses (static
frames, stability gate, decoder), so a wiring bug between the model and the
stream cannot hide behind a good classifier number.

    python scripts/eval_live_arabic.py --parquet /path/ar_landmarks.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signlang.engine import Recognizer  # noqa: E402
from signlang.features import _norm_hand  # noqa: E402
from signlang.text import ARABIC_ALIASES  # noqa: E402

FRAMES_PER_SAMPLE = 12  # a held letter, at 15 fps


def to_feature(landmarks, handedness) -> np.ndarray:
    vec = np.zeros(156, dtype=np.float32)
    hands = np.asarray(landmarks, dtype=np.float32).reshape(-1, 21, 3)
    labels = list(handedness)
    used = set()
    for i in range(hands.shape[0]):
        side = "left" if (i < len(labels) and str(labels[i]).lower().startswith("l")) else "right"
        if side in used:
            continue
        used.add(side)
        block = 22 if side == "left" else 86
        vec[block : block + 63] = _norm_hand(hands[i]).reshape(-1)
        vec[block + 63] = 1.0
    return vec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--sources", default="arasl,aasl", help="corpora to sample from")
    ap.add_argument("--samples", type=int, default=1500)
    ap.add_argument("--asl-features", default="", help="ASL features used as 'not a letter' clips")
    ap.add_argument("--out", default="docs/arsl_live_eval.json")
    args = ap.parse_args()

    import duckdb

    srcs = [s.strip() for s in args.sources.split(",") if s.strip()]
    con = duckdb.connect()
    df = con.execute(
        "SELECT label, source, landmarks, handedness FROM read_parquet(?) "
        f"WHERE ok AND source IN ({','.join('?' * len(srcs))}) "
        f"USING SAMPLE {int(args.samples)} ROWS (reservoir, 42)",
        [args.parquet, *srcs],
    ).df()

    rec = Recognizer.from_checkpoint("arsl", ROOT / "models" / "arsl_letters.pt")
    total = committed = correct = 0
    delays = []
    per_letter = {}
    for _, row in df.iterrows():
        truth = ARABIC_ALIASES.get(str(row["label"]).lower())
        if truth is None:
            continue
        feat = to_feature(row["landmarks"], row["handedness"])
        rec.reset()
        first = None
        for i in range(FRAMES_PER_SAMPLE):
            out = rec.push(feat)
            if out.get("emitted") and first is None:
                first = i
        rec.decoder.flush()
        total += 1
        bucket = per_letter.setdefault(truth, [0, 0])
        bucket[1] += 1
        if rec.decoder.words:
            committed += 1
            hit = rec.decoder.words[0] == truth
            correct += int(hit)
            bucket[0] += int(hit)
            if first is not None:
                delays.append(first / 15.0)

    # "not a letter" through the same live path: ASL hand shapes must stay silent
    rejection = None
    if args.asl_features:
        files = sorted(Path(args.asl_features).glob("*.npy"))[:120]
        tested = silent = 0
        for f in files:
            arr = np.load(f)
            if arr.ndim != 2 or arr.shape[1] < 156 or arr.shape[0] < FRAMES_PER_SAMPLE:
                continue
            rec.reset()
            for i in range(FRAMES_PER_SAMPLE):
                rec.push(arr[i][:156])
            rec.decoder.flush()
            tested += 1
            silent += int(not rec.decoder.words)
        rejection = dict(clips=tested, silent=silent,
                         silence_rate=round(silent / max(1, tested), 3))
        print(f"not-a-letter clips through the live path: {rejection}")

    summary = dict(
        samples=total,
        sources=srcs,
        committed=committed,
        coverage=round(committed / max(1, total), 3),
        correct=correct,
        accuracy_when_committed=round(correct / max(1, committed), 3),
        accuracy_overall=round(correct / max(1, total), 3),
        median_commit_delay_s=round(float(np.median(delays)), 2) if delays else None,
        per_letter={k: dict(correct=v[0], n=v[1]) for k, v in sorted(per_letter.items())},
        not_a_letter=rejection,
        note=(
            "These corpora are inside the shipped model's training data, so this is an "
            "in-domain number. Unseen-corpus performance is the leave-one-corpus-out range "
            "in docs/arsl_letters_metrics.json."
        ),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "per_letter"}, indent=1))
    (ROOT / args.out).write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
