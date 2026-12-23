"""Choose the commit threshold by the two rates that matter, not by accuracy.

For a live interpreter the two failures are different in kind:
  * a wrong committed word - the reader is told something false, confidently;
  * a missed sign - nothing appears, and the reader knows nothing appeared.

This sweeps the commit threshold and reports both, on held-out signers, so the
threshold is chosen where a false claim is rarer than a silence.

    python scripts/commit_tradeoff.py --features /path/features/asl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signlang.engine import Recognizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--thresholds", default="0.45,0.50,0.55,0.60,0.65,0.70,0.75")
    ap.add_argument("--out", default="docs/commit_tradeoff.json")
    args = ap.parse_args()

    index = json.load(open(os.path.join(args.features, "index.json")))
    held = set(json.loads((ROOT / "docs/asl_words_metrics.json").read_text())["held_out_signers"])
    rec = Recognizer.from_checkpoint("asl", ROOT / "models" / "asl_words.pt")

    clips = {}
    for vid, meta in index.items():
        if meta.get("signer") not in held:
            continue
        path = os.path.join(args.features, f"{vid}.npy")
        if os.path.exists(path):
            arr = np.load(path)
            if arr.shape[0] >= rec.decoder.cfg.min_window:
                clips[vid] = (meta, arr)
    vocab = {k: v for k, v in clips.items() if v[0]["kind"] == "vocab"}
    other = {k: v for k, v in clips.items() if v[0]["kind"] != "vocab"}
    print(f"{len(vocab)} vocabulary clips, {len(other)} out-of-vocabulary clips")

    rows = []
    for thr in [float(t) for t in args.thresholds.split(",")]:
        rec.decoder.cfg.threshold = thr
        rec.decoder.cfg.partial_threshold = thr + 0.15

        def run(meta, arr):
            rec.reset()
            for frame in arr:
                rec.push(frame)
            rec.decoder.flush()
            return list(rec.decoder.words), list(rec.decoder.tiers)

        misses = correct = wrong_commit = wrong_guess = silent_oov = oov_commit = oov_guess = 0
        for meta, arr in vocab.values():
            words, tiers = run(meta, arr)
            if not words:
                misses += 1
                continue
            hit = words[0] == meta["gloss"]
            correct += int(hit)
            if tiers[0] == "commit":
                wrong_commit += int(not hit)
            else:
                wrong_guess += int(not hit)
        for meta, arr in other.values():
            words, tiers = run(meta, arr)
            if not words:
                silent_oov += 1
            elif tiers[0] == "commit":
                oov_commit += 1
            else:
                oov_guess += 1

        nv, no = max(1, len(vocab)), max(1, len(other))
        rows.append(dict(
            threshold=thr,
            vocab_clips=len(vocab),
            miss_rate=round(misses / nv, 3),
            correct_rate=round(correct / nv, 3),
            wrong_commit_rate=round(wrong_commit / nv, 3),
            wrong_guess_rate=round(wrong_guess / nv, 3),
            oov_silent_rate=round(silent_oov / no, 3),
            oov_wrong_commit_rate=round(oov_commit / no, 3),
            oov_wrong_guess_rate=round(oov_guess / no, 3),
        ))
        print(json.dumps(rows[-1]))

    best = min(rows, key=lambda r: (max(0.0, r["oov_wrong_commit_rate"] - r["miss_rate"]),
                                    r["oov_wrong_commit_rate"]))
    out = dict(thresholds=rows, chosen=best["threshold"],
               rule="lowest out-of-vocabulary wrong-commit rate that is also at or below the miss rate")
    (ROOT / args.out).write_text(json.dumps(out, indent=1))
    print("chosen:", best["threshold"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
