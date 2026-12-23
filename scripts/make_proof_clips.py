"""Pick recorded clips from held-out signers for scripts/prove_on_video.py.

    python scripts/make_proof_clips.py --features /path/features/asl \
        --videos /path/videos --n 10 --out proof_clips.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--metrics", default=str(ROOT / "docs/asl_words_metrics.json"))
    ap.add_argument("--out", default="proof_clips.json")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    index = json.load(open(os.path.join(args.features, "index.json")))
    held = set(json.load(open(args.metrics))["held_out_signers"])
    rows = [(vid, m) for vid, m in index.items()
            if m.get("signer") in held and m["kind"] == "vocab"]
    random.Random(args.seed).shuffle(rows)

    seen, clips = set(), []
    for vid, meta in rows:
        if meta["gloss"] in seen:
            continue
        seen.add(meta["gloss"])
        clips.append(dict(path=os.path.join(args.videos, f"{vid}.mp4"), gloss=meta["gloss"], vid=vid))
        if len(clips) >= args.n:
            break
    clips.sort(key=lambda c: c["gloss"])
    json.dump(clips, open(args.out, "w"), indent=1)
    print(f"{len(clips)} clips: {[c['gloss'] for c in clips]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
