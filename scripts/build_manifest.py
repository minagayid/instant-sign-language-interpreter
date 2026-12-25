"""Build the training manifest from WLASL metadata and the local video folder.

The vocabulary lives here, in the repository, so the exact sign list behind a
checkpoint can be rebuilt instead of remembered. One row per clip that has a
video on disk; clips whose video is missing are dropped, and the count of
missing clips per sign is reported so a thin sign is visible before training.

    python scripts/build_manifest.py \
        --wlasl data/WLASL_v0.3.json --videos data/wlasl/videos \
        --out data/manifest_asl.json

Every vocabulary sign is used. The `other` rows are clips of signs that are
*not* in the vocabulary: they train and measure the out-of-vocabulary class, so
a sign the model was never taught has somewhere honest to land.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict

# Signs the captioner claims to read. The first block was the vocabulary before
# the widening; the second block was added in December 2026. Order is irrelevant
# (the checkpoint stores its own class list), it is kept only for readability.
VOCAB_BASE = """
bad before candy cold computer deaf drink family fine go good help hot man
mother no now school walk want water what who why woman work year yes
""".split()

VOCAB_ADDED = """
baby boy brother buy car coffee day father finish girl happy home know more
please sad sick think time wait
""".split()

# A third block (bed, call, change, cry, dog, give, later, laugh, leave, like,
# many, play) was added in December 2026 and taken back out the same day: per
# window they looked learnable, but through the decoder they were never spoken
# on held-out clips. docs/vocab_60_experiment.json has the numbers.
VOCAB = VOCAB_BASE + VOCAB_ADDED

# Out-of-vocabulary clips: one clip per gloss, from as many different glosses as
# possible, so the `other` class is not dominated by a handful of signs.
OTHER_GLOSSES = 120


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wlasl", default="data/WLASL_v0.3.json")
    ap.add_argument("--videos", default="data/wlasl/videos")
    ap.add_argument("--out", default="data/manifest_asl.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--other-glosses", type=int, default=OTHER_GLOSSES)
    args = ap.parse_args()

    entries = json.load(open(args.wlasl))
    have = {f.rsplit(".", 1)[0] for f in os.listdir(args.videos) if f.lower().endswith(".mp4")}
    vocab = set(VOCAB)

    rows = []
    missing = defaultdict(int)
    for item in entries:
        gloss = item["gloss"]
        if gloss not in vocab:
            continue
        for inst in item["instances"]:
            vid = inst["video_id"]
            if vid not in have:
                missing[gloss] += 1
                continue
            rows.append(
                dict(
                    gloss=gloss,
                    video_id=vid,
                    signer=inst.get("signer_id"),
                    start=inst.get("frame_start"),
                    end=inst.get("frame_end"),
                    source=inst.get("source"),
                    ext=".mp4",
                )
            )

    rng = random.Random(args.seed)
    others = []
    for item in entries:
        gloss = item["gloss"]
        if gloss in vocab:
            continue
        clips = [i for i in item["instances"] if i["video_id"] in have]
        if not clips:
            continue
        inst = rng.choice(clips)
        others.append(
            dict(
                gloss=gloss,
                video_id=inst["video_id"],
                signer=inst.get("signer_id"),
                start=inst.get("frame_start"),
                end=inst.get("frame_end"),
                source=inst.get("source"),
                ext=".mp4",
            )
        )
    rng.shuffle(others)
    others = others[: args.other_glosses]

    per_sign = defaultdict(int)
    per_sign_signers = defaultdict(set)
    for r in rows:
        per_sign[r["gloss"]] += 1
        per_sign_signers[r["gloss"]].add(r["signer"])

    manifest = dict(
        vocab=sorted(vocab),
        rows=rows,
        other=others,
        per_sign={g: dict(clips=per_sign[g], signers=len(per_sign_signers[g])) for g in sorted(vocab)},
        missing_per_sign=dict(sorted(missing.items())),
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(manifest, open(args.out, "w"), indent=1)

    thin = {g: v for g, v in manifest["per_sign"].items() if v["clips"] < 7 or v["signers"] < 5}
    print(f"{len(vocab)} signs, {len(rows)} vocabulary clips, {len(others)} other clips")
    print(f"clips per sign: min {min(v['clips'] for v in manifest['per_sign'].values())}, "
          f"max {max(v['clips'] for v in manifest['per_sign'].values())}")
    print(f"signers per sign: min {min(v['signers'] for v in manifest['per_sign'].values())}, "
          f"max {max(v['signers'] for v in manifest['per_sign'].values())}")
    if thin:
        print("thin signs:", thin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
