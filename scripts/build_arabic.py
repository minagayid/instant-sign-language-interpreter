"""Train the Arabic fingerspelling (alphabet) classifier from hand landmarks.

Input data: a public Arabic sign-language landmark corpus that merges four
separate alphabet datasets, each recorded by different people in a different
setup. That merge is what makes an honest evaluation possible: the headline
number is measured on a corpus the model never trained on.

    python scripts/build_arabic.py --parquet /path/ar_landmarks.parquet \
        --out models/arsl_letters.pt --report docs/arsl_letters_metrics.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from signlang.features import _norm_hand  # noqa: E402
from signlang.letters import HAND_DIM as _HD, LetterMLP  # noqa: E402
from signlang.text import ARABIC_ALIASES, ARABIC_SURFACE  # noqa: E402

HAND_DIM = _HD  # two hands x (21 landmarks x 3 + presence flag)


def rows_to_features(landmarks, handedness) -> np.ndarray | None:
    vec = np.zeros(HAND_DIM, dtype=np.float32)
    hands = np.asarray(landmarks, dtype=np.float32).reshape(-1, 21, 3)
    labels = list(handedness) if handedness is not None else []
    used = set()
    for i in range(hands.shape[0]):
        label = labels[i].lower() if i < len(labels) else "right"
        side = "left" if label.startswith("l") else "right"
        if side in used:
            continue
        used.add(side)
        block = 0 if side == "left" else 64
        vec[block : block + 63] = _norm_hand(hands[i]).reshape(-1)
        vec[block + 63] = 1.0
    return vec if used else None


def load_dataset(parquet: str):
    import duckdb

    con = duckdb.connect()
    df = con.execute(
        "SELECT label, source, landmarks, handedness FROM read_parquet(?) WHERE ok",
        [parquet],
    ).df()
    feats, labels, sources = [], [], []
    for label, source, lm, hand in zip(df["label"], df["source"], df["landmarks"], df["handedness"]):
        key = ARABIC_ALIASES.get(str(label).lower())
        if key is None:
            continue
        v = rows_to_features(lm, hand)
        if v is None:
            continue
        feats.append(v)
        labels.append(key)
        sources.append(source)
    return np.stack(feats), np.array(labels), np.array(sources)


def load_negatives(asl_features: str, per_frame: int = 12000, seed: int = 0):
    """Hand shapes that are not Arabic letters, plus frames with no hands.

    The Arabic corpus is letters only, so the model had no way to say "this is
    not a letter". Two sources of negatives, both real:
      * hand landmarks from ASL signing - real hands, wrong alphabet;
      * empty frames - hands not in shot, which is what "nothing is being
        signed" actually looks like.
    """
    from signlang.features import hands_only

    rng = np.random.default_rng(seed)
    files = sorted(Path(asl_features).glob("*.npy")) if asl_features else []
    frames = []
    for f in files:
        try:
            arr = np.load(f)
        except Exception:
            continue
        if arr.ndim != 2 or arr.shape[1] < 156:
            continue
        mask = (arr[:, 85] > 0) | (arr[:, 149] > 0)
        if mask.any():
            frames.append(arr[mask][:, :156])
        if sum(len(x) for x in frames) > per_frame * 3:
            break
    other = np.concatenate(frames) if frames else np.zeros((0, 156), dtype=np.float32)
    if len(other) > per_frame:
        other = other[rng.choice(len(other), per_frame, replace=False)]
    other = np.stack([hands_only(v) for v in other]).astype(np.float32) if len(other) else np.zeros((0, 128), np.float32)
    idle = np.zeros((max(1, per_frame // 6), HAND_DIM), dtype=np.float32)
    return other, idle


def synth_negatives(letters: np.ndarray, n: int, rng) -> tuple[np.ndarray, list[str]]:
    """Non-letter hand shapes built in the same landmark space as the corpus.

    The corpus is isolated letters, so it cannot show what a real user produces
    between letters. Three synthetic cases, all clearly synthetic:

      * transition - a hand halfway between two letters, which is what a hand
        moving from one letter to the next looks like;
      * partial   - the hand scaled towards the wrist, or one hand missing, as
        when a hand leaves the crop or is occluded;
      * edge      - the hand pushed off-centre and shrunk, as at the edge of the
        frame.

    Synthetic data is a stand-in for a corpus that does not exist publicly; it is
    labelled as synthetic everywhere it is reported.
    """
    out, kinds = [], []
    idx = np.arange(len(letters))
    for _ in range(n):
        kind = str(rng.choice(["transition", "partial", "edge"], p=[0.5, 0.3, 0.2]))
        a = letters[rng.integers(len(idx))].copy()
        if kind == "transition":
            b = letters[rng.integers(len(idx))]
            t = float(rng.uniform(0.3, 0.7))
            for block in (0, 64):
                if a[block + 63] > 0 and b[block + 63] > 0:
                    a[block : block + 63] = (1 - t) * a[block : block + 63] + t * b[block : block + 63]
        elif kind == "partial":
            block = 0 if rng.random() < 0.5 else 64
            if rng.random() < 0.5:
                a[block : block + 63] *= float(rng.uniform(0.35, 0.8))
            else:
                a[block : block + 64] = 0.0
                if a[127 - block] == 0:
                    a[block : block + 64] = letters[rng.integers(len(idx))][block : block + 64]
        else:  # edge
            block = 0 if rng.random() < 0.5 else 64
            a[block : block + 63] = a[block : block + 63] * float(rng.uniform(0.3, 0.6))
            a[block : block + 63 : 3] += float(rng.uniform(0.8, 1.6))
        out.append(a.astype(np.float32))
        kinds.append(kind)
    return np.stack(out), kinds


def train_mlp(x_tr, y_tr, x_va, y_va, n_classes, epochs=25, seed=0):
    torch.manual_seed(seed)
    model = LetterMLP(n_classes)
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    w = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5)
    w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    xt = torch.tensor(x_tr)
    yt = torch.tensor(y_tr)
    xv = torch.tensor(x_va)
    yv = torch.tensor(y_va)
    bs = 512
    best = (-1.0, None)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = crit(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(xv).argmax(1) == yv).float().mean())
        if acc >= best[0]:
            best = (acc, {k: v.clone() for k, v in model.state_dict().items()})
        if (ep + 1) % 5 == 0:
            print(f"  epoch {ep+1} val {acc:.3f}", flush=True)
    model.load_state_dict(best[1])
    model.eval()
    return model


def evaluate(model, x, y, classes):
    with torch.no_grad():
        pred = model(torch.tensor(x)).argmax(1).numpy()
    acc = float((pred == y).mean())
    abstain_ids = {i for i, c in enumerate(classes) if c in ("other", "idle")}
    abstain_share = float(np.mean([p in abstain_ids for p in pred])) if len(pred) else 0.0
    per_class = {}
    for i, c in enumerate(classes):
        m = y == i
        if m.sum():
            per_class[c] = dict(n=int(m.sum()), acc=round(float((pred[m] == y[m]).mean()), 3))
    conf = collections.Counter()
    for t, p in zip(y, pred):
        if t != p:
            conf[(classes[t], classes[p])] += 1
    return acc, per_class, pred, conf, abstain_share


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", default="models/arsl_letters.pt")
    ap.add_argument("--report", default="docs/arsl_letters_metrics.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-samples", type=int, default=80000)
    ap.add_argument("--asl-features", default="", help="directory of ASL .npy features for OOV negatives")
    ap.add_argument("--synthetic-negatives", action="store_true",
                    help="also train on synthetic transitions/partial/edge cases (measured to hurt; off by default)")
    args = ap.parse_args()

    X, y, src = load_dataset(args.parquet)
    if len(X) > args.max_samples:
        keep = np.random.default_rng(args.seed).choice(len(X), args.max_samples, replace=False)
        keep.sort()
        X, y, src = X[keep], y[keep], src[keep]
    canon = sorted(set(y))
    cls_idx = {c: i for i, c in enumerate(canon)}
    yi = np.array([cls_idx[c] for c in y])
    letters_n = len(canon)

    syn_hold = syn_hold_kinds = None
    if args.asl_features:
        other_x, idle_x = load_negatives(args.asl_features, seed=args.seed)
        if args.synthetic_negatives:
            rng = np.random.default_rng(args.seed + 11)
            synth_x, synth_kinds = synth_negatives(X, max(2000, len(X) // 8), rng)
            order = rng.permutation(len(synth_x))
            cut = int(0.8 * len(order))
            syn_train, syn_hold = synth_x[order[:cut]], synth_x[order[cut:]]
            syn_hold_kinds = [synth_kinds[i] for i in order[cut:]]
            other_x = np.concatenate([other_x, syn_train])
            print(f"synthetic negatives: {len(syn_train)} train, {len(syn_hold)} held out")
        print(f"negatives: {len(other_x)} non-Arabic hand shapes, {len(idle_x)} empty frames")
        yi = np.concatenate([yi, np.full(len(other_x), letters_n), np.full(len(idle_x), letters_n + 1)])
        X = np.concatenate([X, other_x, idle_x])
        src = np.concatenate([src, np.array(["neg_other"] * len(other_x)), np.array(["neg_idle"] * len(idle_x))])
        canon = canon + ["other", "idle"]
        cls_idx = {c: i for i, c in enumerate(canon)}
    print(f"{X.shape[0]} samples, {letters_n} letter classes + {len(canon) - letters_n} abstain classes, "
          f"sources={collections.Counter(src)}")

    # negatives held out of training, so rejection is measured and not assumed
    X_hold = np.zeros((0, HAND_DIM), dtype=np.float32)
    y_hold = np.zeros((0,), dtype=int)
    neg_idx = np.where([str(s).startswith("neg_") for s in src])[0]
    if len(neg_idx):
        hold = np.random.default_rng(args.seed + 3).choice(neg_idx, max(1, len(neg_idx) // 5), replace=False)
        X_hold, y_hold = X[hold], yi[hold]
        keep = np.setdiff1d(np.arange(len(X)), hold)
        X, yi, src = X[keep], yi[keep], src[keep]

    results = {}

    # 1) random split, same corpora on both sides: an optimistic reference
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    tr, te = perm[:cut], perm[cut:]
    m = train_mlp(X[tr], yi[tr], X[te], yi[te], len(canon), epochs=args.epochs)
    acc, per_class, pred, conf, abstain = evaluate(m, X[te], yi[te], canon)
    results["in_corpus"] = dict(acc=acc, per_class=per_class, n=int(len(te)),
                                letter_shown_as_abstain=round(abstain, 3))
    print(f"in-corpus (random split) accuracy: {acc:.3f}")

    # 2) cross-corpus: train on two corpora, test on the two unseen ones
    train_src = ("aslad", "arsl21l")
    test_src = ("arasl", "aasl")
    tr = np.where(np.isin(src, train_src))[0]
    te = np.where(np.isin(src, test_src))[0]
    va = rng.choice(tr, size=max(1, len(tr) // 10), replace=False)
    tr = np.setdiff1d(tr, va)
    m2 = train_mlp(X[tr], yi[tr], X[va], yi[va], len(canon), epochs=args.epochs)
    acc2, per_class2, pred2, conf2, abstain2 = evaluate(m2, X[te], yi[te], canon)
    results["cross_corpus"] = dict(
        acc=acc2,
        train_sources=list(train_src),
        test_sources=list(test_src),
        per_class=per_class2,
        letter_shown_as_abstain=round(abstain2, 3),
        n=int(len(te)),
        top_confusions=[dict(true=a, predicted=b, n=n) for (a, b), n in conf2.most_common(12)],
    )
    print(f"cross-corpus accuracy (trained on {train_src}, tested on {test_src}): {acc2:.3f}")

    # 3) leave-one-corpus-out: every recording setup takes a turn as the unseen
    # test set. This is the closest thing to signer-disjoint that this corpus
    # allows, since it ships no signer ids.
    loco = {}
    for held in sorted(set(src)):
        tr = np.where(src != held)[0]
        te = np.where(src == held)[0]
        if len(tr) < 1000 or len(te) < 200:
            continue
        va = rng.choice(tr, size=max(1, len(tr) // 10), replace=False)
        tr = np.setdiff1d(tr, va)
        m3 = train_mlp(X[tr], yi[tr], X[va], yi[va], len(canon), epochs=args.epochs)
        acc3, per3, _, conf3, abstain3 = evaluate(m3, X[te], yi[te], canon)
        loco[str(held)] = dict(acc=acc3, n=int(len(te)), per_class=per3,
                               letter_shown_as_abstain=round(abstain3, 3),
                               top_confusions=[dict(true=a, predicted=b, n=n) for (a, b), n in conf3.most_common(8)])
        print(f"leave-out {held}: {acc3:.3f} on {len(te)} samples")
    results["leave_one_corpus_out"] = loco

    # final shipped model: trained on everything, with the cross-corpus number
    # recorded as the honest estimate of unseen-person performance
    va = rng.choice(len(X), size=max(1, len(X) // 10), replace=False)
    tr = np.setdiff1d(np.arange(len(X)), va)
    final = train_mlp(X[tr], yi[tr], X[va], yi[va], len(canon), epochs=args.epochs)

    rejection = None
    if len(X_hold):
        with torch.no_grad():
            p_hold = final(torch.tensor(X_hold)).argmax(1).numpy()
        other_id, idle_id = canon.index("other"), canon.index("idle")
        rejection = dict(
            n=int(len(X_hold)),
            rejected=round(float(np.mean([p in (other_id, idle_id) for p in p_hold])), 3),
            as_other=round(float(np.mean(p_hold == other_id)), 3),
            as_idle=round(float(np.mean(p_hold == idle_id)), 3),
        )
        print(f"held-out negatives: {rejection}")
    if syn_hold is not None and len(syn_hold):
        with torch.no_grad():
            p_syn = final(torch.tensor(syn_hold)).argmax(1).numpy()
        other_id, idle_id = canon.index("other"), canon.index("idle")
        per_kind = {}
        for kind in sorted(set(syn_hold_kinds)):
            m = np.array([k == kind for k in syn_hold_kinds])
            per_kind[kind] = dict(n=int(m.sum()),
                                  rejected=round(float(np.mean([p in (other_id, idle_id) for p in p_syn[m]])), 3))
        rejection["synthetic"] = dict(n=int(len(syn_hold)), per_kind=per_kind,
                                      note="synthetic non-letters, held out of training")
        print("synthetic holdout rejection:", per_kind)
    results["abstention"] = rejection

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(
        dict(
            state_dict=final.state_dict(),
            classes=canon,
            architecture="letter_mlp_v1",
            feature_dim=HAND_DIM,
            meta=dict(source="eng7mi/arabic-sign-language-landmarks-dataset", license="CC-BY-SA-4.0"),
        ),
        args.out,
    )
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    json.dump(
        dict(classes=canon, letters={c: ARABIC_SURFACE.get(c, c) for c in canon}, results=results),
        open(args.report, "w"),
        indent=1,
        ensure_ascii=False,
    )
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
