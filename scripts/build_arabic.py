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
    per_class = {}
    for i, c in enumerate(classes):
        m = y == i
        if m.sum():
            per_class[c] = dict(n=int(m.sum()), acc=round(float((pred[m] == y[m]).mean()), 3))
    conf = collections.Counter()
    for t, p in zip(y, pred):
        if t != p:
            conf[(classes[t], classes[p])] += 1
    return acc, per_class, pred, conf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", default="models/arsl_letters.pt")
    ap.add_argument("--report", default="docs/arsl_letters_metrics.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-samples", type=int, default=80000)
    args = ap.parse_args()

    X, y, src = load_dataset(args.parquet)
    if len(X) > args.max_samples:
        keep = np.random.default_rng(args.seed).choice(len(X), args.max_samples, replace=False)
        keep.sort()
        X, y, src = X[keep], y[keep], src[keep]
    classes = sorted({ARABIC_SURFACE[c] for c in set(y)} | set(y))
    canon = sorted(set(y))
    cls_idx = {c: i for i, c in enumerate(canon)}
    yi = np.array([cls_idx[c] for c in y])
    print(f"{X.shape[0]} samples, {len(canon)} letter classes, sources={collections.Counter(src)}")

    results = {}

    # 1) random split, same corpora on both sides: an optimistic reference
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    tr, te = perm[:cut], perm[cut:]
    m = train_mlp(X[tr], yi[tr], X[te], yi[te], len(canon), epochs=args.epochs)
    acc, per_class, pred, conf = evaluate(m, X[te], yi[te], canon)
    results["in_corpus"] = dict(acc=acc, per_class=per_class, n=int(len(te)))
    print(f"in-corpus (random split) accuracy: {acc:.3f}")

    # 2) cross-corpus: train on two corpora, test on the two unseen ones
    train_src = ("aslad", "arsl21l")
    test_src = ("arasl", "aasl")
    tr = np.where(np.isin(src, train_src))[0]
    te = np.where(np.isin(src, test_src))[0]
    va = rng.choice(tr, size=max(1, len(tr) // 10), replace=False)
    tr = np.setdiff1d(tr, va)
    m2 = train_mlp(X[tr], yi[tr], X[va], yi[va], len(canon), epochs=args.epochs)
    acc2, per_class2, pred2, conf2 = evaluate(m2, X[te], yi[te], canon)
    results["cross_corpus"] = dict(
        acc=acc2,
        train_sources=list(train_src),
        test_sources=list(test_src),
        per_class=per_class2,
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
        acc3, per3, _, conf3 = evaluate(m3, X[te], yi[te], canon)
        loco[str(held)] = dict(acc=acc3, n=int(len(te)), per_class=per3,
                               top_confusions=[dict(true=a, predicted=b, n=n) for (a, b), n in conf3.most_common(8)])
        print(f"leave-out {held}: {acc3:.3f} on {len(te)} samples")
    results["leave_one_corpus_out"] = loco

    # final shipped model: trained on everything, with the cross-corpus number
    # recorded as the honest estimate of unseen-person performance
    va = rng.choice(len(X), size=max(1, len(X) // 10), replace=False)
    tr = np.setdiff1d(np.arange(len(X)), va)
    final = train_mlp(X[tr], yi[tr], X[va], yi[va], len(canon), epochs=args.epochs)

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
