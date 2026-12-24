"""Train the ASL isolated-sign classifier on extracted landmark features.

Evaluation is signer-disjoint: every test clip comes from a signer that never
appears in training. The vocabulary, the split and the per-class numbers are
written to docs/ next to the checkpoint.

    python scripts/train_words.py \
        --features /path/features/asl --out models/asl_words.pt \
        --report docs/asl_words_metrics.json

--seeds trains one model per seed and saves their averaged probabilities as a
single checkpoint. The split is computed once, so every member is judged on the
same held-out signers.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from signlang.model import EnsembleGRU, SignGRU, save_checkpoint  # noqa: E402

T = 32  # frames per window at ~15 fps -> ~2.1 s
IDLE = "idle"
OTHER = "other"


def resample(seq: np.ndarray, n: int = T) -> np.ndarray:
    """Linear-interpolate a (t, d) sequence to exactly n frames."""
    t = seq.shape[0]
    if t == 0:
        return np.zeros((n, seq.shape[1]), dtype=np.float32)
    if t == 1:
        return np.repeat(seq, n, axis=0).astype(np.float32)
    src = np.linspace(0, t - 1, n)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (src - lo)[:, None].astype(np.float32)
    return (seq[lo] * (1 - w) + seq[hi] * w).astype(np.float32)


def sign_segment(feats: np.ndarray, meta: dict) -> np.ndarray:
    """Crop the annotated sign segment, falling back to a trimmed full clip."""
    n = feats.shape[0]
    fps = meta.get("video_fps") or 30.0
    ffps = meta.get("feat_fps") or 15.0
    s, e = meta.get("start_frame", -1), meta.get("end_frame", -1)
    if s is not None and e is not None and s >= 0 and e > s:
        a = int(s * ffps / fps)
        b = int(e * ffps / fps)
    else:
        a, b = int(0.08 * n), int(0.92 * n)
    a = max(0, min(a, n - 2))
    b = max(a + 2, min(b, n))
    return feats[a:b]


def idle_windows(feats: np.ndarray, rng: random.Random, count: int = 2) -> list[np.ndarray]:
    """Windows with no hands in frame, from frames where that is actually true."""
    out = []
    n = feats.shape[0]
    if n < T:
        return out
    hands = (feats[:, 85] > 0).astype(np.float32) + (feats[:, 149] > 0).astype(np.float32)
    for _ in range(count):
        for _try in range(20):
            a = rng.randint(0, n - T)
            if hands[a : a + T].mean() < 0.2:
                out.append(feats[a : a + T])
                break
    return out


def pose_only_window(feats: np.ndarray, rng: random.Random) -> np.ndarray:
    """Synthetic 'person in frame, hands not visible' window."""
    w = resample(feats).copy()
    w[:, 22:150] = 0.0  # drop both hand blocks and their presence flags
    w[:, 150:156] = 0.0
    return w


def augment(w: np.ndarray, rng: random.Random) -> np.ndarray:
    w = w.copy()
    # temporal jitter: drop a random prefix/suffix and re-stretch
    if rng.random() < 0.7:
        cut = rng.randint(0, max(1, T // 6))
        w = resample(w[cut : T - rng.randint(0, max(1, T // 6))])
    # sensor noise on the coordinates only, never on the presence flags
    noise = np.random.normal(0, 0.012, size=w.shape).astype(np.float32)
    mask = np.ones(w.shape[1], dtype=np.float32)
    for flag in (21, 85, 149):
        mask[flag] = 0.0
    w += noise * mask
    # small global scale/translation of the body frame
    w[:, 0:21] *= rng.uniform(0.92, 1.08)
    w[:, 0:21] += np.random.normal(0, 0.02, size=(1, 21)).astype(np.float32)
    return w


def build_dataset(features_dir: str, seed: int = 0, vocab_only: set[str] | None = None,
                  allowed_vids: set[str] | None = None):
    index = json.load(open(os.path.join(features_dir, "index.json")))
    rng = random.Random(seed)
    items = []
    for vid, meta in index.items():
        path = os.path.join(features_dir, f"{vid}.npy")
        if not os.path.exists(path):
            continue
        # A narrower vocabulary run keeps the same clips out of `other` so the
        # two runs differ in one thing only: how many classes share the model.
        if vocab_only is not None and meta["kind"] == "vocab" and meta["gloss"] not in vocab_only:
            continue
        # The feature directory accumulates clips from earlier experiments; the
        # manifest says which ones this run is allowed to see.
        if allowed_vids is not None and vid not in allowed_vids:
            continue
        feats = np.load(path)
        if feats.shape[0] < 6:
            continue
        seg = sign_segment(feats, meta)
        label = meta["gloss"] if meta["kind"] == "vocab" else OTHER
        items.append(
            dict(vid=vid, label=label, kind=meta["kind"], signer=meta.get("signer"),
                 window=resample(seg), raw=feats, meta=meta)
        )
        # extra training windows with jitter, only used for the train split later
        for _ in range(4):
            items.append(
                dict(vid=vid, label=label, kind=meta["kind"], signer=meta.get("signer"),
                     window=augment(resample(seg), rng), raw=None, meta=meta, aug=True)
            )
        if meta["kind"] == "other":
            for w in idle_windows(feats, rng, 1):
                items.append(dict(vid=vid, label=IDLE, kind="idle", signer=meta.get("signer"),
                                  window=resample(w), raw=None, meta=meta))
        items.append(dict(vid=vid, label=IDLE, kind="idle", signer=meta.get("signer"),
                          window=pose_only_window(feats, rng), raw=None, meta=meta))
    return items, index


def choose_test_signers(items, vocab, min_test=1, min_train=5):
    """Pick a set of signers whose clips form the test set, globally disjoint."""
    by_class = collections.defaultdict(lambda: collections.defaultdict(int))
    for it in items:
        if it["kind"] == "vocab" and not it.get("aug"):
            by_class[it["label"]][it["signer"]] += 1
    signers = sorted({s for c in by_class for s in by_class[c] if s is not None})
    coverage = {s: sum(1 for c in vocab if by_class[c].get(s, 0) > 0) for s in signers}
    chosen = set()
    for _ in range(4):
        best = max((s for s in signers if s not in chosen), key=lambda s: coverage[s], default=None)
        if best is None:
            break
        # only accept a signer if it does not starve any class of training data
        ok = True
        for c in vocab:
            if by_class[c].get(best, 0) and sum(by_class[c].values()) - by_class[c][best] < min_train:
                ok = False
                break
        if ok and coverage[best] > 0:
            chosen.add(best)
            for c in vocab:
                coverage[c] = coverage.get(c, 0)
    # every class needs at least min_test test clips; patch classes that lack them
    per_class_test = {c: sum(by_class[c].get(s, 0) for s in chosen) for c in vocab}
    for c in vocab:
        if per_class_test[c] < min_test:
            candidates = sorted(
                ((by_class[c].get(s, 0), s) for s in by_class[c] if s is not None),
                reverse=True,
            )
            for cnt, s in candidates:
                if s in chosen:
                    continue
                if sum(by_class[c].values()) - cnt >= min_train:
                    chosen.add(s)
                    per_class_test[c] += cnt
                    break
    return chosen, by_class


def train_one(xtr, ytr, xva, yva, n_classes, args, seed):
    """Train a single GRU with its own seed; returns the model at its best epoch."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = SignGRU(n_classes, hidden=96, dropout=0.3, use_velocity=args.velocity)
    counts = np.bincount(ytr.numpy(), minlength=n_classes).astype(np.float32)
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5)
    weights = weights / weights.mean()
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = (-1.0, None)
    bs = 64
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = crit(model(xtr[idx]), ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(xva).argmax(1) == yva).float().mean())
        if acc >= best[0]:
            best = (acc, {k: v.clone() for k, v in model.state_dict().items()})
        if (epoch + 1) % 10 == 0:
            print(f"  seed {seed} epoch {epoch+1:3d} loss {tot/len(xtr):.3f} val {acc:.3f}", flush=True)

    model.load_state_dict(best[1])
    model.eval()
    return model, best[0]


def evaluate(model, test, classes, cls_idx, vocab, by_class, test_signers):
    vocab_ids = [cls_idx[c] for c in vocab]
    with torch.no_grad():
        probs = model(torch.tensor(np.stack([it["window"] for it in test]))).softmax(1)
    yte = torch.tensor([cls_idx[it["label"]] for it in test])
    pred = probs.argmax(1)

    vocab_mask = torch.tensor([it["kind"] == "vocab" for it in test])
    top1 = float((pred[vocab_mask] == yte[vocab_mask]).float().mean()) if vocab_mask.any() else 0.0
    per_class = {}
    top3_hits = 0
    for c in vocab:
        m = torch.tensor([it["kind"] == "vocab" and it["label"] == c for it in test])
        if not m.any():
            continue
        hits = (pred[m] == yte[m]).float()
        k = min(3, len(vocab_ids))
        t3 = probs[m][:, vocab_ids].topk(k, dim=1).indices
        top3_correct = sum(1 for row_i in range(int(m.sum())) if cls_idx[c] in t3[row_i].tolist())
        top3_hits += top3_correct
        per_class[c] = dict(
            n=int(m.sum()),
            top1=float(hits.mean()),
            top3=top3_correct / int(m.sum()),
            top1_pct=round(100 * float(hits.mean()), 1),
        )
    top3 = top3_hits / max(1, int(vocab_mask.sum()))

    other_mask = torch.tensor([it["kind"] == "other" for it in test])
    idle_mask = torch.tensor([it["kind"] == "idle" for it in test])
    other_recall = float((pred[other_mask] == cls_idx[OTHER]).float().mean()) if other_mask.any() else None
    idle_recall = float((pred[idle_mask] == cls_idx[IDLE]).float().mean()) if idle_mask.any() else None
    oov_false_accept = (
        float(torch.tensor([p.item() in vocab_ids for p in pred[other_mask]]).float().mean())
        if other_mask.any() else None
    )

    conf = collections.Counter()
    for it, p in zip(test, pred.tolist()):
        if it["kind"] == "vocab" and classes[p] != it["label"]:
            conf[(it["label"], classes[p])] += 1

    return dict(
        vocab=vocab,
        classes=classes,
        held_out_signers=sorted(test_signers),
        test_vocab_clips=int(vocab_mask.sum()),
        top1=top1,
        top3=top3,
        per_class=per_class,
        oov_recall=other_recall,
        oov_false_accept=oov_false_accept,
        idle_recall=idle_recall,
        top_confusions=[dict(true=a, predicted=b, n=n) for (a, b), n in conf.most_common(12)],
        per_class_test_counts={c: int(sum(by_class[c].get(s, 0) for s in test_signers)) for c in vocab},
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="models/asl_words.pt")
    ap.add_argument("--report", default="docs/asl_words_metrics.json")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--velocity", action="store_true", help="also feed frame-to-frame differences (measured worse; off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="", help="comma-separated seeds to average; overrides --seed")
    ap.add_argument("--vocab-file", default="", help="restrict the vocabulary to this file (one sign per line)")
    ap.add_argument("--holdout-signers", default="", help="comma-separated signers to hold out, instead of choosing them")
    ap.add_argument("--manifest", default="", help="only use clips listed in this manifest (rows + other)")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or [args.seed]

    vocab_only = None
    if args.vocab_file:
        vocab_only = {line.strip() for line in open(args.vocab_file) if line.strip()}
    allowed_vids = None
    if args.manifest:
        man = json.load(open(args.manifest))
        allowed_vids = {r["video_id"] for r in man["rows"]} | {r["video_id"] for r in man["other"]}
    items, index = build_dataset(args.features, seeds[0], vocab_only, allowed_vids)
    vocab = sorted({it["label"] for it in items if it["kind"] == "vocab"})
    classes = vocab + [OTHER, IDLE]
    cls_idx = {c: i for i, c in enumerate(classes)}
    print(f"{len(items)} windows, {len(vocab)} signs, classes={len(classes)}")

    if args.holdout_signers:
        test_signers = {int(s) for s in args.holdout_signers.split(",") if s.strip()}
        by_class = collections.defaultdict(lambda: collections.defaultdict(int))
        for it in items:
            if it["kind"] == "vocab" and not it.get("aug"):
                by_class[it["label"]][it["signer"]] += 1
    else:
        test_signers, by_class = choose_test_signers(items, vocab)
    print("held-out signers:", sorted(test_signers))

    def is_test(it):
        return it["signer"] in test_signers

    train = [it for it in items if not is_test(it)]
    test = [it for it in items if is_test(it)]
    # Validation slice for early stopping, split by clip rather than by window.
    # Each clip contributes five windows (one clean, four augmented), so a
    # window-level split leaves the validation clip's siblings in training: val
    # accuracy sat at 1.000 from epoch 10 and early stopping was blind. Splitting
    # on video_id keeps every window of a clip on one side.
    rng2 = random.Random(seeds[0] + 7)
    train_vids = sorted({it["vid"] for it in train})
    n_val = max(1, int(0.15 * len(train_vids)))
    val_vids = set(rng2.sample(train_vids, n_val))
    val = [it for it in train if it["vid"] in val_vids]
    train = [it for it in train if it["vid"] not in val_vids]
    print(f"train {len(train)} / val {len(val)} / test {len(test)} windows")

    X = lambda its: torch.tensor(np.stack([it["window"] for it in its]))  # noqa: E731
    y = lambda its: torch.tensor([cls_idx[it["label"]] for it in its])  # noqa: E731

    xtr, ytr = X(train), y(train)
    xva, yva = X(val), y(val)

    members, member_val = [], {}
    for seed in seeds:
        model, val_acc = train_one(xtr, ytr, xva, yva, len(classes), args, seed)
        members.append(model)
        member_val[str(seed)] = val_acc
        print(f"seed {seed}: val {val_acc:.3f}", flush=True)
    model = members[0] if len(members) == 1 else EnsembleGRU(members)
    model.eval()

    report = evaluate(model, test, classes, cls_idx, vocab, by_class, test_signers)
    report.update(
        feature_version=1,
        windows=len(items),
        split=dict(train=len(train), val=len(val), test=len(test)),
        members=len(members),
        seeds=seeds,
        member_val_acc=member_val,
    )
    save_checkpoint(model, classes, args.out,
                    meta=dict(vocab=vocab, held_out_signers=sorted(test_signers), seeds=seeds))
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    json.dump(report, open(args.report, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: report[k] for k in ("top1", "top3", "oov_recall", "idle_recall", "split")}, indent=1))
    print("per-class:", {k: v["top1_pct"] for k, v in report["per_class"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
