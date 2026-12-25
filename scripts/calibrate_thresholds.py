"""Choose a commit threshold per sign, measured on signers the model never saw.

One global threshold is a compromise: an easy sign is committed late, a hard one
early. This measures, per sign, the confidence at which the model is right often
enough to be worth saying out loud, and writes that number into the checkpoint.

The thresholds are fitted by cross-fitting, because the obvious calibration set
does not work. Fitting on validation clips of *seen* signers produces thresholds
that are far too permissive on unseen ones: measured through the live decoder,
that fit committed a wrong word on 8.9% of unknown clips against 2.3% for the
single global 0.75 - it optimised for a model that was more accurate than the
one being shipped.

So instead: hold out a few signers at a time, train a model that has never seen
them, and read the confidence at which *that* model is right about *those*
signers. Two folds are fitted here, both disjoint from the signers the reported
numbers come from, and the stricter of the two thresholds wins for each sign.

    python scripts/calibrate_thresholds.py --features /path/features/asl \
        --manifest /path/manifest.json --apply-to models/asl_words.pt \
        --fold /tmp/ck_foldA.pt:118,10,52 --fold /tmp/ck_foldB.pt:4,41,21

A class with no evidence keeps the global threshold. A class that cannot reach
the precision target at any threshold gets 1.01, which means "never commit": it
can still be shown as a marked guess, but not stated as fact.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from signlang.model import load_checkpoint, save_checkpoint  # noqa: E402
from train_words import build_dataset  # noqa: E402

GRID = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 .. 0.95
GLOBAL = 0.75


def calibration_items(features: str, allowed: set[str] | None, holdout: set[int], seed: int):
    """Clips of the held-out signers, which the calibration model never trained on."""
    items, _ = build_dataset(features, seed, None, allowed)
    return [it for it in items if it["signer"] in holdout]


def class_rows(model, classes, items):
    """For every class: (probability the model gave it, whether it was right)."""
    cls_idx = {c: i for i, c in enumerate(classes)}
    known = set(cls_idx)
    items = [it for it in items if it["label"] in known]
    if not items:
        return defaultdict(list), 0
    x = torch.tensor(np.stack([it["window"] for it in items]))
    with torch.no_grad():
        probs = model(x).softmax(1).numpy()
    truth = np.array([cls_idx[it["label"]] for it in items])
    pred = probs.argmax(1)
    rows = defaultdict(list)
    for row, (t, p) in enumerate(zip(truth, pred)):
        rows[classes[p]].append((float(probs[row, p]), classes[t] == classes[p]))
    return rows, len(items)


def fit_thresholds(rows, vocab, precision_target: float, min_windows: int):
    thresholds, stats = {}, {}
    for c in vocab:
        class_rows_c = rows.get(c, [])
        if len(class_rows_c) < min_windows:
            thresholds[c] = GLOBAL
            stats[c] = dict(windows=len(class_rows_c), threshold=GLOBAL,
                            note="too few held-out windows; global threshold kept")
            continue
        best = None
        for t in GRID:
            kept = [(p, ok) for p, ok in class_rows_c if p >= t]
            if len(kept) < min_windows:
                continue
            # Laplace smoothing: with a handful of windows, 3/3 is not 100%.
            precision = (sum(1 for _, ok in kept if ok) + 1) / (len(kept) + 2)
            if precision >= precision_target and (best is None or len(kept) > best["kept"]):
                best = dict(threshold=t, precision=precision, kept=len(kept),
                            coverage=len(kept) / len(class_rows_c))
        if best is None:
            thresholds[c] = 1.01
            stats[c] = dict(windows=len(class_rows_c), threshold=1.01,
                            note="precision target unreachable; never commit")
            continue
        thresholds[c] = best["threshold"]
        stats[c] = dict(windows=len(class_rows_c), threshold=best["threshold"],
                        precision=round(best["precision"], 3),
                        coverage=round(best["coverage"], 3), kept=best["kept"])
    return thresholds, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--apply-to", default="models/asl_words.pt")
    ap.add_argument("--fold", action="append", default=[],
                    help="ckpt:signer,signer - a model that never saw those signers")
    ap.add_argument("--ckpt", default="", help="single-fold shorthand: model to calibrate")
    ap.add_argument("--holdout-signers", default="", help="single-fold shorthand: its held-out signers")
    ap.add_argument("--out", default="docs/class_thresholds.json")
    ap.add_argument("--precision", type=float, default=0.90)
    ap.add_argument("--min-windows", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    folds = list(args.fold)
    if args.ckpt:
        folds.append(f"{args.ckpt}:{args.holdout_signers}")
    if not folds:
        raise SystemExit("give at least one --fold ckpt:signers")

    allowed = None
    if args.manifest:
        man = json.load(open(args.manifest))
        allowed = {r["video_id"] for r in man["rows"]} | {r["video_id"] for r in man["other"]}

    target_model, classes, meta = load_checkpoint(args.apply_to)
    vocab = sorted(meta.get("vocab") or [c for c in classes if c not in ("other", "idle")])

    per_fold, all_thresholds = [], []
    for spec in folds:
        path, _, signers = spec.partition(":")
        holdout = {int(s) for s in signers.split(",") if s.strip()}
        model, f_classes, _ = load_checkpoint(path)
        items = calibration_items(args.features, allowed, holdout, args.seed)
        rows, n = class_rows(model, f_classes, items)
        thresholds, stats = fit_thresholds(rows, vocab, args.precision, args.min_windows)
        per_fold.append(dict(checkpoint=path, signers=sorted(holdout), windows=n,
                             thresholds=thresholds, per_class=stats))
        all_thresholds.append(thresholds)
        print(f"fold {path} on signers {sorted(holdout)}: {n} windows, "
              f"median threshold {np.median(list(thresholds.values())):.2f}")

    # Strictest fold wins: a class is only allowed to commit early if every fold
    # that had evidence agreed it was safe there.
    combined = {}
    for c in vocab:
        vals = [t[c] for t in all_thresholds if c in t]
        combined[c] = max(vals) if vals else GLOBAL

    report = dict(
        method="cross-fitted on signers no calibration model saw; strictest fold per class",
        precision_target=args.precision,
        min_windows=args.min_windows,
        grid=GRID,
        global_threshold=GLOBAL,
        folds=per_fold,
        thresholds=dict(sorted(combined.items())),
        never_commit=sorted(c for c, t in combined.items() if t > 1.0),
        below_global=sorted(c for c, t in combined.items() if t < GLOBAL),
        at_global=sorted(c for c, t in combined.items() if t == GLOBAL),
        above_global=sorted(c for c, t in combined.items() if GLOBAL < t <= 1.0),
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1)

    print(f"combined: {len(report['below_global'])} signs below 0.75, "
          f"{len(report['at_global'])} at 0.75, {len(report['above_global'])} above, "
          f"{len(report['never_commit'])} never commit")

    if not args.dry_run:
        meta = dict(meta)
        # Keep the never-commit classes in the map with a threshold above 1.0;
        # dropping them would silently fall back to the global bar.
        meta["class_thresholds"] = dict(combined)
        meta["class_thresholds_never_commit"] = report["never_commit"]
        save_checkpoint(target_model, classes, args.apply_to, meta=meta)
        print(f"wrote thresholds into {args.apply_to}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
