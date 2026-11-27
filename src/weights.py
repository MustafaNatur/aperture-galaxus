"""Per-dimension ensemble weights fitted on out-of-fold predictions, with an honest cross-validated estimate.

Usage: python src/weights.py --oof name=data/runs/oof_a[:variant] name=data/runs/oof_b ... --out data/ensemble_weights.json
For each dimension, a grid over the weight simplex (step 0.1) picks the mix with the best macro-F1. The gain is
estimated by 2-fold cross-fitting over products (fit on one half, score on the other); the final weights are then
fitted on all rows. Inference applies them with ENSEMBLE_WEIGHTS=<file> (one weight per run name per dimension).
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from common import CLASSES, DATA_DIR, DIMENSIONS, read_part


def simplex(n, step=0.1):
    ticks = int(round(1 / step))
    for combo in itertools.product(range(ticks + 1), repeat=n):
        if sum(combo) == ticks:
            yield np.array(combo, dtype=float) / ticks


def macro(y, probs, labels):
    return f1_score(y, np.array(labels)[probs.argmax(1)], average="macro", labels=sorted(set(y)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", nargs="+", required=True, help="name=run_dir[:variant]")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    members = []
    for spec in args.oof:
        name, _, rest = spec.partition("=")
        path, _, variant = rest.partition(":")
        run = Path(path)
        variant = variant or json.load(open(run / "holdout_score.json"))["best_heads"]
        z = np.load(run / f"holdout_probs_{variant}.npz")
        members.append((name, z["ids"].tolist(), {d: z[d] for d in DIMENSIONS}))
    shared = sorted(set.intersection(*(set(ids) for _, ids, _ in members)))
    rows = read_part(DATA_DIR / "train.csv").set_index("image_id").loc[shared].reset_index()
    aligned = []
    for name, ids, probs in members:
        position = {i: k for k, i in enumerate(ids)}
        index = [position[i] for i in shared]
        aligned.append({d: probs[d][index] for d in DIMENSIONS})
    names = [m[0] for m in members]
    print(f"{len(shared)} shared out-of-fold images, members: {names}")
    folds = list(GroupKFold(2).split(rows, groups=rows["product_id"]))
    weights, report = {}, {}
    for d in DIMENSIONS:
        mask = ((rows[f"{d}_source"] == "human") & (rows[f"{d}_relevant"] == "true")).to_numpy()
        y = rows[d].to_numpy()
        grid = list(simplex(len(aligned)))
        def best_on(index):
            sub = index[mask[index]]
            scores = [macro(y[sub], sum(w[k] * aligned[k][d][sub] for k in range(len(aligned))), CLASSES[d]) for w in grid]
            return grid[int(np.argmax(scores))]
        crossfit = []
        for fit, held in folds:
            w = best_on(fit)
            sub, fsub = held[mask[held]], fit[mask[fit]]
            single = int(np.argmax([macro(y[fsub], aligned[k][d][fsub], CLASSES[d]) for k in range(len(aligned))]))  # chosen on the fit half
            crossfit.append((macro(y[sub], sum(w[k] * aligned[k][d][sub] for k in range(len(aligned))), CLASSES[d]),
                             macro(y[sub], sum(aligned[k][d][sub] for k in range(len(aligned))) / len(aligned), CLASSES[d]),
                             macro(y[sub], aligned[single][d][sub], CLASSES[d])))
        w_all = best_on(np.arange(len(rows)))
        weights[d] = {names[k]: round(float(w_all[k]), 2) for k in range(len(names))}
        cf = np.mean(crossfit, axis=0)
        report[d] = {"weighted_crossfit": round(cf[0], 4), "equal_crossfit": round(cf[1], 4), "best_single_crossfit": round(cf[2], 4)}
        print(f"{d:20s} weights {weights[d]} | cross-fitted: weighted {cf[0]:.4f}, equal {cf[1]:.4f}, best single {cf[2]:.4f}", flush=True)
    overall = {k: round(float(np.mean([report[d][k] for d in DIMENSIONS])), 4) for k in report[DIMENSIONS[0]]}
    print("overall (mean of dimensions):", overall)
    json.dump({"weights": weights, "report": report, "overall": overall, "members": args.oof}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
