"""Merge K fold runs into one out-of-fold run directory (every labelled image predicted by the model that did not
train on it), so calibrate.py, ensemble.py and label_errors.py can use ~12k OOF predictions instead of 600.

Usage: python src/oof.py --folds <fold0_dir> <fold1_dir> <fold2_dir> --out data/runs/oof_<name>
Writes holdout_probs_<variant>.npz for every variant all folds share, holdout_probs.npz / holdout_score.json for the
variant with the best OOF macro-F1, and dev_probs_<variant>.npz averaged over the folds (the fold ensemble).
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from common import CLASSES, DATA_DIR, DIMENSIONS, read_part, score_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    folds, out = [Path(f) for f in args.folds], Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    variants = sorted(set.intersection(*({p.name[len("holdout_probs_"):-4] for p in f.glob("holdout_probs_*.npz")} for f in folds)))
    labeled = read_part(DATA_DIR / "train.csv").set_index("image_id")
    scores = {}
    for variant in variants:
        ids, probs = [], {d: [] for d in DIMENSIONS}
        for f in folds:
            z = np.load(f / f"holdout_probs_{variant}.npz")
            ids += z["ids"].tolist()
            for d in DIMENSIONS:
                probs[d].append(z[d])
        assert len(ids) == len(set(ids)), "folds overlap"
        probs = {d: np.concatenate(v) for d, v in probs.items()}
        np.savez(out / f"holdout_probs_{variant}.npz", ids=np.array(ids), **probs)
        rows = labeled.loc[ids].reset_index()
        answers = {i: {d: CLASSES[d][int(probs[d][k].argmax())] for d in DIMENSIONS} for k, i in enumerate(ids)}
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = score_predictions(rows, answers, f"oof {variant}")
        scores[variant] = {d: metrics[d]["f1_macro"] for d in list(DIMENSIONS) + ["overall"] if d in metrics}
        print(f"OOF {variant:12s} n={len(ids)} " + " ".join(f"{d[:6]} {scores[variant][d]:.3f}" for d in DIMENSIONS) + f" | {scores[variant]['overall']:.4f}")
        dev = [np.load(f / f"dev_probs_{variant}.npz") for f in folds if (f / f"dev_probs_{variant}.npz").exists()]
        if len(dev) == len(folds):
            order = dev[0]["ids"].tolist()
            mean = {}
            for d in DIMENSIONS:
                total = np.zeros_like(dev[0][d], dtype=np.float64)
                for z in dev:
                    position = {i: k for k, i in enumerate(z["ids"].tolist())}
                    total += z[d][[position[i] for i in order]]
                mean[d] = (total / len(dev)).astype(np.float32)
            np.savez(out / f"dev_probs_{variant}.npz", ids=np.array(order), **mean)
    best = max(scores, key=lambda v: scores[v]["overall"])
    for name in ("holdout_probs", "dev_probs"):
        src = out / f"{name}_{best}.npz"
        if src.exists():
            (out / f"{name}.npz").write_bytes(src.read_bytes())
    json.dump({"scores": scores, "best_heads": best, "folds": [str(f) for f in folds]}, open(out / "holdout_score.json", "w"), indent=1)
    print("best OOF variant:", best, round(scores[best]["overall"], 4))


if __name__ == "__main__":
    main()
