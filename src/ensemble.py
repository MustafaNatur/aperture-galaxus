"""Score an averaged ensemble of runs on their shared labelled ids (frozen holdout or fold OOF), with the metric.

Usage: python src/ensemble.py <run_dir>[:variant] [<run_dir>[:variant] ...]
Each run uses holdout_probs_<variant>.npz (default: the run's best_heads from holdout_score.json). Every subset of
the given runs is scored, so the gain of each member is visible.
"""

import contextlib
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from common import CLASSES, DATA_DIR, DIMENSIONS, read_part, score_predictions


def load(spec):
    path, _, variant = spec.partition(":")
    run = Path(path)
    variant = variant or json.load(open(run / "holdout_score.json"))["best_heads"]
    z = np.load(run / f"holdout_probs_{variant}.npz")
    return f"{run.name}:{variant}", z["ids"].tolist(), {d: z[d] for d in DIMENSIONS}


def main():
    members = [load(spec) for spec in sys.argv[1:]]
    shared = sorted(set.intersection(*(set(ids) for _, ids, _ in members)))
    rows = read_part(DATA_DIR / "train.csv").set_index("image_id").loc[shared].reset_index()
    aligned = []
    for name, ids, probs in members:
        position = {image_id: i for i, image_id in enumerate(ids)}
        index = [position[i] for i in shared]
        aligned.append((name, {d: probs[d][index] for d in DIMENSIONS}))
    print(f"{len(shared)} shared labelled images")
    for size in range(1, len(aligned) + 1):
        for combo in itertools.combinations(aligned, size):
            mix = {d: sum(p[d] for _, p in combo) / len(combo) for d in DIMENSIONS}
            answers = {image_id: {d: CLASSES[d][int(mix[d][i].argmax())] for d in DIMENSIONS} for i, image_id in enumerate(shared)}
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = score_predictions(rows, answers, "ensemble")
            cells = " ".join(f"{d[:6]} {metrics[d]['f1_macro']:.3f}" for d in DIMENSIONS if d in metrics)
            print(f"{' + '.join(n for n, _ in combo):80s} {cells} | overall {metrics['overall']['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
