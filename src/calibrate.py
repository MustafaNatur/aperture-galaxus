"""Per-class logit biases for macro F1 on saved probabilities (runs locally, no GPU).

Usage: python src/calibrate.py --run <dir with holdout_probs.npz [dev_probs.npz final_probs.npz]> [--tag name]

- Honest estimate: 2-fold cross-fitting on the holdout, split by product. Biases are fitted on one half and scored
  on the other, so the reported gain is never measured on the rows it was fitted on.
- Biases fitted on the whole holdout are saved to <run>/biases.json and applied to dev/final probabilities if they
  exist (written as <part>_calibrated.jsonl).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from common import CLASSES, DIMENSIONS, frozen_split, score_predictions
from heads import human_targets, tune_bias


def load_probs(path):
    data = np.load(path)
    return data["ids"].tolist(), {d: data[d] for d in DIMENSIONS}


def biased_answers(ids, probs, biases):
    return {
        image_id: {d: CLASSES[d][int((np.log(probs[d][i] + 1e-9) + biases[d]).argmax())] for d in DIMENSIONS}
        for i, image_id in enumerate(ids)
    }


def fit_biases(rows, probs, index):
    biases = {}
    for d in DIMENSIONS:
        mask, y = human_targets(rows, d)
        keep = np.array([i for i in index if mask[i]])
        if len(keep) == 0:
            biases[d] = np.zeros(len(CLASSES[d]))
            continue
        biases[d], _ = tune_bias(probs[d][keep], y[keep], len(CLASSES[d]))
    return biases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    run = Path(args.run)
    tag = args.tag or run.name

    _, holdout_rows = frozen_split()
    ids, probs = load_probs(run / "holdout_probs.npz")
    rows = holdout_rows.set_index("image_id").loc[ids].reset_index()
    zero = {d: np.zeros(len(CLASSES[d])) for d in DIMENSIONS}
    score_predictions(rows, biased_answers(ids, probs, zero), f"{tag} raw argmax")

    crossfit = {}
    for fit_index, eval_index in GroupKFold(2).split(rows, groups=rows["product_id"]):
        biases = fit_biases(rows, probs, fit_index)
        part = biased_answers([ids[i] for i in eval_index], {d: probs[d][eval_index] for d in DIMENSIONS}, biases)
        crossfit.update(part)
    score_predictions(rows, crossfit, f"{tag} bias-tuned, 2-fold cross-fitted on holdout (honest)")

    biases = fit_biases(rows, probs, np.arange(len(rows)))
    json.dump({d: biases[d].tolist() for d in DIMENSIONS}, open(run / "biases.json", "w"), indent=1)
    for part in ("dev", "final"):
        path = run / f"{part}_probs.npz"
        if path.exists():
            part_ids, part_probs = load_probs(path)
            with open(run / f"{part}_calibrated.jsonl", "w") as out:
                for image_id, answer in biased_answers(part_ids, part_probs, biases).items():
                    out.write(json.dumps({"image_id": image_id, "answer": answer}) + "\n")
            print(f"wrote {run / f'{part}_calibrated.jsonl'}")


if __name__ == "__main__":
    main()
