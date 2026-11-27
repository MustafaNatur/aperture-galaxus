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

from common import CLASSES, DATA_DIR, DIMENSIONS, frozen_split, read_part, score_predictions
from heads import human_targets, tune_bias


NO_PERSON_SUBJECTS = {"accessories", "logo", "placeholder", "energy_label"}
FOOD_CATEGORY = "Beauty & Supermarket"


def class_priors(train_rows):
    """Class frequencies among human train labels, per dimension (for logit adjustment)."""
    priors = {}
    for d in DIMENSIONS:
        mask, y = human_targets(train_rows, d)
        counts = np.bincount(y[mask], minlength=len(CLASSES[d])).astype(float) + 1.0
        priors[d] = counts / counts.sum()
    return priors


def apply_constraints(probs, categories):
    """Guideline/data hard constraints, applied to probabilities before argmax (copies, rows aligned with categories)."""
    out = {d: probs[d].copy() for d in DIMENSIONS}
    tc, tl, subj, ind = (CLASSES[d] for d in ("text_classification", "text_language", "subject", "individuals"))
    not_food = np.array([c != FOOD_CATEGORY for c in categories])
    out["text_classification"][not_food, tc.index("nutritional_info")] = 0.0
    nutrition = out["text_classification"].argmax(1) == tc.index("nutritional_info")
    out["text_language"][nutrition, tl.index("none")] = 0.0
    no_person = np.isin(np.array(subj)[out["subject"].argmax(1)], list(NO_PERSON_SUBJECTS))
    out["individuals"][no_person, ind.index("individual_present")] = 0.0
    return out


def tau_answers(ids, probs, priors, taus):
    return {
        image_id: {d: CLASSES[d][int((np.log(probs[d][i] + 1e-9) - taus[d] * np.log(priors[d])).argmax())] for d in DIMENSIONS}
        for i, image_id in enumerate(ids)
    }


def fit_taus(rows, probs, priors, index, grid=np.linspace(0, 1.5, 16)):
    """One logit-adjustment strength per dimension, chosen for macro F1 on the given rows."""
    from sklearn.metrics import f1_score

    taus = {}
    for d in DIMENSIONS:
        mask, y = human_targets(rows, d)
        keep = np.array([i for i in index if mask[i]])
        if len(keep) == 0:
            taus[d] = 0.0
            continue
        labels = sorted(set(y[keep].tolist()))
        scores = [f1_score(y[keep], (np.log(probs[d][keep] + 1e-9) - t * np.log(priors[d])).argmax(1), average="macro", labels=labels) for t in grid]
        taus[d] = float(grid[int(np.argmax(scores))])
    return taus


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

    train_rows, _ = frozen_split()
    priors = class_priors(train_rows)
    constrained = apply_constraints(probs, rows["category"].tolist())
    score_predictions(rows, biased_answers(ids, constrained, zero), f"{tag} raw + hard constraints")
    folds = list(GroupKFold(2).split(rows, groups=rows["product_id"]))
    for label, source in (("", probs), (" + constraints", constrained)):
        crossfit_bias, crossfit_tau = {}, {}
        for fit_index, eval_index in folds:
            sub = {d: source[d][eval_index] for d in DIMENSIONS}
            eval_ids = [ids[i] for i in eval_index]
            crossfit_bias.update(biased_answers(eval_ids, sub, fit_biases(rows, source, fit_index)))
            crossfit_tau.update(tau_answers(eval_ids, sub, priors, fit_taus(rows, source, priors, fit_index)))
        score_predictions(rows, crossfit_bias, f"{tag} per-class bias{label}, 2-fold cross-fitted (honest)")
        score_predictions(rows, crossfit_tau, f"{tag} logit adjustment tau/dim{label}, 2-fold cross-fitted (honest)")
    taus = fit_taus(rows, constrained, priors, np.arange(len(rows)))
    json.dump(taus, open(run / "taus.json", "w"), indent=1)
    print("taus fitted on full holdout:", taus)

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
