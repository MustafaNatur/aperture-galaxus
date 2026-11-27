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
from postprocess import constrain, finalize, product_pool


def class_priors(train_rows):
    """Class frequencies among human train labels, per dimension (for logit adjustment)."""
    priors = {}
    for d in DIMENSIONS:
        mask, y = human_targets(train_rows, d)
        counts = np.bincount(y[mask], minlength=len(CLASSES[d])).astype(float) + 1.0
        priors[d] = counts / counts.sum()
    return priors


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


def fit_pool(rows, probs, index, grid=(0.0, 0.25, 0.5, 1.0)):
    """Per-dimension product-pooling weight, chosen for macro F1 on the given rows (groups stay inside a fold)."""
    from sklearn.metrics import f1_score

    pids = rows["product_id"].tolist()
    sub_rows = rows.iloc[index].reset_index(drop=True)
    sub = {d: probs[d][index] for d in DIMENSIONS}
    weights = {}
    for d in DIMENSIONS:
        mask, y = human_targets(sub_rows, d)
        if mask.sum() == 0:
            weights[d] = 0.0
            continue
        labels = sorted(set(y[mask].tolist()))
        best_w, best = 0.0, -1.0
        for w in grid:
            pooled = product_pool({d: sub[d], **{o: sub[o] for o in DIMENSIONS if o != d}}, [pids[i] for i in index], {d: w})[d]
            score = f1_score(y[mask], pooled[mask].argmax(1), average="macro", labels=labels)
            if score > best + 1e-9:
                best_w, best = w, score
        weights[d] = best_w
    return weights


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

    # Rows are looked up by id in train.csv, so a fold run (validation = one of K folds) and a frozen-holdout run
    # are handled the same way; class priors come from the rows the model was trained on (the complement).
    ids, probs = load_probs(run / "holdout_probs.npz")
    labeled = read_part(DATA_DIR / "train.csv")
    rows = labeled.set_index("image_id").loc[ids].reset_index()
    train_complement = labeled[~labeled["image_id"].isin(set(ids))].reset_index(drop=True)
    zero = {d: np.zeros(len(CLASSES[d])) for d in DIMENSIONS}
    score_predictions(rows, biased_answers(ids, probs, zero), f"{tag} raw argmax")

    # A full out-of-fold run covers all of train.csv, so there is no complement: use the labelled rows themselves.
    priors = class_priors(train_complement if len(train_complement) else rows)
    categories = rows["category"].tolist()
    folds = list(GroupKFold(2).split(rows, groups=rows["product_id"]))
    results = {}
    pids = rows["product_id"].tolist()
    fold_pool = {k: fit_pool(rows, probs, fit_index) for k, (fit_index, _) in enumerate(folds)}
    for pool in (False, True):
      for constraints in (False, True):
        for method in ("raw", "bias", "tau"):
            answers = {}
            for k, (fit_index, eval_index) in enumerate(folds):
                pooled = product_pool(probs, pids, fold_pool[k]) if pool else probs
                source = constrain(pooled, categories) if constraints else pooled
                config = {"constraints": False, "method": method, "priors": {d: priors[d].tolist() for d in DIMENSIONS}}
                if method == "bias":
                    config["biases"] = {d: v.tolist() for d, v in fit_biases(rows, source, fit_index).items()}
                if method == "tau":
                    config["taus"] = fit_taus(rows, source, priors, fit_index)
                sub = {d: source[d][eval_index] for d in DIMENSIONS}
                answers.update(finalize([ids[i] for i in eval_index], sub, [categories[i] for i in eval_index], config))
            label = f"{method}{' + constraints' if constraints else ''}{' + product pooling' if pool else ''}"
            metrics = score_predictions(rows, answers, f"{tag} {label}, 2-fold cross-fitted on holdout (honest)")
            results[(pool, constraints, method)] = metrics["overall"]["f1_macro"]
    (pool, constraints, method), best = max(results.items(), key=lambda kv: kv[1])
    print("cross-fitted macro-F1:", {f"{m}{'+c' if c else ''}{'+p' if p else ''}": round(v, 4) for (p, c, m), v in results.items()})
    print(f"chosen: method={method}, constraints={constraints}, product pooling={pool} ({best:.4f})")
    pool_weights = fit_pool(rows, probs, np.arange(len(rows))) if pool else {}
    pooled = product_pool(probs, pids, pool_weights) if pool else probs
    source = constrain(pooled, categories) if constraints else pooled
    config = {"constraints": constraints, "method": method, "pool": pool_weights, "priors": {d: priors[d].tolist() for d in DIMENSIONS},
              "crossfit_macro_f1": {f"{m}{'+c' if c else ''}{'+p' if p else ''}": v for (p, c, m), v in results.items()}}
    if method == "bias":
        config["biases"] = {d: v.tolist() for d, v in fit_biases(rows, source, np.arange(len(rows))).items()}
    if method == "tau":
        config["taus"] = fit_taus(rows, source, priors, np.arange(len(rows)))
    json.dump(config, open(run / "postproc.json", "w"), indent=1)

    for part in ("dev", "final"):
        path = run / f"{part}_probs.npz"
        if path.exists():
            part_ids, part_probs = load_probs(path)
            csv = DATA_DIR / "dev.csv" if part == "dev" else DATA_DIR / "final" / "final.csv"
            meta = read_part(csv).set_index("image_id").loc[part_ids]
            with open(run / f"{part}_calibrated.jsonl", "w") as out:
                for image_id, answer in finalize(part_ids, part_probs, meta["category"].tolist(), config, meta["product_id"].tolist()).items():
                    out.write(json.dumps({"image_id": image_id, "answer": answer}) + "\n")
            print(f"wrote {run / f'{part}_calibrated.jsonl'}")


if __name__ == "__main__":
    main()
