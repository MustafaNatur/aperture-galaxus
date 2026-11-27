"""Classification heads on Apertus features: one linear softmax head per dimension.

Usage: python src/heads.py --feats <dir with *.npz> [--pca 1024] [--C 1.0] [--tag name]

- Trains on train features with human labels only (prelabels are never used as targets).
- Out-of-fold probabilities on train (5 folds grouped by product) fit one additive bias per class that maximises
  macro F1; the holdout is never used for fitting, only for the reported score.
- Writes runs/<tag>_holdout.jsonl and appends the metric.py output to runs/scores.log.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import CLASSES, DIMENSIONS, MIRRORED_PERSPECTIVES, RUNS_DIR, frozen_split, score_predictions


def load_feats(feat_dir, part):
    """ids and features of one part, from its shards."""
    ids, xs = [], []
    for path in sorted(Path(feat_dir).glob(f"{part}_*.npz")):
        shard = np.load(path)
        ids.extend(shard["ids"].tolist())
        xs.append(shard["x"].astype(np.float32))
    return ids, (np.concatenate(xs) if xs else np.zeros((0, 0), np.float32))


def human_targets(rows, dimension):
    """Index mask and class indices of the human-labelled cells of one dimension."""
    classes = CLASSES[dimension]
    mask = (rows[f"{dimension}_source"] == "human").to_numpy()
    y = np.array([classes.index(v) if v in classes else -1 for v in rows[dimension]])
    return mask & (y >= 0), y


def tune_bias(probabilities, y, n_classes, rounds=3):
    """Per-class additive log-bias that maximises macro F1 on out-of-fold probabilities."""
    log_p = np.log(probabilities + 1e-9)
    bias = np.zeros(n_classes)
    grid = np.linspace(-3, 3, 25)
    best = f1_score(y, (log_p + bias).argmax(1), average="macro", labels=range(n_classes))
    for _ in range(rounds):
        for c in range(n_classes):
            for value in grid:
                trial = bias.copy()
                trial[c] = value
                score = f1_score(y, (log_p + trial).argmax(1), average="macro", labels=range(n_classes))
                if score > best + 1e-6:
                    best, bias = score, trial
    return bias, best


def make_model(C):
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feats", required=True)
    parser.add_argument("--pca", type=int, default=1024)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("--mirror", action="store_true", help="add mirrored train images with swapped left/right perspective")
    parser.add_argument("--tag", default="heads")
    parser.add_argument("--predict", nargs="*", default=[], help="parts to predict after refitting on train + holdout, e.g. dev final")
    args = parser.parse_args()

    train_rows, holdout_rows = frozen_split()
    train_ids, x_train = load_feats(args.feats, "train")
    holdout_ids, x_holdout = load_feats(args.feats, "holdout")
    extra = {part: load_feats(args.feats, part) for part in args.predict}
    by_id = train_rows.set_index("image_id")
    train_rows = by_id.loc[train_ids].reset_index()
    if args.mirror:
        mirror_ids, x_mirror = load_feats(args.feats, "trainmirror")
        if mirror_ids:
            mirrored = by_id.loc[[i[:-2] for i in mirror_ids]].reset_index()
            mirrored["perspective"] = mirrored["perspective"].map(MIRRORED_PERSPECTIVES)
            mirrored["image_id"] = mirror_ids
            train_rows = __import__("pandas").concat([train_rows, mirrored], ignore_index=True)
            x_train = np.concatenate([x_train, x_mirror])
            print(f"added {len(mirror_ids)} mirrored train images")
    holdout_rows = holdout_rows.set_index("image_id").loc[holdout_ids].reset_index()
    print(f"train {len(train_ids)} | holdout {len(holdout_ids)} | feature dim {x_train.shape[1]}")

    scaler = StandardScaler().fit(x_train)
    x_train, x_holdout = scaler.transform(x_train), scaler.transform(x_holdout)
    extra = {part: (ids, scaler.transform(x)) for part, (ids, x) in extra.items()}
    if args.pca and args.pca < x_train.shape[1]:
        pca = PCA(n_components=min(args.pca, len(x_train) - 1), random_state=0).fit(x_train)
        x_train, x_holdout = pca.transform(x_train), pca.transform(x_holdout)
        extra = {part: (ids, pca.transform(x)) for part, (ids, x) in extra.items()}

    groups = train_rows["product_id"].to_numpy()
    is_mirror = train_rows["image_id"].str.endswith("_m").to_numpy()
    answers = {image_id: {} for image_id in holdout_ids}
    extra_answers = {part: {image_id: {} for image_id in ids} for part, (ids, _) in extra.items()}
    holdout_mask = {d: human_targets(holdout_rows, d) for d in DIMENSIONS}
    report = {}
    for dimension in DIMENSIONS:
        classes = CLASSES[dimension]
        mask, y = human_targets(train_rows, dimension)
        xd, yd, gd, md = x_train[mask], y[mask], groups[mask], is_mirror[mask]
        present = sorted(set(yd[~md].tolist()))
        oof = np.zeros((len(yd), len(classes)))
        for fold_train, fold_test in GroupKFold(5).split(xd, yd, gd):
            model = make_model(args.C).fit(xd[fold_train], yd[fold_train])
            oof[np.ix_(fold_test, model.classes_)] = model.predict_proba(xd[fold_test])
        real = ~md
        raw_oof = f1_score(yd[real], oof[real].argmax(1), average="macro", labels=present)
        bias = np.zeros(len(classes))
        if not args.no_bias:
            bias, _ = tune_bias(oof[real], yd[real], len(classes))
        tuned_oof = f1_score(yd[real], (np.log(oof[real] + 1e-9) + bias).argmax(1), average="macro", labels=present)
        model = make_model(args.C).fit(xd, yd)
        probabilities = np.zeros((len(x_holdout), len(classes)))
        probabilities[:, model.classes_] = model.predict_proba(x_holdout)
        predicted = (np.log(probabilities + 1e-9) + bias).argmax(1)
        for image_id, index in zip(holdout_ids, predicted):
            answers[image_id][dimension] = classes[index]
        if extra:
            hmask, hy = holdout_mask[dimension]
            full = make_model(args.C).fit(np.concatenate([xd, x_holdout[hmask]]), np.concatenate([yd, hy[hmask]]))
            for part, (ids, x) in extra.items():
                p_extra = np.zeros((len(x), len(classes)))
                p_extra[:, full.classes_] = full.predict_proba(x)
                for image_id, index in zip(ids, (np.log(p_extra + 1e-9) + bias).argmax(1)):
                    extra_answers[part][image_id][dimension] = classes[index]
        report[dimension] = {"n_train": int(mask.sum()), "oof_f1_raw": round(raw_oof, 4), "oof_f1_tuned": round(tuned_oof, 4)}
        print(dimension, report[dimension], flush=True)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with (RUNS_DIR / f"{args.tag}_holdout.jsonl").open("w") as out:
        for image_id in holdout_ids:
            out.write(json.dumps({"image_id": image_id, "answer": answers[image_id]}) + "\n")
    for part, part_answers in extra_answers.items():
        with (RUNS_DIR / f"{args.tag}_{part}.jsonl").open("w") as out:
            for image_id, answer in part_answers.items():
                out.write(json.dumps({"image_id": image_id, "answer": answer}) + "\n")
        print(f"wrote {RUNS_DIR / f'{args.tag}_{part}.jsonl'} ({len(part_answers)} images)")
    score_predictions(holdout_rows, answers, f"{args.tag} (pca {args.pca}, C {args.C}, bias {not args.no_bias}) | oof {json.dumps(report)}")


if __name__ == "__main__":
    main()
