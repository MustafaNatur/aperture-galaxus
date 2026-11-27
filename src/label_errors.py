"""Suspected train label errors, for the Galaxus bonus list (image_id, dimension, label, suggested_label).

Two modes, both reading train.csv and writing only under data/label_audit/ (gitignored):

  python src/label_errors.py --feats <dir with *.npz>      # confident learning on out-of-fold head probabilities
  python src/label_errors.py --consistency                 # product-consistency checks, no model needed

Confident learning (in the spirit of cleanlab's find_label_issues, numpy/sklearn only):
- Out-of-fold probabilities per dimension, fitted as in heads.py: StandardScaler + PCA, one balanced logistic regression,
  5-fold GroupKFold by product, on human-labelled cells only. All labelled images are used (train and holdout parts).
- Per-class threshold t_j = mean predicted probability of class j over the cells labelled j (its self-confidence).
- A cell labelled y is flagged when the most probable class j* among those with p_j >= t_j differs from y and the given
  label is unlikely: p_y < t_y and p_y <= --max-given. Candidates are ranked by margin p_j* - p_y.
- --probs adds external out-of-sample probabilities, e.g. the LoRA holdout_probs.npz written by predict.py (ids plus one
  array per dimension, columns in CLASSES order); they are averaged with the head OOF on the images they cover.

Consistency checks (rows sharing product_id are images of one product):
- lang_pair: one product, two human text_language labels that are different real languages, on images whose subject
  and text_classification agree. Suggests the language that wins the guideline's tie rule (German, English, French,
  Italian, Dutch) for the other image. Score: 1.0 if the two images are near-duplicates (dHash Hamming <= 10), 0.6 if
  the perspective also agrees, else 0.3. One row per cell, partners listed in detail.
- dhash_pair: two images of one product whose 8x8 dHash differs in at most --max-hamming bits (hash 0, near-uniform
  hashes and hashes seen in more than --common images excluded) but whose human subject, background or perspective
  differ. The suggestion is the label of the other image; with three or more near-duplicates, the majority. A
  front/back perspective swap (front_head_on vs back_head_on and so on) is demoted: an 8x8 dHash cannot tell the
  front of a garment from its back.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, DATA_DIR, DIMENSIONS, WORK_DIR, read_part  # noqa: E402

AUDIT_DIR = WORK_DIR / "label_audit"
HASH_FILE = WORK_DIR / "kout" / "dups" / "train_hashes.csv"
LANG_ORDER = ["German", "English", "French", "Italian", "Dutch"]
COLUMNS = ["image_id", "dimension", "label", "suggested_label", "source", "score", "detail"]


# ---------------------------------------------------------------- confident learning

def out_of_fold(x, rows, pca_dim, C, folds, seed):
    """{dimension: (row index, given class index, oof probabilities)} for the human-labelled cells."""
    from sklearn.decomposition import PCA
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    from heads import human_targets, make_model

    x = StandardScaler().fit_transform(x)
    if pca_dim and pca_dim < x.shape[1]:
        x = PCA(n_components=min(pca_dim, len(x) - 1), random_state=seed).fit_transform(x)
    groups = rows["product_id"].to_numpy()
    result = {}
    for dimension in DIMENSIONS:
        n_classes = len(CLASSES[dimension])
        mask, y = human_targets(rows, dimension)
        index = np.flatnonzero(mask)
        xd, yd, gd = x[index], y[index], groups[index]
        oof = np.zeros((len(yd), n_classes))
        for fold_train, fold_test in GroupKFold(folds).split(xd, yd, gd):
            model = make_model(C).fit(xd[fold_train], yd[fold_train])
            oof[np.ix_(fold_test, model.classes_)] = model.predict_proba(xd[fold_test])
        result[dimension] = (index, yd, oof)
        print(f"oof {dimension}: {len(yd)} cells, accuracy {np.mean(oof.argmax(1) == yd):.3f}", flush=True)
    return result


def class_thresholds(probabilities, y, n_classes, min_count):
    """Mean self-confidence per class; classes with fewer than min_count labels get threshold 1 (never suggested)."""
    thresholds = np.ones(n_classes)
    for c in range(n_classes):
        members = y == c
        if members.sum() >= min_count:
            thresholds[c] = probabilities[members, c].mean()
    return thresholds


def find_issues(probabilities, y, thresholds, max_given):
    """Flag mask, suggested class and margin per cell (confident-joint off-diagonal with a low given-label prob)."""
    above = probabilities >= thresholds[None, :]
    masked = np.where(above, probabilities, -1.0)
    suggested = masked.argmax(1)
    has_confident = above.any(1)
    p_given = probabilities[np.arange(len(y)), y]
    p_suggested = probabilities[np.arange(len(y)), suggested]
    flag = has_confident & (suggested != y) & (p_given < thresholds[y]) & (p_given <= max_given)
    return flag, suggested, p_suggested - p_given, p_given, p_suggested


def confident_joint_estimate(probabilities, y, thresholds):
    """Cells in the off-diagonal of the confident joint, cleanlab's rough count of label issues (no p_y filter)."""
    above = probabilities >= thresholds[None, :]
    suggested = np.where(above, probabilities, -1.0).argmax(1)
    return int((above.any(1) & (suggested != y)).sum())


def load_external_probs(path):
    """{dimension: {image_id: probability vector}} from a predict.py-style npz (ids, one array per dimension)."""
    shard = np.load(path)
    ids = shard["ids"].tolist()
    table = {}
    for dimension in DIMENSIONS:
        if dimension in shard.files:
            probs = shard[dimension].astype(np.float64)
            assert probs.shape == (len(ids), len(CLASSES[dimension])), f"{dimension}: shape {probs.shape}"
            table[dimension] = dict(zip(ids, probs / probs.sum(1, keepdims=True).clip(1e-9)))
    return table


def run_confident_learning(args):
    from heads import human_targets, load_feats

    rows = read_part(DATA_DIR / "train.csv")
    ids, xs = [], []
    for part in args.parts.split(","):
        part_ids, part_x = load_feats(args.feats, part)
        if part_ids:
            ids.extend(part_ids)
            xs.append(part_x)
    if not ids:
        sys.exit(f"no features found under {args.feats} for parts {args.parts}")
    x = np.concatenate(xs)
    keep = [i for i, image_id in enumerate(ids) if not image_id.endswith("_m")]  # mirrored copies are not train rows
    x, ids = x[keep], [ids[i] for i in keep]
    rows = rows.set_index("image_id").loc[ids].reset_index()
    print(f"{len(ids)} labelled images with features, dim {x.shape[1]}")

    oof = out_of_fold(x, rows, args.pca, args.C, args.folds, args.seed)
    external = load_external_probs(args.probs) if args.probs else {}
    by_id = {image_id: i for i, image_id in enumerate(ids)}

    found, summary = [], {}
    for dimension in DIMENSIONS:
        classes = CLASSES[dimension]
        index, y, probabilities = oof[dimension]
        probabilities = probabilities.copy()
        if dimension in external:
            # average with the head OOF on the covered cells; external images without features are skipped
            position = {row: k for k, row in enumerate(index)}
            for image_id, vector in external[dimension].items():
                k = position.get(by_id.get(image_id, -1))
                if k is not None:
                    probabilities[k] = (probabilities[k] + vector) / 2
        thresholds = class_thresholds(probabilities, y, len(classes), args.min_class)
        flag, suggested, margin, p_given, p_suggested = find_issues(probabilities, y, thresholds, args.max_given)
        relevant = (rows[f"{dimension}_relevant"].to_numpy()[index] == "true")
        if not args.all_cells:
            flag &= relevant
        summary[dimension] = {
            "cells": int(len(y)),
            "confident_joint_offdiag": confident_joint_estimate(probabilities, y, thresholds),
            "flagged": int(flag.sum()),
            "thresholds": {c: round(float(t), 3) for c, t in zip(classes, thresholds)},
        }
        for k in np.flatnonzero(flag):
            row = rows.iloc[index[k]]
            found.append({
                "image_id": row["image_id"], "dimension": dimension, "label": classes[y[k]],
                "suggested_label": classes[suggested[k]], "source": "cl", "score": round(float(margin[k]), 4),
                "detail": f"p_label {p_given[k]:.3f} p_suggested {p_suggested[k]:.3f} "
                          f"t_suggested {thresholds[suggested[k]]:.3f} product {row['product_id']}",
            })

    out = pd.DataFrame(found, columns=COLUMNS).sort_values("score", ascending=False)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(args.out or AUDIT_DIR / "model_candidates.csv")
    out.to_csv(path, index=False)
    (path.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=1))
    for dimension, values in summary.items():
        print(f"{dimension:20} cells {values['cells']:5}  confident-joint off-diagonal {values['confident_joint_offdiag']:5}"
              f"  flagged {values['flagged']:4}")
    print(f"wrote {len(out)} candidates to {path}")
    if len(out):
        print(out.groupby(["dimension", "label", "suggested_label"]).size().sort_values(ascending=False).head(15).to_string())


# ---------------------------------------------------------------- consistency checks

def human(row, dimension):
    return row[dimension] if row[f"{dimension}_source"] == "human" else None


def language_pairs(rows, hashes):
    """Images of one product with a real-language label that loses the tie rule against a sibling on the same pack."""
    dh = dict(zip(hashes["image_id"], hashes["dhash"].map(int)))
    found = []
    real = set(LANG_ORDER) | {"other"}
    rank = {lang: i for i, lang in enumerate(LANG_ORDER + ["other"])}
    for product_id, group in rows.groupby("product_id"):
        records = [r for r in group.to_dict("records") if human(r, "text_language") in real]
        for i, a in enumerate(records):
            for b in records[i + 1:]:
                la, lb = a["text_language"], b["text_language"]
                if la == lb:
                    continue
                same = {d: human(a, d) is not None and human(a, d) == human(b, d)
                        for d in ("subject", "text_classification", "perspective")}
                if not (same["subject"] and same["text_classification"]):
                    continue
                winner, loser = (a, b) if rank[la] < rank[lb] else (b, a)
                hamming = popcount(dh.get(a["image_id"], 0) ^ dh.get(b["image_id"], 1 << 63))
                score = 1.0 if hamming <= 10 else 0.6 if same["perspective"] else 0.3
                found.append({
                    "image_id": loser["image_id"], "dimension": "text_language", "label": loser["text_language"],
                    "suggested_label": winner["text_language"], "source": "lang_pair", "score": score,
                    "detail": f"{winner['image_id']}(h{hamming})", "_product": product_id,
                    "_pair": "-".join(sorted({la, lb})), "_same_perspective": same["perspective"], "_hamming": hamming,
                })
    if not found:
        return found
    frame = pd.DataFrame(found).sort_values("score", ascending=False)
    merged = frame.groupby(["image_id", "dimension", "label", "suggested_label"], as_index=False).agg(
        source=("source", "first"), score=("score", "max"), partners=("detail", " ".join), _product=("_product", "first"),
        _pair=("_pair", "first"), _same_perspective=("_same_perspective", "max"), _hamming=("_hamming", "min"))
    merged["detail"] = "vs " + merged["partners"] + " same perspective " + merged["_same_perspective"].astype(str) \
        + " product " + merged["_product"]
    return merged.drop(columns="partners").to_dict("records")


def popcount(value):
    return bin(value).count("1")


def dhash_pairs(rows, hashes, max_hamming, common):
    """Near-duplicate images of one product with a different human subject, background or perspective."""
    rows = rows.merge(hashes[["image_id", "dhash"]], on="image_id", how="inner")
    rows["dh"] = rows["dhash"].map(int)
    counts = rows["dh"].value_counts()
    usable = (rows["dh"] != 0) & rows["dh"].map(lambda v: 6 <= popcount(v) <= 58) & rows["dh"].map(counts).le(common)
    rows = rows[usable]
    found = []
    for product_id, group in rows.groupby("product_id"):
        if len(group) < 2:
            continue
        records = group.to_dict("records")
        neighbours = defaultdict(list)
        for i, a in enumerate(records):
            for j, b in enumerate(records):
                if i != j and popcount(a["dh"] ^ b["dh"]) <= max_hamming:
                    neighbours[i].append(j)
        for i, js in neighbours.items():
            a = records[i]
            for dimension in ("subject", "background", "perspective"):
                mine = human(a, dimension)
                others = [human(records[j], dimension) for j in js]
                others = [o for o in others if o is not None]
                if mine is None or not others or all(o == mine for o in others):
                    continue
                votes = Counter(others)
                suggestion, n = votes.most_common(1)[0]
                if suggestion == mine:
                    continue
                cluster = len(others) + 1
                majority = n > Counter(others + [mine])[mine]  # others outvote this image
                hamming = min(popcount(a["dh"] ^ records[j]["dh"]) for j in js)
                front_back = dimension == "perspective" and {mine.split("_")[0], suggestion.split("_")[0]} == {"front", "back"}
                score = (1.0 if majority else 0.5) - hamming / 20 - (0.4 if front_back else 0)
                found.append({
                    "image_id": a["image_id"], "dimension": dimension, "label": mine, "suggested_label": suggestion,
                    "source": "dhash_pair", "score": round(score, 3),
                    "detail": f"{cluster} near-dups, min hamming {hamming}, majority {majority}, front/back {front_back}, "
                              f"vs {','.join(records[j]['image_id'] for j in js)} product {product_id}",
                    "_majority": majority, "_hamming": hamming, "_front_back": front_back,
                })
    return found


def run_consistency(args):
    rows = read_part(DATA_DIR / "train.csv")
    hashes = pd.read_csv(HASH_FILE, dtype=str)
    lang = pd.DataFrame(language_pairs(rows, hashes))
    dup = pd.DataFrame(dhash_pairs(rows, hashes, args.max_hamming, args.common))

    print("== lang_pair: different real languages, same product, same subject and text_classification")
    if len(lang):
        print(lang.groupby(["_pair", "_same_perspective"]).size().to_string())
        print(f"cells {len(lang)} | near-duplicate partner (h<=10) {int((lang['_hamming'] <= 10).sum())} | "
              f"same perspective {int(lang['_same_perspective'].sum())} | "
              f"German/French {int((lang['_pair'] == 'French-German').sum())}")
    print("== dhash_pair: near-duplicates within a product with a different label")
    if len(dup):
        print(dup.groupby(["dimension", "_majority", "_front_back"]).size().to_string())
        print("hamming of flagged cells:", dup["_hamming"].value_counts().sort_index().to_dict())

    out = pd.concat([lang, dup], ignore_index=True)
    out = out[COLUMNS].sort_values(["source", "score"], ascending=[True, False]) if len(out) else pd.DataFrame(columns=COLUMNS)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(args.out or AUDIT_DIR / "consistency_candidates.csv")
    out.to_csv(path, index=False)
    print(f"wrote {len(out)} candidates to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feats", help="directory with <part>_*.npz shards (ids, x)")
    parser.add_argument("--parts", default="train,holdout", help="feature parts that hold labelled train.csv images")
    parser.add_argument("--probs", help="optional jsonl of external out-of-sample probabilities (e.g. LoRA holdout)")
    parser.add_argument("--pca", type=int, default=1024)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-given", type=float, default=0.15, help="flag only if p(given label) is at most this")
    parser.add_argument("--min-class", type=int, default=10, help="never suggest classes with fewer labelled cells")
    parser.add_argument("--all-cells", action="store_true", help="also flag human cells that are not scored")
    parser.add_argument("--consistency", action="store_true", help="run the product-consistency checks instead")
    parser.add_argument("--max-hamming", type=int, default=4)
    parser.add_argument("--common", type=int, default=3, help="drop dHashes shared by more than this many images")
    parser.add_argument("--out", help="output csv; must stay under data/")
    args = parser.parse_args()
    if args.out and not Path(args.out).resolve().is_relative_to(WORK_DIR.resolve()):
        sys.exit("outputs with labels or ids go under data/ only")
    if args.consistency:
        run_consistency(args)
    elif args.feats:
        run_confident_learning(args)
    else:
        parser.error("give --feats or --consistency")


if __name__ == "__main__":
    main()
