"""Build a Kaggle submission from prediction files.

Usage: python src/submit.py --dev runs/<x>_dev.jsonl [--final runs/<x>_final.jsonl] --out data/submission.csv

Rows without a prediction keep the constant answer of sample_submission.csv, as the organisers require for the final
rows before Saturday 13:00. The file is validated like Kaggle does: same ids in the same order, valid classes only.
"""

import argparse

import pandas as pd

from common import CLASSES, DATA_DIR, DIMENSIONS, read_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", required=True)
    parser.add_argument("--final", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype=str, keep_default_na=False)
    answers = {**read_jsonl(args.dev), **(read_jsonl(args.final) if args.final else {})}
    answers = {k: v for k, v in answers.items() if v}
    submission = sample.set_index("image_id")
    ids = [image_id for image_id in submission.index if image_id in answers]
    for dimension in DIMENSIONS:
        submission.loc[ids, dimension] = [answers[i][dimension] for i in ids]
    submission = submission.reset_index()

    assert submission["image_id"].tolist() == sample["image_id"].tolist()
    for dimension in DIMENSIONS:
        assert submission[dimension].isin(CLASSES[dimension]).all(), f"{dimension}: empty cell or unknown class"
    dev_ids = set(pd.read_csv(DATA_DIR / "dev.csv", dtype=str)["image_id"])
    if args.final:
        # The final file must cover every final image: a truncated run (e.g. a leftover PREDICT_LIMIT) would otherwise
        # silently fall back to the constant answers of the sample submission.
        missing = [i for i in sample["image_id"] if i not in dev_ids and i not in answers]
        assert not missing, f"{len(missing)} final images have no prediction"
    n_dev = sum(i in dev_ids for i in ids)
    submission.to_csv(args.out, index=False)
    print(f"{args.out}: {n_dev}/{len(dev_ids)} dev rows predicted, {len(ids) - n_dev} final rows predicted, "
          f"{len(submission)} rows total")


if __name__ == "__main__":
    main()
