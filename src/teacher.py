"""Build the self-training teacher: average the dev class probabilities of several runs (each run's chosen heads).

Usage: python src/teacher.py --runs <run_dir> [<run_dir> ...] --out data/teacher_dev.npz [--upload repo:path]
Each run dir holds dev_probs_<variant>.npz and holdout_score.json (best_heads), as written by train_lora.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from common import DIMENSIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--upload", default="", help="repo:path_in_repo (model repo, private)")
    args = parser.parse_args()
    ids, total = None, None
    for run in map(Path, args.runs):
        variant = json.load(open(run / "holdout_score.json"))["best_heads"]
        probs = np.load(run / f"dev_probs_{variant}.npz")
        order = probs["ids"].tolist()
        if ids is None:
            ids, total = order, {d: probs[d].astype(np.float64) for d in DIMENSIONS}
        else:
            position = {image_id: i for i, image_id in enumerate(order)}
            index = [position[i] for i in ids]
            for d in DIMENSIONS:
                total[d] += probs[d][index]
        print(f"{run.name}: {variant}, {len(order)} dev images")
    teacher = {d: (total[d] / len(args.runs)).astype(np.float32) for d in DIMENSIONS}
    np.savez(args.out, ids=np.array(ids), **teacher)
    for d in DIMENSIONS:
        confident = (teacher[d].max(1) >= 0.5).mean()
        print(f"{d}: {confident:.1%} of dev cells with teacher confidence >= 0.5")
    if args.upload:
        from huggingface_hub import HfApi

        repo, path_in_repo = args.upload.split(":", 1)
        api = HfApi()
        api.create_repo(repo, private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=args.out, path_in_repo=path_in_repo, repo_id=repo)
        print("uploaded to", args.upload)


if __name__ == "__main__":
    main()
