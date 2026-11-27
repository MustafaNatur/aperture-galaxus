import argparse as _argparse
from huggingface_hub import HfApi, snapshot_download
from kaggle.api.kaggle_api_extended import KaggleApi

model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/root/apertus8b")
os.environ["KAGGLE_API_TOKEN"] = os.environ.get("KAGGLE_TOKEN_ROMANZHUZHGOV", os.environ.get("KAGGLE_API_TOKEN", ""))
kaggle_api = KaggleApi()
kaggle_api.authenticate()
kaggle_api.kernels_output("romanzhuzhgov/aperture-tokens-b", path="/root/tokcheck")
tokens_dir = str(sorted(Path("/root/tokcheck").rglob("*.npz"))[0].parent)
args = _argparse.Namespace(model_dir=model_dir, run="", csv=str(DATA_DIR / "train.csv"), n=300, variant_n=160, image_size=384,
                           encode_batches=[4, 8, 16], lm_batches=[1, 8, 16, 32], tokens_dir=tokens_dir, price=None,
                           budget=float(os.environ.get("BUDGET", "600")), out="/root/bench.json")
try:
    main(args)
finally:
    api = HfApi()
    repo = os.environ.get("RUN_REPO", "krp060/aperture-bench")
    api.create_repo(repo, private=True, exist_ok=True)
    if Path("/root/bench.json").exists():
        api.upload_file(path_or_fileobj="/root/bench.json", path_in_repo=f"bench_{time.strftime('%H%M')}.json", repo_id=repo)
        print(open("/root/bench.json").read())
