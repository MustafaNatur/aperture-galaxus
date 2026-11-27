from huggingface_hub import HfApi, snapshot_download

RUN_REPO = os.environ.get("RUN_REPO", "mi11ion/aperture-lora-runs")
RUN_NAME = os.environ.get("RUN_NAME", time.strftime("run-%H%M"))
if os.environ.get("TOKENS_KERNEL"):
    tokens_dir = Path("/data/tokens_out")
    from kaggle.api.kaggle_api_extended import KaggleApi

    kaggle_api = KaggleApi()
    kaggle_api.authenticate()
    kaggle_api.kernels_output(os.environ["TOKENS_KERNEL"], path=str(tokens_dir))
    found = sorted(tokens_dir.rglob("*.npz"))
    print(f"{len(found)} token shards from {os.environ['TOKENS_KERNEL']}")
    TOKENS_DIR = str(found[0].parent)
model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/data/apertus8b")
main(model_dir)
api = HfApi()
api.create_repo(RUN_REPO, private=True, exist_ok=True)
api.upload_folder(folder_path=str(OUT_DIR), repo_id=RUN_REPO, path_in_repo=RUN_NAME)
print("uploaded to", RUN_REPO, RUN_NAME)
