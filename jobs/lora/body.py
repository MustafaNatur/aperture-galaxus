from huggingface_hub import HfApi, snapshot_download

RUN_REPO = os.environ.get("RUN_REPO", "mi11ion/aperture-lora-runs")
RUN_NAME = os.environ.get("RUN_NAME", time.strftime("run-%H%M"))
if os.environ.get("TOKENS_KERNEL"):
    from kaggle.api.kaggle_api_extended import KaggleApi

    kaggle_api = KaggleApi()
    kaggle_api.authenticate()
    tokens_dir = Path("/data/tokens_out")
    for kernel in os.environ["TOKENS_KERNEL"].split(","):
        target = tokens_dir / kernel.split("/")[-1]
        kaggle_api.kernels_output(kernel, path=str(target))
        print(f"{len(list(target.rglob('*.npz')))} token shards from {kernel}", flush=True)
    TOKENS_DIR = str(tokens_dir)
model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/data/apertus8b")
main(model_dir)
api = HfApi()
api.create_repo(RUN_REPO, private=True, exist_ok=True)
api.upload_folder(folder_path=str(OUT_DIR), repo_id=RUN_REPO, path_in_repo=RUN_NAME)
print("uploaded to", RUN_REPO, RUN_NAME)
