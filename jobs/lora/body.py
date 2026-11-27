from huggingface_hub import HfApi, snapshot_download

RUN_REPO = os.environ.get("RUN_REPO", "mi11ion/aperture-lora-runs")
RUN_NAME = os.environ.get("RUN_NAME", time.strftime("run-%H%M"))
model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/data/apertus8b")
main(model_dir)
api = HfApi()
api.create_repo(RUN_REPO, private=True, exist_ok=True)
api.upload_folder(folder_path=str(OUT_DIR), repo_id=RUN_REPO, path_in_repo=RUN_NAME)
print("uploaded to", RUN_REPO, RUN_NAME)
