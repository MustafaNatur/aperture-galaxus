from huggingface_hub import HfApi, snapshot_download

RUN_REPO = os.environ.get("RUN_REPO", "mi11ion/aperture-lora-runs")
RUN_NAME = os.environ.get("RUN_NAME", time.strftime("run-%H%M"))
model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/root/apertus8b")
if os.environ.get("TOKENS_KERNEL"):
    from kaggle.api.kaggle_api_extended import KaggleApi

    default_token = os.environ.get("KAGGLE_API_TOKEN", "")
    tokens_dir = Path("/root/tokens_out")
    for kernel in os.environ["TOKENS_KERNEL"].split(","):
        owner = kernel.split("/")[0]
        os.environ["KAGGLE_API_TOKEN"] = os.environ.get(f"KAGGLE_TOKEN_{owner.upper()}", default_token)
        kaggle_api = KaggleApi()
        kaggle_api.authenticate()
        for attempt in range(90):
            status = str(kaggle_api.kernels_status(kernel))
            if "COMPLETE" in status.upper():
                break
            if "ERROR" in status.upper() or "CANCEL" in status.upper():
                raise RuntimeError(f"{kernel}: {status}")
            print(f"waiting for {kernel}: {status}", flush=True)
            time.sleep(60)
        target = tokens_dir / kernel.split("/")[-1]
        kaggle_api.kernels_output(kernel, path=str(target))
        print(f"{len(list(target.rglob('*.npz')))} token shards from {kernel}", flush=True)
    os.environ["KAGGLE_API_TOKEN"] = default_token
    TOKENS_DIR = str(tokens_dir)
if os.environ.get("OCR_KERNEL"):
    from kaggle.api.kaggle_api_extended import KaggleApi

    default_token = os.environ.get("KAGGLE_API_TOKEN", "")
    ocr_dir = Path("/root/ocr_out")
    for kernel in os.environ["OCR_KERNEL"].split(","):
        owner = kernel.split("/")[0]
        os.environ["KAGGLE_API_TOKEN"] = os.environ.get(f"KAGGLE_TOKEN_{owner.upper()}", default_token)
        kaggle_api = KaggleApi()
        kaggle_api.authenticate()
        kaggle_api.kernels_output(kernel, path=str(ocr_dir / kernel.split("/")[-1]))
    os.environ["KAGGLE_API_TOKEN"] = default_token
    OCR_DIR = str(ocr_dir)
    print("OCR files:", [p.name for p in ocr_dir.rglob("*.json")], flush=True)
if os.environ.get("PSEUDO_HF"):
    # PSEUDO_HF=repo:path/in/repo.npz[@TOKEN_ENV] -> the teacher's soft targets for self-training on dev
    from huggingface_hub import hf_hub_download

    spec, _, token_env = os.environ["PSEUDO_HF"].partition("@")
    repo, path_in_repo = spec.split(":", 1)
    PSEUDO_FILE = hf_hub_download(repo, path_in_repo, token=os.environ.get(token_env) if token_env else None)
    print("teacher file:", PSEUDO_FILE, flush=True)
if os.environ.get("TOKENS_HF"):
    tokens_dir = Path(TOKENS_DIR) if TOKENS_DIR else Path("/root/tokens_out")
    for item in os.environ["TOKENS_HF"].split(","):
        repo, token_env = item.split("@")
        snapshot_download(repo, repo_type="dataset", local_dir=str(tokens_dir / repo.replace("/", "_")),
                          token=os.environ.get(token_env))
        print(f"token shards from HF {repo}: {len(list((tokens_dir / repo.replace('/', '_')).rglob('*.npz')))}", flush=True)
    TOKENS_DIR = str(tokens_dir)
api = HfApi()
api.create_repo(RUN_REPO, private=True, exist_ok=True)
ON_CHECKPOINT.append(lambda path: api.upload_folder(folder_path=str(path), repo_id=RUN_REPO, path_in_repo=f"{RUN_NAME}/{path.name}"))
main(model_dir)
api.upload_folder(folder_path=str(OUT_DIR), repo_id=RUN_REPO, path_in_repo=RUN_NAME)
print("uploaded to", RUN_REPO, RUN_NAME)
