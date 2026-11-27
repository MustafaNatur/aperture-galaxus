import py7zr
from huggingface_hub import HfApi, snapshot_download

RUN_REPO = os.environ.get("RUN_REPO", "mi11ion/aperture-lora-runs")
RUN_NAME = os.environ.get("RUN_NAME", "ensemble")
# RUNS: comma list of repo/run_name[@TOKEN_ENV] (fold models live in different accounts); default RUN_REPO/RUN_NAME.
RUNS = [item for item in os.environ.get("RUNS", f"{RUN_REPO}/{RUN_NAME}").split(",") if item]
PARTS = os.environ.get("PARTS", "dev").split(",")
OUT = Path("/root/final_out")
OUT.mkdir(parents=True, exist_ok=True)
started_all = time.time()

model_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir="/root/apertus8b")
run_dirs = []
for k, item in enumerate(RUNS):
    path, _, token_env = item.partition("@")
    parts = path.split("/")
    repo, name = "/".join(parts[:2]), "/".join(parts[2:])  # owner/repo, then the run folder (may be nested: run/epoch1)
    local = Path(snapshot_download(repo, allow_patterns=[f"{name}/*"], local_dir=f"/root/runs/{k}",
                                   token=os.environ.get(token_env) if token_env else None)) / name
    run_dirs.append(local)
print("models:", [str(d) for d in run_dirs], flush=True)
if "final" in PARTS:
    final_dir = DATA_DIR / "final"
    if not (final_dir / "final.csv").exists():
        with py7zr.SevenZipFile(DATA_DIR / "final_encrypted.bin", password=os.environ["PASSPHRASE"]) as archive:
            archive.extractall(final_dir)
    print("final images:", len(read_part(final_dir / "final.csv")), flush=True)

timings = {}
for part in PARTS:
    csv = DATA_DIR / "dev.csv" if part == "dev" else DATA_DIR / "final" / "final.csv"
    t0 = time.time()
    predict_main(model_dir, csv, run_dirs, OUT, postproc=os.environ.get("POSTPROC") or None)
    timings[part] = round(time.time() - t0)
    TOKENS.clear()
    OCR_TEXT.clear()
    EXTRA_IDS.clear()
print("seconds per part (end to end incl. model load):", timings, flush=True)

api = HfApi()
api.create_repo(RUN_REPO, private=True, exist_ok=True)
api.upload_folder(folder_path=str(OUT), repo_id=RUN_REPO, path_in_repo=f"{RUN_NAME}/predictions_{time.strftime('%d%H%M')}")
print("uploaded predictions; total", round(time.time() - started_all), "s")
