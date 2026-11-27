import json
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

FINAL_SHA256 = "4b37a260c9fcc0325e8ee43ec5db1519dea7ff6ced0d918fb691c1c563506465"  # from the competition README
archive_path = DATA_DIR / "final_encrypted.bin"
if ("final" in PARTS or os.environ.get("CHECK_FINAL") == "1") and not archive_path.exists():
    raise SystemExit(f"{archive_path} is missing")
if "final" in PARTS and os.environ.get("PREDICT_LIMIT"):
    raise SystemExit("PREDICT_LIMIT is set: it would truncate the final predictions")
if archive_path.exists():
    import hashlib

    digest = hashlib.sha256()
    with open(archive_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    print("final_encrypted.bin sha256", digest.hexdigest(), "OK" if digest.hexdigest() == FINAL_SHA256 else "MISMATCH", flush=True)
    if digest.hexdigest() != FINAL_SHA256:
        raise SystemExit("final_encrypted.bin does not match the published SHA-256")
if os.environ.get("CHECK_FINAL") == "1":
    # Dry check before the passphrase exists: the archive must open and ask for a password.
    try:
        with py7zr.SevenZipFile(archive_path) as archive:
            print("archive opened without a password, entries:", archive.getnames()[:5], flush=True)
    except py7zr.exceptions.PasswordRequired as error:
        print("archive needs the passphrase as expected:", type(error).__name__, flush=True)
    raise SystemExit(0)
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
if os.environ.get("ENSEMBLE_WEIGHTS_HF"):
    # ENSEMBLE_WEIGHTS_HF=repo:path.json[@TOKEN_ENV] -> per-dimension member weights fitted on out-of-fold predictions
    spec, _, token_env = os.environ["ENSEMBLE_WEIGHTS_HF"].partition("@")
    repo, path_in_repo = spec.split(":", 1)
    from huggingface_hub import hf_hub_download

    os.environ["ENSEMBLE_WEIGHTS"] = hf_hub_download(repo, path_in_repo, token=os.environ.get(token_env) if token_env else None)
    print("ensemble weights:", json.load(open(os.environ["ENSEMBLE_WEIGHTS"]))["weights"], flush=True)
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
