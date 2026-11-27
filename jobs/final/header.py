# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.6",
#   "transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4",
#   "accelerate",
#   "peft>=0.15",
#   "pandas>=2.1",
#   "pillow",
#   "numpy",
#   "kaggle>=2.0",
#   "six",
#   "huggingface_hub",
#   "py7zr",
#   "easyocr",
#   "scikit-learn",
#   "torchao",
# ]
# ///
import os

# Before torch loads: avoids fragmentation OOMs on long-sequence batches (run 2B died at 134 GB allocated).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import os
import subprocess
import sys
import zipfile
from pathlib import Path

DATA = Path("/root/galaxus")
if not (DATA / "train.csv").exists():
    DATA.mkdir(parents=True, exist_ok=True)
    from kaggle.api.kaggle_api_extended import KaggleApi

    kaggle_api = KaggleApi()
    kaggle_api.authenticate()
    kaggle_api.competition_download_files("hackapertus-galaxus", path=str(DATA), quiet=True)
    for archive in DATA.glob("*.zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA)
        archive.unlink()
os.environ["GALAXUS_DATA"] = str(DATA)
os.environ.setdefault("GALAXUS_WORK", "/root/work")
