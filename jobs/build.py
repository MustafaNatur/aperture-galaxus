"""Build the self-contained HF Jobs scripts: each jobs/<name>/job.py = header (PEP 723 dependencies) + our src modules
(local imports stripped, `if __name__ == "__main__":` blocks cut) + the job body. Run: python jobs/build.py"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = r"common|zeroshot_api|features|heads|imagetokens|train_lora|predict|postprocess|ocr|synth|bench"
BUILDS = {
    "lora": (["common", "features", "imagetokens", "synth", "train_lora"], "jobs/lora/header.py"),
    "final": (["common", "features", "imagetokens", "synth", "train_lora", "postprocess", "ocr", "predict"], "jobs/final/header.py"),
    "encode": (["common", "imagetokens"], "jobs/lora/header.py"),
    "bench": (["common", "features", "imagetokens", "synth", "train_lora", "bench"], "jobs/lora/header.py"),
}


def strip(text):
    text = re.sub(rf"^from ({LOCAL})\b.*$", "", text, flags=re.M)
    return re.split(r'^if __name__ == "__main__":', text, flags=re.M)[0]


def main():
    for name, (modules, header) in BUILDS.items():
        if not (ROOT / f"jobs/{name}/body.py").exists():
            continue
        parts = [(ROOT / header).read_text()] + [strip((ROOT / f"src/{m}.py").read_text()) for m in modules]
        parts.append((ROOT / f"jobs/{name}/body.py").read_text())
        (ROOT / f"jobs/{name}/job.py").write_text("\n\n".join(parts))
        print("built", f"jobs/{name}/job.py")


if __name__ == "__main__":
    main()
