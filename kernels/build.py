"""Build a self-contained Kaggle kernel script from modules in src/ plus a kernel body.

Usage: python kernels/build.py <kernel_dir> <module> [<module> ...]
The kernel dir holds body.py; the output is <kernel_dir>/kernel.py. Imports between our own modules are dropped and
each module's `if __name__ == "__main__":` block is cut, so the concatenation runs as one script on Kaggle.
"""

import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"


def strip(text):
    text = re.sub(r"^from (common|zeroshot_api|features|heads|imagetokens|train_lora|predict|postprocess|ocr|synth)\b.*$", "", text, flags=re.M)
    return re.split(r"^if __name__ == \"__main__\":", text, flags=re.M)[0]


def main():
    kernel_dir = Path(sys.argv[1])
    parts = [strip((SRC / f"{name}.py").read_text()) for name in sys.argv[2:]]
    parts.append((kernel_dir / "body.py").read_text())
    (kernel_dir / "kernel.py").write_text("\n\n".join(parts))
    print(f"wrote {kernel_dir / 'kernel.py'}")


if __name__ == "__main__":
    main()
