# Hack Apertus Zurich — Challenge Partner: Digitec Galaxus

## 🎯 The Challenge

### Hack Apertus x Galaxus: product image classification
https://www.kaggle.com/competitions/hackapertus-galaxus

**Team: aperture** — Roman Zhuzhgov, Krishna Patidar, Mustafa Natur

## aperture: we gave Apertus eyes

Apertus v1.5 8B, fine-tuned into a classifier that scores all 41 classes in one forward pass. **0.907 macro-F1 on
dev, 9.5 images/s on one L40S, ≈ $5.2 per 100,000 images, fully offline.** SigLIP2 tokens replace Apertus's coarse
image codes, a mirror-equivariant head builds left and right into the model, and a mirrored second look runs only
where Apertus is unsure. Apertus makes every decision.

- **Technical report:** [technical_report.md](technical_report.md) · PDF: [aperture_Report.pdf](aperture_Report.pdf)
- **Demo video:** https://youtu.be/ALDDU6oqiMo
- **Weights:** [huggingface.co/mi11ion/aperture-galaxus-apertus](https://huggingface.co/mi11ion/aperture-galaxus-apertus),
  folder `final-best-a`, revision `885e23cb5fdc9d2a860d566d2c22d60071e194fb`
- **Code:** `src/` (training `train_lora.py`, inference `predict.py`, submission `submit.py`); `jobs/` bundles it into
  self-contained Hugging Face Jobs scripts with declared dependencies (`jobs/build.py`).

### Setup and inference

Tested on one L40S (48 GB; 27.6 GB peak with `FP8=1`, which needs an Ada or Hopper GPU; without it the model runs
in bf16). Needs Python ≥ 3.11, [uv](https://docs.astral.sh/uv/) and 7-Zip (`7zz`). Apertus is gated on Hugging Face:
accept its terms and set `HF_TOKEN`. The released transformers loads Apertus's vision tokenizer with random weights,
so install the swiss-ai fork:

```bash
uv venv -p 3.12 && source .venv/bin/activate
uv pip install --exclude-newer 2026-11-28T08:00:00Z "torch>=2.6" \
    "transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4" \
    accelerate "peft>=0.15" "pandas>=2.1" pillow numpy huggingface_hub py7zr easyocr scikit-learn torchao
```

```bash
hf download swiss-ai/Apertus-v1.5-8B --revision 1519de0ae7f3d114879291810a58259966f64c99 --local-dir apertus8b
hf download mi11ion/aperture-galaxus-apertus --revision 885e23cb5fdc9d2a860d566d2c22d60071e194fb \
    --include "final-best-a/*" --local-dir weights
hf download google/siglip2-so400m-patch16-512 --revision main   # main = ceea1cba8130d8271436da4828633198c176a775
export GALAXUS_DATA=/path/to/kaggle-data HF_HUB_OFFLINE=1 FP8=1
7zz x $GALAXUS_DATA/final_encrypted.bin -o$GALAXUS_DATA/final      # passphrase from the hosts
python src/predict.py --model-dir apertus8b --csv $GALAXUS_DATA/dev.csv --run weights/final-best-a --out out
python src/predict.py --model-dir apertus8b --csv $GALAXUS_DATA/final/final.csv --run weights/final-best-a --out out
python src/submit.py --dev out/dev.jsonl --final out/final.jsonl --out submission.csv
```

Training, data preparation and every flag of the submitted model: technical report, Section 6.

### Template and AI tools

Started from the Hack Apertus Galaxus template repository; all code in `src/`, `jobs/` and `kernels/` was written
during the sprint. Coding assistants used during development: Claude Opus 5.5 (Anthropic, in Claude Code) and
Gemini 4 Neon (Google). No closed model runs at runtime.

---

Template repository for [Hack Apertus](https://hackapertus.ch/) submissions.
Every project keeps the same layout, so organizers and judges find the same
things in the same place.

Submissions must use the v1.5 Apertus model family.
The submission must comply with the [HackApertus T&C](https://hackapertus.ch/terms-and-conditions) and the [model and challenge requirements](https://hackapertus.notion.site/zurich-challenges-model-requirements)

### What you build

An Apertus v1.5 method that classifies every Galaxus product image along six dimensions and can replace the
finetuned Qwen 3.5 9B that does this today.

- **The challenge** (task, model rules, timeline, evaluation and submission file, what you hand in, how we assess): [challenge_description.md](challenge_description.md)
- **Frequent questions:** [FAQ.md](FAQ.md)
- **Reference notebook:** our Qwen 3.5 9B finetune on the Kaggle files, [reference/finetune_qwen35_reference.ipynb](reference/finetune_qwen35_reference.ipynb)
- **On Kaggle:** [data](https://www.kaggle.com/competitions/hackapertus-galaxus/data), [leaderboard](https://www.kaggle.com/competitions/hackapertus-galaxus/leaderboard) and [competition rules](https://www.kaggle.com/competitions/hackapertus-galaxus/rules)

The competition data never goes into this repository: no image files, csv files, labels or the passphrase.


## 🔧 Resources & Tools

Check our resources & tools page for more information:
[Resources & Tools](https://hackapertus.notion.site/zurich-resources-tools)

| Models           | URL                                      |
|------------------|------------------------------------------|
| Apertus v1.5 8B  | [huggingface.co/swiss-ai/Apertus-v1.5-8B](https://huggingface.co/swiss-ai/Apertus-v1.5-8B)  |
| Apertus v1.5 70B | [huggingface.co/swiss-ai/Apertus-v1.5-70B](https://huggingface.co/swiss-ai/Apertus-v1.5-70B) |

## The structure

Keep the files and directories as shown below — don't rename or move them.

| Path | What it is |
| --- | --- |
| `README.md` | The challenge description and submission requirements |
| `challenge_description.md` | The complete challenge description incl. deliverables: task, model rules, evaluation, what you hand in |
| `FAQ.md` | Short answers to frequent questions about the challenge |
| `reference/` | Our Qwen 3.5 9B finetune as a reference notebook, with the outputs of our run |
| `technical_report.md` | The deeper write-up: architecture, evaluation, limitations |
| `LICENSE` | Apache-2.0 |
| `src/` | Your code |

## Environment

- Include instructions for running the project in your technical report.
- Use the following environment variables:
```
LLM_NAME — name and version of the model
LLM_BASE_URL — endpoint base URL
LLM_API_KEY — your API key
```

## 📦 Submission Requirements & Deliverables

The submission must:
1. follow the template repo and include all prerequisite files and definitions
2. run end-to-end when judges try to run it

### Git repo (URL)
- Create your repo from this template (**Use this template**).
- Keep the layout as it is: don't rename or move its files.
- Set the repo to PUBLIC (Settings --> Collaborators --> Manage Visibility)
- Submit the URL of YOUR Git repo.

### Technical Report (pdf)
- Update [technical_report.md](technical_report.md) in this repository with all the details for your submission.
- Upload a pdf of your technical report to the root of the repo, named as `TeamName_Report.pdf`.
- Format: pdf, max. 6 pages w/o references
- Submit the pdf of the technical report.

### Demo video (URL)
- Max. 2 min demo video of your prototype
- Add the link to the **Demo** field at the top of [technical_report.md](technical_report.md)
- Submit the URL of the video.

### Pitch deck (pdf)
- Max. 10 slides

## Getting started

1. Click **Use this template** to create your own repository.

## License

All Hack Apertus projects are open-sourced. Please check our Terms & Conditions for specific licensing details (6. What you build is open source): https://hackapertus.ch/terms-and-conditions

## Support

### FAQ
💡 https://hackapertus.ch/faq

### Contact

💬 In case you have questions, join the conversation on Discord. Alternatively, send an email to “hello@hackapertus.ch”.
