"""Zero-shot Apertus baseline through the Hack Apertus inference API (OpenAI-style chat, image as data URL).

Usage:
    GALAXUS_DATA=~/galaxus-data LLM_BASE_URL=... LLM_API_KEY=... LLM_NAME=apertus-v1-5-8b \
        python src/zeroshot_api.py --part holdout --limit 200 --workers 8 [--guideline path/to/labeling_guideline.md]

Writes runs/zeroshot_<model>_<part>.jsonl (one answer per image, resumable) and scores the holdout with metric.py.
"""

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import CLASSES, DATA_DIR, DIMENSIONS, RUNS_DIR, frozen_split, prepared_jpeg, read_jsonl, read_part, score_predictions

MEANINGS = {
    "subject": "what the image shows",
    "background": "the physical backdrop behind the product",
    "perspective": "from where the product is seen, judged by where its front points",
    "individuals": "a real person or animal in the photo",
    "text_classification": "text or elements added digitally on top of the photo, or a nutrition label",
    "text_language": "the dominant language of the visible text",
}


def system_prompt(guideline_text):
    """Task framing, the class list per dimension and, optionally, the organisers' labeling guideline."""
    text = (
        "You classify one product image of an online shop along six dimensions. "
        "Answer only with a JSON object that holds exactly one class per dimension, in this order:\n"
        + "\n".join(f"- {d} ({MEANINGS[d]}): {', '.join(CLASSES[d])}" for d in DIMENSIONS)
    )
    if guideline_text:
        text += "\n\nLabeling guideline:\n" + guideline_text
    return text


def user_text(row):
    """The product context of an image."""
    return (
        f"Product: {row['product_title']}\nBrand: {row['brand']}\nProduct type: {row['product_type']}\n"
        f"Category: {row['category']} / {row['subcategory']}"
    )


SCHEMA = {
    "type": "object",
    "properties": {d: {"type": "string", "enum": CLASSES[d]} for d in DIMENSIONS},
    "required": DIMENSIONS,
    "additionalProperties": False,
}


def parse_answer(text):
    """The class per dimension, or None when the answer is not valid."""
    try:
        parsed = json.loads(text[text.find("{") : text.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(parsed, dict) or any(parsed.get(d) not in CLASSES[d] for d in DIMENSIONS):
        return None
    return {d: parsed[d] for d in DIMENSIONS}


def call(row, system, args):
    """One chat request; returns (answer or None, raw text, seconds)."""
    image_url = "data:image/jpeg;base64," + base64.b64encode(prepared_jpeg(row["image_file"])).decode()
    body = {
        "model": args.model,
        "temperature": 0,
        "max_tokens": 160,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": image_url}}, {"type": "text", "text": user_text(row)}],
            },
        ],
    }
    if not args.no_schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "labels", "schema": SCHEMA, "strict": True}}
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key}"},
    )
    started = time.time()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                text = json.loads(response.read())["choices"][0]["message"]["content"] or ""
            return parse_answer(text), text, time.time() - started
        except (urllib.error.URLError, TimeoutError, KeyError) as error:
            last_error = repr(error)
            if isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code != 429:
                last_error += " " + error.read().decode(errors="replace")[:300]
                break
            time.sleep(2 * (attempt + 1))
    return None, "ERROR " + last_error, time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["holdout", "dev"], default="holdout")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--guideline", default="")
    parser.add_argument("--no-schema", action="store_true")
    parser.add_argument("--model", default=os.environ.get("LLM_NAME", "apertus-v1-5-8b"))
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    args = parser.parse_args()

    _, holdout = frozen_split()
    rows = holdout if args.part == "holdout" else read_part(DATA_DIR / "dev.csv")
    if args.limit:
        rows = rows.iloc[: args.limit]
    guideline = open(args.guideline).read() if args.guideline else ""
    system = system_prompt(guideline)
    tag = f"zeroshot_{args.model}{'_guide' if guideline else ''}{'_noschema' if args.no_schema else ''}_{args.part}"
    out_path = RUNS_DIR / f"{tag}.jsonl"
    done = read_jsonl(out_path)
    todo = [row for row in rows.to_dict("records") if done.get(row["image_id"]) is None]
    print(f"{tag}: {sum(v is not None for v in done.values())} done, {len(todo)} to go")

    seconds, errors = [], 0
    with out_path.open("a") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(call, row, system, args): row["image_id"] for row in todo}
        for count, future in enumerate(as_completed(futures), 1):
            answer, raw, took = future.result()
            seconds.append(took)
            errors += raw.startswith("ERROR")
            out.write(json.dumps({"image_id": futures[future], "answer": answer, "raw": raw[:400]}) + "\n")
            out.flush()
            if count % 25 == 0 or count == len(todo):
                print(f"{count}/{len(todo)} | errors {errors} | median {sorted(seconds)[len(seconds) // 2]:.1f}s per call")

    if args.part == "holdout":
        score_predictions(rows, read_jsonl(out_path), tag)


if __name__ == "__main__":
    main()
