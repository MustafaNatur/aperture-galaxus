import time
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from PIL import Image as PILImage

STARTED = time.time()
labeled = read_part(DATA_DIR / "train.csv")


def fingerprints(path):
    raw = open(path, "rb").read()
    with PILImage.open(path) as image:
        rgb = opaque_rgb_on_white(image)
    gray = rgb.convert("L").resize((9, 8), PILImage.LANCZOS)
    px = list(gray.getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | int(px[row * 9 + col] > px[row * 9 + col + 1])
    return hashlib.md5(raw).hexdigest(), bits


with ThreadPoolExecutor(8) as pool:
    prints = list(pool.map(fingerprints, labeled["image_file"]))
labeled["md5"] = [p[0] for p in prints]
labeled["dhash"] = [p[1] for p in prints]
print(f"hashed {len(labeled)} images in {time.time() - STARTED:.0f}s", flush=True)

groups = defaultdict(list)
for i, (md5, dh) in enumerate(zip(labeled["md5"], labeled["dhash"])):
    groups[("md5", md5)].append(i)
    groups[("dhash", dh)].append(i)
rows = []
seen = set()
for (kind, key), members in groups.items():
    if len(members) < 2:
        continue
    for dimension in DIMENSIONS:
        human = [m for m in members if labeled.at[m, f"{dimension}_source"] == "human"]
        values = {labeled.at[m, dimension] for m in human}
        if len(values) > 1:
            for m in human:
                tag = (kind, key, dimension, m)
                if tag not in seen:
                    seen.add(tag)
                    rows.append({"group": f"{kind}:{key}", "kind": kind, "dimension": dimension,
                                 "image_id": labeled.at[m, "image_id"], "product_id": labeled.at[m, "product_id"],
                                 "label": labeled.at[m, dimension], "group_size": len(members)})
out = pd.DataFrame(rows)
out.to_csv(WORK_DIR / "dup_conflicts.csv", index=False)
labeled[["image_id", "product_id", "md5", "dhash"]].to_csv(WORK_DIR / "train_hashes.csv", index=False)
n_md5 = sum(1 for (k, _), v in groups.items() if k == "md5" and len(v) > 1)
n_dh = sum(1 for (k, _), v in groups.items() if k == "dhash" and len(v) > 1)
print(f"exact-duplicate groups {n_md5}, dhash groups {n_dh}, conflicting label rows {len(out)}")
if len(out):
    print(out.groupby(["kind", "dimension"]).size())
