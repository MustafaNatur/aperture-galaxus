"""Post-processing shared by calibrate.py (which picks it) and predict.py (which applies exactly the same thing).

A config (postproc.json) holds the method chosen by 2-fold cross-fitting on the holdout:
- "constraints": soft guideline/data constraints (probabilities multiplied by SOFT, not zeroed, so a rare valid
  case can still win when the model is confident);
- "method": "raw", "bias" (one additive log-bias per class) or "tau" (logit adjustment, one strength per dimension);
- the fitted biases or taus, and the train class priors used by "tau".
"""

import numpy as np

from common import CLASSES, DIMENSIONS

SOFT = 0.05
NO_PERSON_SUBJECTS = {"accessories", "logo", "placeholder", "energy_label"}
FOOD_CATEGORY = "Beauty & Supermarket"


def product_pool(probs, product_ids, weights):
    """Blend each image's probabilities with the mean of the OTHER images of the same product (log-linear, weight w
    per dimension). Images of one product share packaging and text language; w is fitted by cross-fit, 0 = off."""
    out = {d: probs[d].copy() for d in DIMENSIONS}
    groups = {}
    for i, pid in enumerate(product_ids):
        groups.setdefault(pid, []).append(i)
    for d in DIMENSIONS:
        w = float(weights.get(d, 0.0))
        if w == 0.0:
            continue
        for members in groups.values():
            if len(members) < 2:
                continue
            block = probs[d][members]
            total = block.sum(0)
            for k, i in enumerate(members):
                others = (total - block[k]) / (len(members) - 1)
                mixed = np.exp(np.log(block[k] + 1e-9) + w * np.log(others + 1e-9))
                out[d][i] = mixed / mixed.sum()
    return out


def constrain(probs, categories):
    """Soft constraints: nutritional_info outside Beauty & Supermarket (0/9,121 human cells in train); text_language
    none under nutritional_info (0/565); a person on accessories/logo/placeholder/energy_label (0 in train)."""
    out = {d: probs[d].copy() for d in DIMENSIONS}
    tc, tl, subj, ind = (CLASSES[d] for d in ("text_classification", "text_language", "subject", "individuals"))
    not_food = np.array([c != FOOD_CATEGORY for c in categories])
    out["text_classification"][not_food, tc.index("nutritional_info")] *= SOFT
    nutrition = out["text_classification"].argmax(1) == tc.index("nutritional_info")
    out["text_language"][nutrition, tl.index("none")] *= SOFT
    no_person = np.isin(np.array(subj)[out["subject"].argmax(1)], list(NO_PERSON_SUBJECTS))
    out["individuals"][no_person, ind.index("individual_present")] *= SOFT
    return out


def scores(probs, config):
    """Per-dimension decision scores after the configured adjustment (argmax gives the class)."""
    out = {}
    for d in DIMENSIONS:
        s = np.log(probs[d] + 1e-9)
        if config.get("method") == "bias":
            s = s + np.array(config["biases"][d])
        elif config.get("method") == "tau":
            s = s - config["taus"][d] * np.log(np.array(config["priors"][d]))
        out[d] = s
    return out


def finalize(ids, probs, categories, config, product_ids=None):
    """{image_id: {dimension: class}} with the configured product pooling, constraints and adjustment."""
    if config.get("pool") and product_ids is not None:
        probs = product_pool(probs, product_ids, config["pool"])
    if config.get("constraints"):
        probs = constrain(probs, categories)
    s = scores(probs, config)
    return {image_id: {d: CLASSES[d][int(s[d][i].argmax())] for d in DIMENSIONS} for i, image_id in enumerate(ids)}
