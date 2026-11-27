"""Synthetic overlays for the rarest text_classification classes (certification_seal, promotional_text, other).

The guideline defines these classes as elements added digitally on top of the photo, so pasting a generated seal,
promo sticker or pictogram onto a text-free product image yields a faithful labelled example. text_language is masked
on these copies (the overlay adds text the original label did not cover).
"""

import math
import random

from PIL import Image, ImageDraw, ImageFont

SEAL_WORDS = ["BIO", "TÜV", "CE", "VEGAN", "FSC", "ECO", "GOTS", "OEKO-TEX", "SWISS MADE", "FAIRTRADE", "TESTSIEGER",
              "GUT", "SEHR GUT", "IP68", "RECYCLED", "GLUTENFREI", "ORGANIC", "MSC", "NATRUE", "100% BIO", "TOP 2026",
              "DERMATEST", "BPA FREE", "EU ECO", "QUALITÄT", "Gold Award", "Best Buy"]
PROMO_WORDS = ["NEU", "NEW", "-20%", "-30%", "SALE", "AKTION", "TOP", "BESTSELLER", "2 für 1", "GRATIS", "NOUVEAU",
               "NUOVO", "LIMITED", "HOT", "%", "-50%", "ONLY TODAY", "NEW LOOK", "XXL PACK", "+25% GRATIS"]
COLORS = [(34, 139, 34), (0, 92, 175), (200, 30, 45), (212, 160, 23), (20, 20, 20), (255, 255, 255), (230, 110, 0),
          (90, 40, 140), (0, 150, 160)]
OVERLAY_CLASSES = ("certification_seal", "promotional_text", "other")


def _font(size):
    try:
        return ImageFont.load_default(size=max(8, int(size)))
    except TypeError:
        return ImageFont.load_default()


def _text(draw, center, words, size, fill):
    font = _font(size)
    lines = words.split(" ") if len(words) > 9 and " " in words else [words]
    heights = [draw.textbbox((0, 0), line, font=font)[3] for line in lines]
    y = center[1] - sum(heights) / 2
    for line, h in zip(lines, heights):
        w = draw.textbbox((0, 0), line, font=font)[2]
        draw.text((center[0] - w / 2, y), line, font=font, fill=fill)
        y += h


def _contrast(color):
    return (255, 255, 255) if sum(color) < 400 else (20, 20, 20)


def draw_overlay(image, kind, seed):
    """A copy of `image` with one synthetic overlay of `kind` near a random corner."""
    rng = random.Random(seed)
    image = image.convert("RGB").copy()
    w, h = image.size
    s = int(min(w, h) * rng.uniform(0.14, 0.3))
    if s < 12:
        return image
    margin = int(min(w, h) * 0.03)
    x = rng.choice([margin, w - s - margin, rng.randint(margin, max(margin, w - s - margin))])
    y = rng.choice([margin, h - s - margin])
    box = (x, y, x + s, y + s)
    draw = ImageDraw.Draw(image)
    color = rng.choice(COLORS)
    ink = _contrast(color)
    center = (x + s / 2, y + s / 2)
    if kind == "certification_seal":
        if rng.random() < 0.6:
            draw.ellipse(box, fill=color, outline=ink, width=max(1, s // 25))
            inner = s * 0.12
            draw.ellipse((x + inner, y + inner, x + s - inner, y + s - inner), outline=ink, width=max(1, s // 40))
        else:
            draw.rounded_rectangle(box, radius=s // 6, fill=color, outline=ink, width=max(1, s // 25))
        if rng.random() < 0.5:  # a leaf/check mark
            draw.line([(x + s * 0.3, y + s * 0.3), (x + s * 0.45, y + s * 0.42), (x + s * 0.7, y + s * 0.22)], fill=ink, width=max(1, s // 18))
            _text(draw, (center[0], y + s * 0.68), rng.choice(SEAL_WORDS), s * 0.16, ink)
        else:
            _text(draw, center, rng.choice(SEAL_WORDS), s * 0.2, ink)
    elif kind == "promotional_text":
        if rng.random() < 0.5:  # starburst
            points = []
            for k in range(24):
                r = s / 2 * (1.0 if k % 2 == 0 else 0.78)
                a = 2 * math.pi * k / 24
                points.append((center[0] + r * math.cos(a), center[1] + r * math.sin(a)))
            draw.polygon(points, fill=color)
        else:
            bh = int(s * rng.uniform(0.35, 0.55))
            draw.rectangle((x, y + (s - bh) // 2, x + s, y + (s + bh) // 2), fill=color)
        _text(draw, center, rng.choice(PROMO_WORDS), s * 0.22, ink)
    else:  # other: a pictogram without words
        draw.ellipse(box, fill=color) if rng.random() < 0.5 else draw.rounded_rectangle(box, radius=s // 5, fill=color)
        shape = rng.randrange(4)
        lw = max(2, s // 12)
        if shape == 0:  # recycling-like triangle of arrows
            pts = [(center[0], y + s * 0.2), (x + s * 0.2, y + s * 0.78), (x + s * 0.8, y + s * 0.78)]
            draw.line(pts + [pts[0]], fill=ink, width=lw)
        elif shape == 1:  # drop
            draw.ellipse((x + s * 0.33, y + s * 0.4, x + s * 0.67, y + s * 0.78), fill=ink)
            draw.polygon([(center[0], y + s * 0.18), (x + s * 0.35, y + s * 0.55), (x + s * 0.65, y + s * 0.55)], fill=ink)
        elif shape == 2:  # snowflake / sun lines
            for k in range(6):
                a = math.pi * k / 3
                draw.line([center, (center[0] + s * 0.35 * math.cos(a), center[1] + s * 0.35 * math.sin(a))], fill=ink, width=lw)
        else:  # check in circle
            draw.line([(x + s * 0.28, y + s * 0.52), (x + s * 0.45, y + s * 0.68), (x + s * 0.74, y + s * 0.32)], fill=ink, width=lw)
    return image
