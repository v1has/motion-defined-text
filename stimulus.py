"""Index-addressed random-dot clips. Coordinates are expressed in display pixels."""
from functools import lru_cache
import hashlib
from pathlib import Path
import string

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont


HEIGHT, WIDTH = 32, 80
FONTS = ("DejaVuSans-Bold.ttf", "DejaVuSansMono-Bold.ttf", "DejaVuSerif-Bold.ttf", "STIXGeneralBol.ttf")
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
ALPHABET = list(string.ascii_uppercase + string.digits)
SPLITS = {"train": 0, "validation": 1, "test": 2}


@lru_cache(maxsize=128)
def font(face, size):
    return ImageFont.truetype(str(FONT_DIR / face), size)


def partition(label):
    bucket = hashlib.sha256(label.encode("ascii")).digest()[0] % 10
    return "train" if bucket < 8 else ("validation" if bucket == 8 else "test")


def label_for(rng, split):
    while True:
        label = "".join(rng.choice(ALPHABET, size=rng.integers(2, 5)))
        if partition(label) == split:
            return label


def sample(index, split="train", seed=1701, condition="standard", frames=8, *, preroll=0):
    """Generate a clip, optionally extending motion before its first frame."""
    if condition not in {"standard", "font", "stix", "speed", "speed4", "reseed"} or frames < 1 or preroll < 0:
        raise ValueError("Invalid condition or frame count")
    streams = np.random.SeedSequence([seed, SPLITS[split], index]).spawn(3)
    layout, style = (np.random.default_rng(s) for s in streams[:2])
    texture = np.random.default_rng(streams[2].spawn(2)[int(condition == "reseed")])
    label = label_for(layout, split)
    face = FONTS[int(layout.integers(2))]
    if condition in {"font", "stix"}:
        face = FONTS[2] if condition == "font" else FONTS[3]
    size = int(layout.integers(20, 30))
    while True:
        left, top, right, bottom = font(face, size).getbbox(label)
        if right - left <= WIDTH - 6 and bottom - top <= HEIGHT - 6:
            break
        size -= 1
    x = int(layout.integers(2, WIDTH - right + left - 1))
    y = int(layout.integers(2, HEIGHT - bottom + top - 1))
    canvas = Image.new("1", (WIDTH, HEIGHT))
    ImageDraw.Draw(canvas).text((x-left, y-top), label, font=font(face, size), fill=1)
    mask = np.asarray(canvas)

    dx = int(style.integers(1, 3))
    dy = int(style.choice([-1, 0, 1], p=[0.15, 0.70, 0.15]))
    if condition in {"speed", "speed4"}:
        dx = 3 if condition == "speed" else 4
    dot = int(style.choice([1, 2], p=[0.7, 0.3]))
    density = float(style.uniform(0.20, 0.46))
    p = 1 - (1 - density) ** (1 / dot**2)
    # Compose independent Bernoulli *centres* before painting larger dots.
    # Painting each layer first would clip dots at glyph edges in a still.
    h, w = HEIGHT + 1, WIDTH + 1
    pad = 3 * (frames - 1)
    banks = texture.random((2, h + 2*pad, w + 2*pad), dtype=np.float32) < p
    xpad = pad
    if dx > 3:
        # Extend only the off-screen margins, preserving the original texture at t=0.
        extra = (dx - 3) * (frames - 1)
        sides = texture.random((2, 2, h + 2*pad, extra), dtype=np.float32) < p
        banks = np.concatenate((sides[0], banks, sides[1]), axis=2)
        xpad += extra
    if preroll:
        # Extend the texture around the measured clip without changing any of its pixels.
        extra_y, extra_x = abs(dy)*preroll, dx*preroll
        _, old_h, old_w = banks.shape
        extended = texture.random((2, old_h+2*extra_y, old_w+2*extra_x), dtype=np.float32) < p
        extended[:, extra_y:extra_y+old_h, extra_x:extra_x+old_w] = banks
        banks = extended
        pad += extra_y
        xpad += extra_x
    matte = np.pad(mask, ((1, 0), (1, 0)))
    video = np.empty((frames+preroll, HEIGHT, WIDTH), np.uint8)
    for i, t in enumerate(range(-preroll, frames)):
        sy, sx = t*dy, t*dx
        fg = banks[0, pad-sy:pad-sy+h, xpad-sx:xpad-sx+w]
        bg = banks[1, pad+sy:pad+sy+h, xpad+sx:xpad+sx+w]
        centers = np.where(matte, fg, bg)
        painted = centers[1:, 1:]
        if dot == 2:
            painted = painted | centers[:-1, 1:] | centers[1:, :-1] | centers[:-1, :-1]
        video[i] = painted
    metadata = dict(index=index, split=split, label=label, face=face, size=size,
                    dx=dx, dy=dy, dot=dot, density=density)
    return video, mask.astype(np.uint8), metadata
