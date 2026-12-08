"""Unsupervised integer-translation search followed by local bidirectional residuals."""
import numpy as np
import torch
from torch.nn import functional as F


def classical(clip):
    t, h, w = clip.shape
    if t < 2:
        return np.zeros((h, w), bool)
    a, b = clip[:-1], clip[1:]
    # Compare the same valid central region for every candidate.
    now = b[:, 1:h-1, 4:w-4]
    candidates = [(dy, dx) for dy in range(-1, 2) for dx in range(-4, 5)]
    def error(v):
        dy, dx = v
        return np.mean(now != a[:, 1-dy:h-1-dy, 4-dx:w-4-dx])
    bg = min(candidates, key=error)
    if bg == (0, 0):
        return np.zeros((h, w), bool)

    def residual(dy, dx):
        y0, y1 = max(0, dy), min(h, h+dy)
        x0, x1 = max(0, dx), min(w, w+dx)
        dest = np.s_[y0:y1, x0:x1]
        src = np.s_[y0-dy:y1-dy, x0-dx:x1-dx]
        difference = (b[:, dest[0], dest[1]] != a[:, src[0], src[1]]).mean(0)
        # Attribute mismatch to both endpoints, including border pixels only when valid.
        total, count = np.zeros((2, h, w), np.float32)
        for area in (dest, src):
            total[area] += difference
            count[area] += 1
        return total / np.maximum(1, count)

    evidence = residual(*bg) - residual(-bg[0], -bg[1])
    smooth = F.avg_pool2d(torch.from_numpy(evidence)[None, None], 3, stride=1, padding=1)
    return smooth[0, 0].numpy() > 0.03
