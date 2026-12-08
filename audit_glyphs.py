"""Ground-truth glyph distinguishability and evaluation-pipeline audit.

Checks whether characters rendered by stimulus.py across all four fonts and
font sizes (14-29 px) are pixel-distinct, measures closest pairs (0/O, 1/I,
5/S, 8/B, etc.), tests whether preprocessing degrades distinguishing pixels,
and verifies label/metric consistency in saved CSV outputs.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from evaluate_ocr import levenshtein
from stimulus import ALPHABET, FONTS, font, sample

WATCH_PAIRS = (
    ("0", "O"),
    ("1", "I"),
    ("1", "L"),
    ("I", "L"),
    ("5", "S"),
    ("8", "B"),
    ("2", "Z"),
    ("6", "G"),
    ("D", "0"),
    ("Q", "O"),
    ("Q", "0"),
    ("C", "G"),
    ("E", "F"),
    ("P", "R"),
    ("U", "V"),
)


def render_glyph(face, size, ch):
    f = font(face, size)
    left, top, right, bottom = f.getbbox(ch)
    w, h = max(1, right - left), max(1, bottom - top)
    canvas = Image.new("1", (w, h))
    ImageDraw.Draw(canvas).text((-left, -top), ch, font=f, fill=1)
    arr = np.asarray(canvas, dtype=np.uint8)
    # Trim any empty border rows/cols so tight glyph bitmaps are compared fairly
    ys, xs = np.where(arr > 0)
    if len(ys) == 0:
        return arr
    return arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def best_aligned_diff(a, b):
    """Minimum pixel Hamming distance and max IoU over (-1..1, -1..1) shifts on a padded canvas."""
    H = max(a.shape[0], b.shape[0]) + 4
    W = max(a.shape[1], b.shape[1]) + 4
    ca = np.zeros((H, W), dtype=np.uint8)
    ya, xa = (H - a.shape[0]) // 2, (W - a.shape[1]) // 2
    ca[ya : ya + a.shape[0], xa : xa + a.shape[1]] = a

    best_l1 = int(ca.sum() + b.sum())
    best_iou = 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cb = np.zeros((H, W), dtype=np.uint8)
            yb = (H - b.shape[0]) // 2 + dy
            xb = (W - b.shape[1]) // 2 + dx
            cb[yb : yb + b.shape[0], xb : xb + b.shape[1]] = b
            l1 = int(np.abs(ca.astype(np.int16) - cb.astype(np.int16)).sum())
            inter = int((ca & cb).sum())
            union = int((ca | cb).sum())
            iou = inter / max(1, union)
            if l1 < best_l1:
                best_l1 = l1
            if iou > best_iou:
                best_iou = iou
    return best_l1, best_iou


def audit_fonts():
    sizes = list(range(14, 30))
    summary_by_font = {}
    identical_cases = []
    near_identical_cases = []  # L1 <= 6 px

    for face in FONTS:
        closest_overall = []
        watch_stats = {f"{a}/{b}": {"min_l1": 999, "max_iou": 0.0, "sizes_le_6": []} for a, b in WATCH_PAIRS}
        for sz in sizes:
            glyphs = {ch: render_glyph(face, sz, ch) for ch in ALPHABET}
            for i, a in enumerate(ALPHABET):
                for b in ALPHABET[i + 1 :]:
                    l1, iou = best_aligned_diff(glyphs[a], glyphs[b])
                    if l1 == 0:
                        identical_cases.append({"font": face, "size": sz, "pair": f"{a}/{b}"})
                    if l1 <= 6:
                        near_identical_cases.append({"font": face, "size": sz, "pair": f"{a}/{b}", "l1_px": l1, "iou": round(iou, 4)})
                    closest_overall.append((l1, -iou, sz, f"{a}/{b}"))
                    key = f"{a}/{b}" if f"{a}/{b}" in watch_stats else (f"{b}/{a}" if f"{b}/{a}" in watch_stats else None)
                    if key:
                        if l1 < watch_stats[key]["min_l1"]:
                            watch_stats[key]["min_l1"] = l1
                        if iou > watch_stats[key]["max_iou"]:
                            watch_stats[key]["max_iou"] = round(iou, 4)
                        if l1 <= 6:
                            watch_stats[key]["sizes_le_6"].append(sz)

        closest_overall.sort()
        summary_by_font[face] = {
            "top_10_closest_across_sizes": [
                {"pair": p, "size": sz, "l1_px": l1, "iou": round(-niou, 4)}
                for l1, niou, sz, p in closest_overall[:10]
            ],
            "watch_pairs": watch_stats,
        }
    return {
        "sizes_checked": sizes,
        "identical_pairs_count": len(identical_cases),
        "identical_cases": identical_cases,
        "near_identical_le6px_count": len(near_identical_cases),
        "near_identical_cases": near_identical_cases[:40],
        "by_font": summary_by_font,
    }


def audit_preprocessing_distortion():
    """Measure how 3x bilinear, 2x2 closing, and PARSeq 32x128 bicubic resize affect 0/O and 1/I."""
    checks = []
    for face in ("DejaVuSans-Bold.ttf", "DejaVuSansMono-Bold.ttf"):
        for sz in (20, 24, 28):
            g0, gO = render_glyph(face, sz, "0"), render_glyph(face, sz, "O")
            g1, gI = render_glyph(face, sz, "1"), render_glyph(face, sz, "I")
            for pair_name, (ga, gb) in (("0/O", (g0, gO)), ("1/I", (g1, gI))):
                H = max(ga.shape[0], gb.shape[0]) + 4
                W = max(ga.shape[1], gb.shape[1]) + 4
                ca, cb = np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.uint8)
                ca[2 : 2 + ga.shape[0], 2 : 2 + ga.shape[1]] = ga
                cb[2 : 2 + gb.shape[0], 2 : 2 + gb.shape[1]] = gb

                native_l1 = int(np.abs(ca.astype(np.int16) - cb.astype(np.int16)).sum())
                native_frac = native_l1 / max(1, int((ca | cb).sum()))

                # 2x2 closing (used in SVTRv2 cc4_close2)
                up2_a = cv2.resize(ca * 255, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
                up2_b = cv2.resize(cb * 255, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
                cl_a = (cv2.morphologyEx(up2_a, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0).astype(np.float32)
                cl_b = (cv2.morphologyEx(up2_b, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0).astype(np.float32)
                close_frac = float(np.abs(cl_a - cl_b).sum() / max(1.0, float(((cl_a > 0) | (cl_b > 0)).sum())))

                # 3x bilinear + PARSeq 32x128 bicubic
                bil_a = cv2.resize((1 - ca) * 255, (W * 3, H * 3), interpolation=cv2.INTER_LINEAR)
                bil_b = cv2.resize((1 - cb) * 255, (W * 3, H * 3), interpolation=cv2.INTER_LINEAR)
                ps_a = np.asarray(Image.fromarray(bil_a).resize((40, 32), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
                ps_b = np.asarray(Image.fromarray(bil_b).resize((40, 32), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
                parseq_l1_norm = float(np.abs(ps_a - ps_b).mean())

                checks.append(
                    {
                        "font": face,
                        "size": sz,
                        "pair": pair_name,
                        "native_diff_px": native_l1,
                        "native_diff_over_union": round(native_frac, 4),
                        "close2_diff_over_union": round(close_frac, 4),
                        "parseq_bicubic_mean_abs_diff": round(parseq_l1_norm, 4),
                    }
                )
    return checks


def audit_test_metadata_and_csvs():
    """Verify actual size distribution in test clips and consistency of OCR/STR CSVs."""
    size_stats = {}
    gt_labels = {}
    for cond in ("standard", "font", "stix"):
        sizes = []
        for idx in range(160):
            _, _, meta = sample(idx, split="test", seed=1701, condition=cond, frames=1)
            sizes.append(meta["size"])
            if cond == "standard":
                gt_labels[idx] = meta["label"]
        size_stats[cond] = {"min": min(sizes), "max": max(sizes), "mean": round(float(np.mean(sizes)), 2)}

    csv_checks = {}
    for fname in ("ocr_predictions.csv", "str_predictions.csv"):
        path = Path("results") / fname
        rows = 0
        mismatches = 0
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows += 1
                idx = int(r["index"])
                if r["gt_label"] != gt_labels[idx]:
                    mismatches += 1
                if int(r["exact_match"]) != int(r["pred_text"] == r["gt_label"]):
                    mismatches += 1
                if int(r["edit_distance"]) != levenshtein(r["gt_label"], r["pred_text"]):
                    mismatches += 1
        csv_checks[fname] = {"rows": rows, "consistency_errors": mismatches}
    return {"test_rendered_sizes": size_stats, "csv_verification": csv_checks}


def main():
    audit = {
        "font_glyph_audit": audit_fonts(),
        "preprocessing_distortion_0O_1I": audit_preprocessing_distortion(),
        "dataset_and_csv_audit": audit_test_metadata_and_csvs(),
    }
    out_path = Path("results/glyph_audit.json")
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    fa = audit["font_glyph_audit"]
    print(f"Identical glyph pairs across all 4 fonts x sizes 14-29: {fa['identical_pairs_count']}")
    print(f"Near-identical pairs (L1 <= 6 px): {fa['near_identical_le6px_count']}")
    for face in FONTS:
        top3 = fa["by_font"][face]["top_10_closest_across_sizes"][:4]
        w = fa["by_font"][face]["watch_pairs"]
        print(f"  {face:24s} closest={top3}")
        print(f"    0/O={w['0/O']}  1/I={w['1/I']}  5/S={w['5/S']}  8/B={w['8/B']}")
    print("\nPreprocessing distortion (0/O and 1/I):")
    for row in audit["preprocessing_distortion_0O_1I"]:
        print(" ", row)
    print("\nDataset & CSV verification:", audit["dataset_and_csv_audit"])


if __name__ == "__main__":
    main()
