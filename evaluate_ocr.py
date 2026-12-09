"""Evaluate pretrained OCR engines on raw frames, predicted masks, and ground-truth masks.

All preprocessing and engine selection happen strictly on the validation split
without dictionaries, language-model rescoring, or test-label leakage.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image
import torch

from classical import classical
from evaluate import load_models
from train import batch, overlap

ALPHABET_RE = re.compile(r"[^A-Z0-9]")
ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
SOURCES = ("raw_frame", "static", "cnn3d", "convlstm", "classical", "ground_truth")
TEMPORAL_SOURCES = ("cnn3d", "convlstm", "classical")


def find_tesseract():
    exe = shutil.which("tesseract")
    if exe:
        return exe
    fallback = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError("Could not locate tesseract executable on PATH or standard Windows path")


def normalize_text(text):
    return ALPHABET_RE.sub("", text.upper())


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def wilson_ci(successes, total, z=1.959963984540054):
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_mean_ci(values, draws=2000, seed=923):
    arr = np.asarray(values, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(len(arr), size=(draws, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(1), [0.025, 0.975])
    return dict(mean=float(arr.mean()), low=float(lo), high=float(hi))


def bootstrap_cer_ci(edits, lengths, draws=2000, seed=923):
    e = np.asarray(edits, dtype=np.float64)
    l = np.asarray(lengths, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(len(e), size=(draws, len(e)))
    cers = e[idx].sum(1) / np.maximum(1.0, l[idx].sum(1))
    lo, hi = np.quantile(cers, [0.025, 0.975])
    return dict(value=float(e.sum() / max(1.0, l.sum())), low=float(lo), high=float(hi))


def remove_small_cc(mask, min_area):
    if min_area <= 0:
        return mask
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for idx in range(1, num):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == idx] = 1
    return clean if clean.any() else mask


def crop_invert_pad_scale(mask, margin, pad, scale, interp):
    ys, xs = np.where(mask > 0)
    if len(ys) > 0:
        y0 = max(0, int(ys.min()) - margin)
        y1 = min(mask.shape[0], int(ys.max()) + 1 + margin)
        x0 = max(0, int(xs.min()) - margin)
        x1 = min(mask.shape[1], int(xs.max()) + 1 + margin)
        sub = mask[y0:y1, x0:x1]
    else:
        sub = mask
    inv = (1 - sub) * 255
    img = Image.fromarray(inv.astype(np.uint8))
    canvas = Image.new("L", (img.width + 2 * pad, img.height + 2 * pad), 255)
    canvas.paste(img, (pad, pad))
    if scale != 1:
        canvas = canvas.resize((canvas.width * scale, canvas.height * scale), interp)
    return np.asarray(canvas, dtype=np.uint8)


def preprocess(mask_bool, pipeline):
    m = mask_bool.astype(np.uint8)
    if pipeline == "raw":
        return (m * 255).astype(np.uint8)
    if pipeline == "inv_pad_up4":
        inv = Image.fromarray(((1 - m) * 255).astype(np.uint8))
        canvas = Image.new("L", (inv.width + 24, inv.height + 24), 255)
        canvas.paste(inv, (12, 12))
        return np.asarray(canvas.resize((canvas.width * 4, canvas.height * 4), Image.Resampling.BILINEAR), dtype=np.uint8)
    if pipeline == "inv_crop_pad2_up3":
        return crop_invert_pad_scale(m, margin=1, pad=2, scale=3, interp=Image.Resampling.BILINEAR)
    if pipeline == "inv_crop_pad6_up4":
        return crop_invert_pad_scale(m, margin=2, pad=6, scale=4, interp=Image.Resampling.BILINEAR)
    if pipeline == "cc4_crop_pad2_up3":
        clean = remove_small_cc(m, 4)
        return crop_invert_pad_scale(clean, margin=1, pad=2, scale=3, interp=Image.Resampling.BILINEAR)
    if pipeline == "cc4_crop_pad6_up4":
        clean = remove_small_cc(m, 4)
        return crop_invert_pad_scale(clean, margin=2, pad=6, scale=4, interp=Image.Resampling.BILINEAR)
    if pipeline == "cc4_close2_crop_pad6_up4":
        clean = remove_small_cc(m, 4)
        up2 = np.asarray(Image.fromarray(clean * 255).resize((clean.shape[1] * 2, clean.shape[0] * 2), Image.Resampling.NEAREST))
        closed = (cv2.morphologyEx(up2, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0).astype(np.uint8)
        return crop_invert_pad_scale(closed, margin=4, pad=12, scale=2, interp=Image.Resampling.BILINEAR)
    if pipeline == "cc4_open2_close2_up4":
        clean = remove_small_cc(m, 4)
        up2 = np.asarray(Image.fromarray(clean * 255).resize((clean.shape[1] * 2, clean.shape[0] * 2), Image.Resampling.NEAREST))
        k = np.ones((2, 2), np.uint8)
        opened = cv2.morphologyEx(up2, cv2.MORPH_OPEN, k)
        if not opened.any():
            opened = up2
        closed = (cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k) > 0).astype(np.uint8)
        return crop_invert_pad_scale(closed, margin=4, pad=12, scale=2, interp=Image.Resampling.BILINEAR)
    raise ValueError(f"Unknown pipeline: {pipeline}")


ALL_PIPELINES = (
    "raw",
    "inv_pad_up4",
    "inv_crop_pad2_up3",
    "inv_crop_pad6_up4",
    "cc4_crop_pad2_up3",
    "cc4_crop_pad6_up4",
    "cc4_close2_crop_pad6_up4",
    "cc4_open2_close2_up4",
)


class OCREngineRunner:
    """Runs Tesseract or EasyOCR deterministically with content-addressed caching."""

    def __init__(self, tesseract_exe, workers=6):
        self.tesseract_exe = tesseract_exe
        self.workers = workers
        self._easyocr_reader = None
        self.cache = {}

    @property
    def reader(self):
        if self._easyocr_reader is None:
            import easyocr
            self._easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        return self._easyocr_reader

    @staticmethod
    def _key(engine, pipeline, img):
        h = hashlib.sha256(img.tobytes()).hexdigest()
        return (engine, pipeline, img.shape[0], img.shape[1], h)

    def _run_tesseract_one(self, img, psm):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        cmd = [
            self.tesseract_exe,
            "stdin",
            "stdout",
            "--psm",
            str(psm),
            "-c",
            "load_system_dawg=0",
            "-c",
            "load_freq_dawg=0",
            "-c",
            f"tessedit_char_whitelist={ALLOWLIST}",
        ]
        res = subprocess.run(cmd, input=buf.getvalue(), capture_output=True)
        raw = res.stdout.decode("utf-8", errors="ignore").strip()
        return raw, normalize_text(raw)

    def _run_easyocr_one(self, img, mode):
        if mode == "recognize":
            res = self.reader.recognize(img, allowlist=ALLOWLIST, decoder="greedy")
        elif mode == "readtext":
            res = self.reader.readtext(img, allowlist=ALLOWLIST, decoder="greedy", detail=1, paragraph=False)
        else:
            raise ValueError(f"Unknown EasyOCR mode: {mode}")
        raw = " ".join(item[1] for item in res).strip()
        return raw, normalize_text(raw)

    def run_batch(self, engine, pipeline, masks):
        imgs = [preprocess(m, pipeline) for m in masks]
        keys = [self._key(engine, pipeline, im) for im in imgs]
        missing = [(i, k, imgs[i]) for i, k in enumerate(keys) if k not in self.cache]
        # Deduplicate within the missing list
        unique_missing = {}
        for _, k, im in missing:
            if k not in unique_missing:
                unique_missing[k] = im

        if unique_missing:
            m_keys = list(unique_missing.keys())
            m_imgs = [unique_missing[k] for k in m_keys]
            if engine.startswith("tesseract_psm"):
                psm = int(engine.replace("tesseract_psm", ""))
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    outs = list(pool.map(lambda im: self._run_tesseract_one(im, psm), m_imgs))
                for k, out in zip(m_keys, outs):
                    self.cache[k] = out
            elif engine.startswith("easyocr_"):
                mode = engine.replace("easyocr_", "")
                for k, im in zip(m_keys, m_imgs):
                    self.cache[k] = self._run_easyocr_one(im, mode)
            else:
                raise ValueError(f"Unknown engine: {engine}")

        return [self.cache[k] for k in keys]


@torch.inference_mode()
def generate_masks(out, split, n, seed, condition, variant="ordered8", verify_csv=False):
    models = load_models(out)
    csv_lookup = {}
    if verify_csv:
        with (out / "clips.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["condition"] == condition and row["input"] == variant:
                    csv_lookup[(int(row["index"]), row["model"])] = float(row["iou"])

    records = []
    for start in range(0, n, 8):
        indices = range(start, min(n, start + 8))
        x, y, meta = batch(indices, split, seed, "cpu", condition)
        if variant == "ordered8":
            video = x
        elif variant == "shuffled":
            rng = np.random.default_rng([seed, start, 42])
            video = torch.stack([clip[rng.permutation(8)] for clip in x])
        else:
            raise ValueError(f"Unsupported variant: {variant}")

        preds = {k: (model(video).sigmoid() >= t) for k, (model, t) in models.items()}
        preds["classical"] = torch.from_numpy(np.stack([classical(c) for c in video.numpy()]))
        preds["raw_frame"] = video[:, 0] > 0.5
        preds["ground_truth"] = y > 0.5

        if verify_csv:
            for model_name in ("static", "cnn3d", "convlstm", "classical"):
                ious, _ = overlap(preds[model_name], y)
                for m, j in zip(meta, ious.tolist()):
                    expected = csv_lookup[(m["index"], model_name)]
                    if abs(j - expected) > 1e-6:
                        raise AssertionError(
                            f"IoU mismatch for idx={m['index']} {condition}/{variant}/{model_name}: {j} vs {expected}"
                        )

        ious_by_model = {k: overlap(preds[k], y)[0].tolist() for k in ("static", "cnn3d", "convlstm", "classical")}
        for i, m in enumerate(meta):
            rec = {
                "meta": dict(m),
                "condition": condition,
                "input": variant,
                "masks": {src: preds[src][i].numpy().astype(bool) for src in SOURCES},
                "ious": {
                    "raw_frame": 0.0,
                    "ground_truth": 1.0,
                    **{k: float(ious_by_model[k][i]) for k in ("static", "cnn3d", "convlstm", "classical")},
                },
            }
            records.append(rec)
    return records


def summarize_records(rows):
    n = len(rows)
    exact_hits = [1 if r["exact_match"] else 0 for r in rows]
    edits = [r["edit_distance"] for r in rows]
    gt_lens = [len(r["gt_label"]) for r in rows]
    norm_sims = [max(0.0, 1.0 - r["edit_distance"] / max(len(r["gt_label"]), len(r["pred_text"]), 1)) for r in rows]
    empty_count = sum(1 for r in rows if r["pred_text"] == "")
    exact_count = sum(exact_hits)
    w_lo, w_hi = wilson_ci(exact_count, n)
    cer_info = bootstrap_cer_ci(edits, gt_lens)
    return {
        "n": n,
        "exact_count": exact_count,
        "exact_accuracy": exact_count / n,
        "exact_wilson_95ci": [w_lo, w_hi],
        "exact_bootstrap_95ci": bootstrap_mean_ci(exact_hits),
        "cer": cer_info["value"],
        "cer_bootstrap_95ci": [cer_info["low"], cer_info["high"]],
        "char_accuracy": max(0.0, 1.0 - cer_info["value"]),
        "char_accuracy_definition": "1 - (sum(Levenshtein(gt, pred)) / sum(len(gt)))",
        "mean_norm_edit_similarity": float(np.mean(norm_sims)),
        "total_gt_chars": int(sum(gt_lens)),
        "total_edit_distance": int(sum(edits)),
        "empty_count": empty_count,
        "mean_iou": float(np.mean([r["mask_iou"] for r in rows])),
    }


def evaluate_subset(runner, records, engine, pipeline):
    per_source_rows = {}
    for src in SOURCES:
        masks = [r["masks"][src] for r in records]
        preds = runner.run_batch(engine, pipeline, masks)
        src_rows = []
        for r, (raw_txt, norm_txt) in zip(records, preds):
            gt = r["meta"]["label"]
            dist = levenshtein(gt, norm_txt)
            src_rows.append(
                {
                    "index": r["meta"]["index"],
                    "condition": r["condition"],
                    "input": r["input"],
                    "source": src,
                    "engine": engine,
                    "pipeline": pipeline,
                    "gt_label": gt,
                    "raw_text": raw_txt,
                    "pred_text": norm_txt,
                    "exact_match": int(norm_txt == gt),
                    "edit_distance": dist,
                    "gt_len": len(gt),
                    "mask_iou": round(r["ious"][src], 6),
                    "face": r["meta"]["face"],
                    "dx": r["meta"]["dx"],
                    "dy": r["meta"]["dy"],
                    "dot": r["meta"]["dot"],
                }
            )
        per_source_rows[src] = src_rows
    return per_source_rows


def select_validation_configs(runner, val_records, include_readtext=False):
    candidates = []
    for psm in (7, 8):
        for pipe in ALL_PIPELINES:
            candidates.append((f"tesseract_psm{psm}", pipe))
    for pipe in ALL_PIPELINES:
        candidates.append(("easyocr_recognize", pipe))
    if include_readtext:
        for pipe in ("inv_crop_pad6_up4", "cc4_crop_pad6_up4"):
            candidates.append(("easyocr_readtext", pipe))

    val_sources = ("ground_truth", "cnn3d", "convlstm", "classical")
    sweep_results = []
    for engine, pipe in candidates:
        res_by_src = {}
        for src in val_sources:
            masks = [r["masks"][src] for r in val_records]
            preds = runner.run_batch(engine, pipe, masks)
            exact = sum(norm == r["meta"]["label"] for r, (_, norm) in zip(val_records, preds))
            edits = sum(levenshtein(r["meta"]["label"], norm) for r, (_, norm) in zip(val_records, preds))
            chars = sum(len(r["meta"]["label"]) for r in val_records)
            cer = edits / max(1, chars)
            res_by_src[src] = {
                "exact_count": exact,
                "exact_accuracy": exact / len(val_records),
                "cer": cer,
                "char_accuracy": max(0.0, 1.0 - cer),
            }
        mean_temporal_exact = float(np.mean([res_by_src[s]["exact_accuracy"] for s in TEMPORAL_SOURCES]))
        mean_temporal_cer = float(np.mean([res_by_src[s]["cer"] for s in TEMPORAL_SOURCES]))
        entry = {
            "engine": engine,
            "pipeline": pipe,
            "family": "tesseract" if engine.startswith("tesseract") else "easyocr",
            "ground_truth": res_by_src["ground_truth"],
            "cnn3d": res_by_src["cnn3d"],
            "convlstm": res_by_src["convlstm"],
            "classical": res_by_src["classical"],
            "mean_temporal_exact": mean_temporal_exact,
            "mean_temporal_cer": mean_temporal_cer,
        }
        sweep_results.append(entry)
        print(
            f"[val] {engine:18s} {pipe:24s} | GT={entry['ground_truth']['exact_accuracy']:.3f} "
            f"3D={entry['cnn3d']['exact_accuracy']:.3f} LSTM={entry['convlstm']['exact_accuracy']:.3f} "
            f"CL={entry['classical']['exact_accuracy']:.3f} | mean_tmp={mean_temporal_exact:.3f}",
            flush=True,
        )

    def rank_key(item):
        eligible = 1 if item["ground_truth"]["exact_accuracy"] >= 0.70 else 0
        # Break tiny ties in favor of higher GT ceiling, lower temporal CER, and simpler tesseract
        is_tess = 1 if item["family"] == "tesseract" else 0
        return (
            eligible,
            round(item["mean_temporal_exact"], 6),
            round(item["ground_truth"]["exact_accuracy"], 6),
            round(-item["mean_temporal_cer"], 6),
            is_tess,
        )

    ordered = sorted(sweep_results, key=rank_key, reverse=True)
    primary = ordered[0]
    secondary_pool = [c for c in ordered if c["family"] != primary["family"]]
    secondary = secondary_pool[0]
    return sweep_results, primary, secondary


def error_breakdown(per_source_rows):
    gt_rows = per_source_rows["ground_truth"]
    gt_by_idx = {r["index"]: r for r in gt_rows}
    breakdown = {}
    for src in SOURCES:
        if src == "ground_truth":
            continue
        rows = per_source_rows[src]
        gt_ok_rows = [r for r in rows if gt_by_idx[r["index"]]["exact_match"] == 1]
        agree = sum(1 for r in rows if r["pred_text"] == gt_by_idx[r["index"]]["pred_text"])
        both_ok = sum(1 for r in rows if r["exact_match"] == 1 and gt_by_idx[r["index"]]["exact_match"] == 1)
        gt_ok_model_fail = sum(1 for r in rows if r["exact_match"] == 0 and gt_by_idx[r["index"]]["exact_match"] == 1)
        gt_fail_model_ok = sum(1 for r in rows if r["exact_match"] == 1 and gt_by_idx[r["index"]]["exact_match"] == 0)
        gt_fail_same = sum(
            1
            for r in rows
            if r["exact_match"] == 0
            and gt_by_idx[r["index"]]["exact_match"] == 0
            and r["pred_text"] == gt_by_idx[r["index"]]["pred_text"]
        )
        gt_fail_diff = len(rows) - both_ok - gt_ok_model_fail - gt_fail_model_ok - gt_fail_same
        breakdown[src] = {
            "n_total": len(rows),
            "n_gt_ocr_exact": len(gt_ok_rows),
            "exact_given_gt_ocr_ok": (
                sum(r["exact_match"] for r in gt_ok_rows) / len(gt_ok_rows) if gt_ok_rows else 0.0
            ),
            "agreement_with_gt_ocr": agree / len(rows),
            "both_exact": both_ok,
            "gt_ok_model_failed": gt_ok_model_fail,
            "gt_failed_model_exact": gt_fail_model_ok,
            "both_failed_same_pred": gt_fail_same,
            "both_failed_diff_pred": gt_fail_diff,
        }
    return breakdown


def pick_examples(per_source_rows):
    by_src = {src: {r["index"]: r for r in rows} for src, rows in per_source_rows.items()}
    indices = sorted(by_src["ground_truth"].keys())

    def bundle(idx):
        return {
            "index": idx,
            "gt_label": by_src["ground_truth"][idx]["gt_label"],
            "face": by_src["ground_truth"][idx]["face"],
            "dx": by_src["ground_truth"][idx]["dx"],
            "dy": by_src["ground_truth"][idx]["dy"],
            "dot": by_src["ground_truth"][idx]["dot"],
            "outputs": {
                src: {
                    "pred_text": by_src[src][idx]["pred_text"],
                    "raw_text": by_src[src][idx]["raw_text"],
                    "exact_match": bool(by_src[src][idx]["exact_match"]),
                    "edit_distance": by_src[src][idx]["edit_distance"],
                    "mask_iou": by_src[src][idx]["mask_iou"],
                }
                for src in SOURCES
            },
        }

    # Showcase clips (0 and 46), moderate-IoU successes, GT OCR failures, and model-mask failures
    all_temporal_ok = [
        i
        for i in indices
        if all(by_src[s][i]["exact_match"] == 1 for s in ("ground_truth", "cnn3d", "convlstm", "classical"))
    ]
    moderate_iou_ok = sorted(all_temporal_ok, key=lambda i: by_src["cnn3d"][i]["mask_iou"])[:3]
    gt_ocr_failures = [i for i in indices if by_src["ground_truth"][i]["exact_match"] == 0][:5]
    recon_failures = [
        i
        for i in indices
        if by_src["ground_truth"][i]["exact_match"] == 1
        and (by_src["cnn3d"][i]["exact_match"] == 0 or by_src["convlstm"][i]["exact_match"] == 0)
    ][:5]
    return {
        "showcase_clips": [bundle(i) for i in (0, 46) if i in by_src["ground_truth"]],
        "moderate_iou_successes": [bundle(i) for i in moderate_iou_ok],
        "gt_ocr_ceiling_failures": [bundle(i) for i in gt_ocr_failures],
        "reconstruction_failures": [bundle(i) for i in recon_failures],
    }


def main(args):
    config = json.loads((args.out / "config.json").read_text())
    torch.set_num_threads(config["threads"])
    seed = config["seed"]

    tess_exe = find_tesseract()
    runner = OCREngineRunner(tess_exe, workers=args.workers)

    print("Generating validation masks (n=%d, seed=%d)..." % (args.val_samples, seed), flush=True)
    val_records = generate_masks(args.out, "validation", args.val_samples, seed, "standard", "ordered8", verify_csv=False)
    sweep_results, primary, secondary = select_validation_configs(
        runner, val_records, include_readtext=args.include_readtext_val
    )
    print(
        f"\nSelected primary: {primary['engine']} + {primary['pipeline']} "
        f"(val GT={primary['ground_truth']['exact_accuracy']:.3f}, val mean_temporal={primary['mean_temporal_exact']:.3f})"
    )
    print(
        f"Selected secondary: {secondary['engine']} + {secondary['pipeline']} "
        f"(val GT={secondary['ground_truth']['exact_accuracy']:.3f}, val mean_temporal={secondary['mean_temporal_exact']:.3f})"
    )

    if args.val_only:
        return

    eval_specs = [
        ("standard", "ordered8", True),
        ("font", "ordered8", False),
        ("stix", "ordered8", False),
        ("speed", "ordered8", False),
        ("speed4", "ordered8", False),
        ("standard", "shuffled", True),
    ]

    all_csv_rows = []
    summaries = []
    main_primary_rows = None
    main_raw_rows = None
    main_secondary_rows = None

    for condition, variant, verify in eval_specs:
        print(f"\nEvaluating {condition}/{variant} (n={args.samples})...", flush=True)
        records = generate_masks(args.out, "test", args.samples, seed, condition, variant, verify_csv=verify)

        # 1. Validation-selected primary engine & preprocessing
        res = evaluate_subset(runner, records, primary["engine"], primary["pipeline"])
        for src, rows in res.items():
            all_csv_rows.extend(rows)
            s = summarize_records(rows)
            summaries.append(
                {
                    "role": "primary",
                    "engine": primary["engine"],
                    "pipeline": primary["pipeline"],
                    "condition": condition,
                    "input": variant,
                    "source": src,
                    **s,
                }
            )
            print(
                f"  [primary] {src:12s}: exact={s['exact_count']:3d}/{s['n']} ({s['exact_accuracy']:.3f}) "
                f"char={s['char_accuracy']:.3f} CER={s['cer']:.3f}",
                flush=True,
            )

        if condition == "standard" and variant == "ordered8":
            main_primary_rows = res

            # 2. Raw baseline with primary engine
            res_raw = evaluate_subset(runner, records, primary["engine"], "raw")
            main_raw_rows = res_raw
            for src, rows in res_raw.items():
                all_csv_rows.extend(rows)
                s = summarize_records(rows)
                summaries.append(
                    {
                        "role": "raw_baseline",
                        "engine": primary["engine"],
                        "pipeline": "raw",
                        "condition": condition,
                        "input": variant,
                        "source": src,
                        **s,
                    }
                )
                print(
                    f"  [raw_base] {src:11s}: exact={s['exact_count']:3d}/{s['n']} ({s['exact_accuracy']:.3f}) "
                    f"char={s['char_accuracy']:.3f} CER={s['cer']:.3f}",
                    flush=True,
                )

            # 3. Secondary engine comparison
            res_sec = evaluate_subset(runner, records, secondary["engine"], secondary["pipeline"])
            main_secondary_rows = res_sec
            for src, rows in res_sec.items():
                all_csv_rows.extend(rows)
                s = summarize_records(rows)
                summaries.append(
                    {
                        "role": "secondary",
                        "engine": secondary["engine"],
                        "pipeline": secondary["pipeline"],
                        "condition": condition,
                        "input": variant,
                        "source": src,
                        **s,
                    }
                )
                print(
                    f"  [second]  {src:12s}: exact={s['exact_count']:3d}/{s['n']} ({s['exact_accuracy']:.3f}) "
                    f"char={s['char_accuracy']:.3f} CER={s['cer']:.3f}",
                    flush=True,
                )

    csv_path = args.out / "ocr_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_csv_rows)

    metrics = {
        "n": args.samples,
        "val_samples": args.val_samples,
        "seed": seed,
        "tesseract_exe": tess_exe,
        "selected_primary": primary,
        "selected_secondary": secondary,
        "validation_sweep": sweep_results,
        "summaries": summaries,
        "standard_ordered8_error_breakdown": {
            "primary": error_breakdown(main_primary_rows),
            "raw_baseline": error_breakdown(main_raw_rows),
            "secondary": error_breakdown(main_secondary_rows),
        },
        "examples": pick_examples(main_primary_rows),
    }
    metrics_path = args.out / "ocr_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved {csv_path} ({len(all_csv_rows)} rows) and {metrics_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--val-samples", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--include-readtext-val", action="store_true")
    main(parser.parse_args())
