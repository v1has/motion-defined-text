"""Classical font-aware template-matching recogniser using sequence-level DP.

Uses only the two known training fonts (DejaVuSans-Bold and DejaVuSansMono-Bold)
across rendered sizes (14-29 px), with zero privileged test metadata (no font,
size, label, or character-position hints). Vectorizes local IoU + Chamfer
distance-transform scoring via OpenCV matchTemplate, runs 1D sequence-level DP,
and rescores top composite hypotheses globally.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image, ImageDraw

from evaluate_ocr import (
    SOURCES,
    TEMPORAL_SOURCES,
    error_breakdown,
    generate_masks,
    levenshtein,
    summarize_records,
)
from recognizer import collect_disjoint_indices, generate_masks_for_indices
from stimulus import ALPHABET, FONTS, font as load_font

TRAIN_FONTS = FONTS[:2]  # ("DejaVuSans-Bold.ttf", "DejaVuSansMono-Bold.ttf")


def clean_mask(mask_bool, min_cc_area=0):
    m = mask_bool.astype(np.uint8)
    if min_cc_area <= 0 or not m.any():
        return m
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    clean = np.zeros_like(m)
    for idx in range(1, num):
        if stats[idx, cv2.CC_STAT_AREA] >= min_cc_area:
            clean[labels == idx] = 1
    return clean if clean.any() else m


def build_template_bank(sizes=range(14, 30)):
    """Pre-render 36 alphanumeric templates for training fonts using cap-height alignment."""
    bank = []
    for face in TRAIN_FONTS:
        for size in sizes:
            f = load_font(face, size)
            _, m_top, _, m_bot = f.getbbox("M")
            h_cap = max(1, m_bot - m_top)
            boxes = [f.getbbox(ch) for ch in ALPHABET]
            top_min = min(b[1] for b in boxes)
            bot_max = max(b[3] for b in boxes)
            h_full = max(h_cap, bot_max - top_min)

            templates_f = []
            ones_f = []
            advances = []
            widths = []
            areas = []
            for ch in ALPHABET:
                l, _, r, _ = f.getbbox(ch)
                adv = max(1, int(round(f.getlength(ch))))
                w = max(adv, r - l, 1)
                canvas = Image.new("1", (w, h_full))
                ImageDraw.Draw(canvas).text((-l, -top_min), ch, font=f, fill=1)
                arr = np.asarray(canvas, dtype=np.float32)
                templates_f.append(arr)
                ones_f.append(np.ones_like(arr, dtype=np.float32))
                advances.append(adv)
                widths.append(w)
                areas.append(float(arr.sum()))

            bank.append(
                {
                    "face": face,
                    "size": size,
                    "font_obj": f,
                    "top_min": top_min,
                    "h_cap": h_cap,
                    "h_full": h_full,
                    "templates_f": templates_f,
                    "ones_f": ones_f,
                    "advances": advances,
                    "widths": widths,
                    "areas": areas,
                }
            )
    return bank


def render_candidate_mask(entry, text, x0, y0, shape=(32, 80)):
    f = entry["font_obj"]
    l0, _, _, _ = f.getbbox(text)
    canvas = Image.new("1", (shape[1], shape[0]))
    ImageDraw.Draw(canvas).text((x0 - l0, y0 - entry["top_min"]), text, font=f, fill=1)
    return np.asarray(canvas, dtype=np.uint8)


def score_global(pred_mask, dt_pred_fg, cand_mask, chamfer_w):
    inter = int((pred_mask & cand_mask).sum())
    union = int((pred_mask | cand_mask).sum())
    iou = inter / max(1, union)
    if chamfer_w == 0.0:
        return iou
    fwd = float(dt_pred_fg[cand_mask > 0].mean()) if cand_mask.any() else 10.0
    dt_cand = cv2.distanceTransform(1 - cand_mask, cv2.DIST_L2, 3)
    bwd = float(dt_cand[pred_mask > 0].mean()) if pred_mask.any() else 10.0
    return iou - chamfer_w * 0.5 * (fwd + bwd)


def recognize_mask_dp(mask_bool, bank, chamfer_w=0.15, min_cc_area=4):
    """Unprivileged sequence-level DP + composite mask rescoring on a 32x80 binary mask."""
    raw_m = mask_bool.astype(np.uint8)
    if not raw_m.any():
        return ""
    m = clean_mask(raw_m, min_cc_area=min_cc_area)
    row_sums = m.sum(axis=1)
    dense_rows = np.where(row_sums >= 2)[0]
    if len(dense_rows) == 0:
        dense_rows = np.where(row_sums >= 1)[0]
    y_min, y_max = int(dense_rows.min()), int(dense_rows.max())
    est_h = y_max - y_min + 1

    col_sums = m.sum(axis=0)
    dense_cols = np.where(col_sums >= 1)[0]
    x_min, x_max = int(dense_cols.min()), int(dense_cols.max())

    dt_m_fg = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    H, W = m.shape

    best_global_score = -1e9
    best_text = ""

    # Match cap height or full height within +/- 1 px first (fallback to +/- 2 px if low score)
    primary = [e for e in bank if abs(e["h_cap"] - est_h) <= 1 or abs(e["h_full"] - est_h) <= 1]
    secondary = [e for e in bank if e not in primary and (abs(e["h_cap"] - est_h) <= 2 or abs(e["h_full"] - est_h) <= 2)]
    if not primary:
        primary = sorted(bank, key=lambda e: min(abs(e["h_cap"] - est_h), abs(e["h_full"] - est_h)))[:4]

    def run_candidates(cand_list):
        nonlocal best_global_score, best_text
        for entry in cand_list:
            h_full = entry["h_full"]
            templates_f = entry["templates_f"]
            ones_f = entry["ones_f"]
            advances = entry["advances"]
            widths = entry["widths"]
            areas = entry["areas"]

            for dy in (-1, 0, 1):
                y0 = y_min + dy
                if y0 < 0 or y0 + entry["h_cap"] > H:
                    continue
                h_avail = min(h_full, H - y0)
                m_strip = np.zeros((h_full, W), dtype=np.float32)
                m_strip[:h_avail, :] = m[y0 : y0 + h_avail, :]
                dt_strip = np.full((h_full, W), 4.0, dtype=np.float32)
                dt_strip[:h_avail, :] = dt_m_fg[y0 : y0 + h_avail, :]

                x_lo = max(0, x_min - 3)
                x_hi = min(W - 1, x_max + 3)
                span_w = x_hi - x_lo + 1
                score_mat = np.full((len(ALPHABET), span_w), -1e9, dtype=np.float32)
                for c_idx in range(len(ALPHABET)):
                    w_c = widths[c_idx]
                    if x_lo > W - w_c:
                        continue
                    x_end = min(W, x_hi + w_c)
                    sub_m = m_strip[:, x_lo:x_end]
                    sub_dt = dt_strip[:, x_lo:x_end]
                    if sub_m.shape[1] < w_c:
                        continue
                    inter = cv2.matchTemplate(sub_m, templates_f[c_idx], cv2.TM_CCORR)[0]
                    m_sum = cv2.matchTemplate(sub_m, ones_f[c_idx], cv2.TM_CCORR)[0]
                    area_c = areas[c_idx]
                    union = np.maximum(1.0, m_sum + area_c - inter)
                    iou = inter / union
                    if chamfer_w > 0.0:
                        chamfer = cv2.matchTemplate(sub_dt, templates_f[c_idx], cv2.TM_CCORR)[0] / max(1.0, area_c)
                        sc = iou - chamfer_w * chamfer
                    else:
                        sc = iou
                    n_valid = min(span_w, len(sc))
                    score_mat[c_idx, :n_valid] = sc[:n_valid]

                top_per_col = {}
                for off in range(span_w):
                    col = score_mat[:, off]
                    best_ids = np.argpartition(col, -5)[-5:]
                    top_per_col[x_lo + off] = [(float(col[c]), int(c)) for c in best_ids if col[c] > -1e8]

                layer0 = {}
                for x0 in range(max(x_lo, x_min - 2), min(x_hi + 1, x_min + 4)):
                    for sc, c_idx in top_per_col.get(x0, ()):
                        end_x = x0 + advances[c_idx]
                        lst = layer0.get(end_x, [])
                        lst.append((sc, x0, ALPHABET[c_idx]))
                        lst.sort(reverse=True)
                        layer0[end_x] = lst[:2]

                dp_layers = [layer0]
                top_hyps = []
                for length in range(2, 5):
                    prev_layer = dp_layers[-1]
                    cur_layer = {}
                    for prev_end_x, items in prev_layer.items():
                        for prev_sc, x0_start, prefix in items:
                            for x_k in range(max(x_lo, prev_end_x - 1), min(x_hi + 1, prev_end_x + 2)):
                                for sc_k, c_idx in top_per_col.get(x_k, ()):
                                    new_end = x_k + advances[c_idx]
                                    new_sc = prev_sc + sc_k
                                    lst = cur_layer.get(new_end, [])
                                    lst.append((new_sc, x0_start, prefix + ALPHABET[c_idx]))
                                    if len(lst) > 4:
                                        lst.sort(reverse=True)
                                        lst = lst[:2]
                                    cur_layer[new_end] = lst
                    for k_end in cur_layer:
                        cur_layer[k_end].sort(reverse=True)
                        cur_layer[k_end] = cur_layer[k_end][:2]
                    dp_layers.append(cur_layer)

                    for end_x, items in cur_layer.items():
                        if abs((end_x - 1) - x_max) <= 5:
                            for tot_sc, x0_start, seq in items:
                                top_hyps.append((tot_sc / length, x0_start, seq))

                if not top_hyps:
                    continue
                top_hyps.sort(reverse=True)
                seen_seq = set()
                checked = 0
                for _, x0_start, seq in top_hyps:
                    if (seq, x0_start) in seen_seq:
                        continue
                    seen_seq.add((seq, x0_start))
                    cand_m = render_candidate_mask(entry, seq, x0_start, y0, shape=(H, W))
                    g_sc = score_global(m, dt_m_fg, cand_m, chamfer_w)
                    if g_sc > best_global_score:
                        best_global_score = g_sc
                        best_text = seq
                    checked += 1
                    if checked >= 5:
                        break

    run_candidates(primary)
    if best_global_score < 0.45 and secondary:
        run_candidates(secondary)

    return best_text


def batch_recognize_cached(masks, pool, cache, bank, chamfer_w, min_cc_area):
    keys = [(chamfer_w, min_cc_area, hashlib.sha256(m.astype(np.uint8).tobytes()).hexdigest()) for m in masks]
    missing = {}
    for m, k in zip(masks, keys):
        if k not in cache and k not in missing:
            missing[k] = m.astype(np.uint8)
    if missing:
        m_keys = list(missing.keys())
        m_list = [missing[k] for k in m_keys]
        if pool is not None:
            outs = list(
                pool.map(lambda m: recognize_mask_dp(m, bank, chamfer_w=chamfer_w, min_cc_area=min_cc_area), m_list)
            )
        else:
            outs = [recognize_mask_dp(m, bank, chamfer_w=chamfer_w, min_cc_area=min_cc_area) for m in m_list]
        for k, out in zip(m_keys, outs):
            cache[k] = out
    return [cache[k] for k in keys]


def select_validation_config(pool, cache, bank, val_records):
    configs = [
        (0.0, 0),
        (0.10, 0),
        (0.15, 4),
    ]
    sweep = []
    val_sources = ("ground_truth", "cnn3d", "convlstm", "classical")
    for chamfer_w, min_cc in configs:
        res_by_src = {}
        t0 = time.monotonic()
        total_clips = 0
        for src in val_sources:
            preds = batch_recognize_cached([r["masks"][src] for r in val_records], pool, cache, bank, chamfer_w, min_cc)
            total_clips += len(preds)
            exact = sum(p == r["meta"]["label"] for p, r in zip(preds, val_records))
            edits = sum(levenshtein(r["meta"]["label"], p) for p, r in zip(preds, val_records))
            chars = sum(len(r["meta"]["label"]) for r in val_records)
            cer = edits / max(1, chars)
            res_by_src[src] = {
                "exact_count": exact,
                "exact_accuracy": exact / len(val_records),
                "cer": cer,
                "char_accuracy": max(0.0, 1.0 - cer),
            }
        ms_per_clip = 1000.0 * (time.monotonic() - t0) / max(1, total_clips)
        mean_tmp = float(np.mean([res_by_src[s]["exact_accuracy"] for s in TEMPORAL_SOURCES]))
        entry = {
            "chamfer_w": chamfer_w,
            "min_cc_area": min_cc,
            "ms_per_clip_parallel": round(ms_per_clip, 2),
            "ground_truth": res_by_src["ground_truth"],
            "cnn3d": res_by_src["cnn3d"],
            "convlstm": res_by_src["convlstm"],
            "classical": res_by_src["classical"],
            "mean_temporal_exact": mean_tmp,
        }
        sweep.append(entry)
        print(
            f"[val] chamfer={chamfer_w:.2f} cc_min={min_cc} ({ms_per_clip:.1f} ms/clip wall) | "
            f"GT={entry['ground_truth']['exact_accuracy']:.3f} 3D={entry['cnn3d']['exact_accuracy']:.3f} "
            f"LSTM={entry['convlstm']['exact_accuracy']:.3f} CL={entry['classical']['exact_accuracy']:.3f} "
            f"| mean_tmp={mean_tmp:.3f}",
            flush=True,
        )
    best = max(
        sweep,
        key=lambda e: (round(e["mean_temporal_exact"], 6), round(e["ground_truth"]["exact_accuracy"], 6)),
    )
    return sweep, best


def eval_split_with_latency(pool, cache, bank, records, chamfer_w, min_cc_area):
    per_source_rows = {}
    latencies_ms = {}
    for src in SOURCES:
        rows = []
        t0 = time.monotonic()
        preds = batch_recognize_cached([r["masks"][src] for r in records], pool, cache, bank, chamfer_w, min_cc_area)
        latencies_ms[src] = 1000.0 * (time.monotonic() - t0) / max(1, len(records))
        for r, pred in zip(records, preds):
            gt = r["meta"]["label"]
            rows.append(
                {
                    "split_tag": r.get("split_tag", "orig_test"),
                    "index": r["meta"]["index"],
                    "condition": r["condition"],
                    "input": r["input"],
                    "source": src,
                    "engine": "template_dp",
                    "pipeline": f"chamfer{chamfer_w}_cc{min_cc_area}",
                    "gt_label": gt,
                    "raw_text": pred,
                    "pred_text": pred,
                    "exact_match": int(pred == gt),
                    "edit_distance": levenshtein(gt, pred),
                    "gt_len": len(gt),
                    "mask_iou": round(r["ious"][src], 6),
                    "face": r["meta"]["face"],
                    "size": r["meta"]["size"],
                    "dx": r["meta"]["dx"],
                    "dy": r["meta"]["dy"],
                    "dot": r["meta"]["dot"],
                }
            )
        per_source_rows[src] = rows
    return per_source_rows, latencies_ms


def main(args):
    cv2.setNumThreads(1)
    config = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
    seed = config["seed"]
    bank = build_template_bank()
    val_records = generate_masks(args.out, "validation", args.val_samples, seed, "standard", "ordered8", verify_csv=False)
    cache = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sweep, best = select_validation_config(pool, cache, bank, val_records)
        print(
            f"\nSelected Template DP: chamfer_w={best['chamfer_w']}, min_cc_area={best['min_cc_area']} "
            f"(val GT={best['ground_truth']['exact_accuracy']:.3f}, mean_tmp={best['mean_temporal_exact']:.3f})",
            flush=True,
        )
        if args.val_only:
            return

        # Measure true single-clip serial CPU latency on 32 standard clips (no cache)
        sample_recs = generate_masks(args.out, "test", 32, seed, "standard", "ordered8", verify_csv=False)
        t_lat = time.monotonic()
        for r in sample_recs:
            recognize_mask_dp(r["masks"]["cnn3d"], bank, chamfer_w=best["chamfer_w"], min_cc_area=best["min_cc_area"])
        serial_ms_per_clip = round(1000.0 * (time.monotonic() - t_lat) / len(sample_recs), 2)
        print(f"Measured serial CPU latency: {serial_ms_per_clip:.1f} ms/clip", flush=True)

        eval_specs = [
            ("standard", "ordered8", True),
            ("font", "ordered8", False),
            ("stix", "ordered8", False),
            ("speed", "ordered8", False),
            ("speed4", "ordered8", False),
            ("standard", "shuffled", True),
        ]

        all_rows = []
        summaries = []
        orig_main_rows = None
        fresh_main_rows = None
        orig_labels = set()

        print(f"\nEvaluating Template DP on original test set (seed={seed}, n={args.samples})...", flush=True)
        for condition, variant, verify in eval_specs:
            records = generate_masks(args.out, "test", args.samples, seed, condition, variant, verify_csv=verify)
            for r in records:
                r["split_tag"] = "orig_test"
                orig_labels.add(r["meta"]["label"])
            res, lat = eval_split_with_latency(pool, cache, bank, records, best["chamfer_w"], best["min_cc_area"])
            if condition == "standard" and variant == "ordered8":
                orig_main_rows = res
            for src, rows in res.items():
                all_rows.extend(rows)
                s = summarize_records(rows)
                s["ms_per_clip_parallel"] = round(lat[src], 2)
                summaries.append(
                    {
                        "split_tag": "orig_test",
                        "role": "template_dp",
                        "engine": "template_dp",
                        "pipeline": f"chamfer{best['chamfer_w']}_cc{best['min_cc_area']}",
                        "condition": condition,
                        "input": variant,
                        "source": src,
                        **s,
                    }
                )
                print(
                    f"  [orig_test {condition}/{variant}] {src:12s}: exact={s['exact_count']:3d}/{s['n']} "
                    f"({s['exact_accuracy']:.3f}) char={s['char_accuracy']:.3f}",
                    flush=True,
                )

        fresh_indices, fresh_labels = collect_disjoint_indices(args.samples, args.fresh_seed, orig_labels)
        assert fresh_labels.isdisjoint(orig_labels)
        print(f"\nEvaluating Template DP on fresh disjoint test set (seed={args.fresh_seed}, n={len(fresh_indices)})...", flush=True)
        for condition, variant, _ in eval_specs:
            records = generate_masks_for_indices(
                args.out, fresh_indices, "test", args.fresh_seed, condition, variant, "fresh_test"
            )
            res, lat = eval_split_with_latency(pool, cache, bank, records, best["chamfer_w"], best["min_cc_area"])
            if condition == "standard" and variant == "ordered8":
                fresh_main_rows = res
            for src, rows in res.items():
                all_rows.extend(rows)
                s = summarize_records(rows)
                s["ms_per_clip_parallel"] = round(lat[src], 2)
                summaries.append(
                    {
                        "split_tag": "fresh_test",
                        "role": "template_dp",
                        "engine": "template_dp",
                        "pipeline": f"chamfer{best['chamfer_w']}_cc{best['min_cc_area']}",
                        "condition": condition,
                        "input": variant,
                        "source": src,
                        **s,
                    }
                )
                print(
                    f"  [fresh_test {condition}/{variant}] {src:12s}: exact={s['exact_count']:3d}/{s['n']} "
                    f"({s['exact_accuracy']:.3f}) char={s['char_accuracy']:.3f}",
                    flush=True,
                )

    csv_path = args.out / "template_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    metrics = {
        "n": args.samples,
        "val_samples": args.val_samples,
        "orig_seed": seed,
        "fresh_seed": args.fresh_seed,
        "training_fonts_only": list(TRAIN_FONTS),
        "serial_ms_per_clip": serial_ms_per_clip,
        "selected": best,
        "validation_sweep": sweep,
        "summaries": summaries,
        "error_breakdown": {
            "orig_test": error_breakdown(orig_main_rows),
            "fresh_test": error_breakdown(fresh_main_rows),
        },
    }
    metrics_path = args.out / "template_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved {csv_path} ({len(all_rows)} rows) and {metrics_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--val-samples", type=int, default=64)
    parser.add_argument("--fresh-seed", type=int, default=4242)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-only", action="store_true")
    main(parser.parse_args())
