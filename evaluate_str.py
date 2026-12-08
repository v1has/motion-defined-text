"""Evaluate pretrained PARSeq (context-free NAR & AR) and SVTRv2 (CTC) on motion-defined text.

Reuses the exact stimulus splits, checkpoints, and clip-IoU verification from
evaluate_ocr.py, selecting preprocessing strictly on validation (n=64) without
dictionaries or language-model rescoring, and saves results to str_predictions.csv
and str_metrics.json so prior EasyOCR/Tesseract artifacts remain untouched.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms as T

from evaluate_ocr import (
    ALLOWLIST,
    SOURCES,
    TEMPORAL_SOURCES,
    crop_invert_pad_scale,
    error_breakdown,
    generate_masks,
    levenshtein,
    normalize_text,
    pick_examples,
    preprocess as base_preprocess,
    remove_small_cc,
    summarize_records,
)

STR_PIPELINES = (
    "raw",
    "inv_full",
    "inv_crop_pad2",
    "inv_crop_pad2_up3",
    "cc4_crop_pad2_up3",
    "cc4_close2_crop_pad2_up3",
)


def str_preprocess(mask_bool, pipeline):
    m = mask_bool.astype(np.uint8)
    if pipeline == "inv_full":
        return ((1 - m) * 255).astype(np.uint8)
    if pipeline == "inv_crop_pad2":
        return crop_invert_pad_scale(m, margin=1, pad=2, scale=1, interp=Image.Resampling.NEAREST)
    if pipeline == "cc4_close2_crop_pad2_up3":
        clean = remove_small_cc(m, 4)
        up2 = np.asarray(
            Image.fromarray(clean * 255).resize((clean.shape[1] * 2, clean.shape[0] * 2), Image.Resampling.NEAREST)
        )
        closed = (cv2.morphologyEx(up2, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0).astype(np.uint8)
        return crop_invert_pad_scale(closed, margin=2, pad=4, scale=2, interp=Image.Resampling.BILINEAR)
    return base_preprocess(mask_bool, pipeline)


class STRRunner:
    """Batched CPU runner for PARSeq (NAR/AR) and SVTRv2 (CTC) with content caching."""

    def __init__(self, batch_size=16):
        self.batch_size = batch_size
        self.cache = {}
        self.parseq_tfm = T.Compose(
            [T.Resize((32, 128), T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(0.5, 0.5)]
        )
        self._models = {}

    def _get_parseq(self, decode_ar, refine_iters):
        key = ("parseq", decode_ar, refine_iters)
        if key not in self._models:
            model = torch.hub.load(
                "baudm/parseq",
                "parseq",
                pretrained=True,
                decode_ar=decode_ar,
                refine_iters=refine_iters,
                trust_repo=True,
            ).eval()
            alnum_set = set(ALLOWLIST + ALLOWLIST.lower())
            out_dim = model.model.head.out_features
            allowed_ids = [model.tokenizer.eos_id] + [
                idx for idx, tok in enumerate(model.tokenizer._itos[:out_dim]) if tok in alnum_set
            ]
            mask = torch.full((out_dim,), -1e9, dtype=torch.float32)
            mask[allowed_ids] = 0.0
            self._models[key] = (model, mask)
        return self._models[key]

    def _get_svtrv2(self):
        if "svtrv2" not in self._models:
            from openocr.tools.infer_rec import OpenRecognizer

            rec = OpenRecognizer(mode="server", backend="torch", use_gpu="false")
            chars = rec.post_process_class.character
            alnum_set = set(ALLOWLIST + ALLOWLIST.lower())
            allowed_ids = [0] + [idx for idx, ch in enumerate(chars) if ch in alnum_set]
            mask = torch.full((len(chars),), -1e9, dtype=torch.float32)
            mask[allowed_ids] = 0.0
            self._models["svtrv2"] = (rec, mask)
        return self._models["svtrv2"]

    @staticmethod
    def _key(engine, pipeline, img):
        h = hashlib.sha256(img.tobytes()).hexdigest()
        return (engine, pipeline, img.shape[0], img.shape[1], h)

    @torch.inference_mode()
    def _run_parseq(self, imgs, decode_ar, refine_iters, alnum_only):
        model, logit_bias = self._get_parseq(decode_ar, refine_iters)
        outs = []
        for start in range(0, len(imgs), self.batch_size):
            chunk = imgs[start : start + self.batch_size]
            tensors = torch.stack([self.parseq_tfm(Image.fromarray(im).convert("RGB")) for im in chunk])
            logits = model(tensors)
            if alnum_only:
                logits = logits + logit_bias.to(logits.device)
            preds, _ = model.tokenizer.decode(logits.softmax(-1))
            for raw in preds:
                outs.append((raw, normalize_text(raw)))
        return outs

    @torch.inference_mode()
    def _run_svtrv2(self, imgs, alnum_only):
        rec, logit_bias = self._get_svtrv2()
        chars = rec.post_process_class.character
        outs = []
        for start in range(0, len(imgs), self.batch_size):
            chunk = imgs[start : start + self.batch_size]
            batch_data = []
            max_h, max_w = 0, 0
            for im in chunk:
                rgb = np.repeat(im[:, :, None], 3, axis=2)
                transformed = rec.transform({"image": rgb}, rec.ops[1:])
                arr = transformed[0] if isinstance(transformed[0], np.ndarray) else transformed[0].numpy()
                h, w = arr.shape[-2:]
                max_h = max(max_h, h)
                max_w = max(max_w, w)
                batch_data.append(arr)
            padded = np.zeros((len(batch_data), 3, max_h, max_w), dtype=np.float32)
            for i, arr in enumerate(batch_data):
                h, w = arr.shape[-2:]
                padded[i, :, :h, :w] = arr
            logits = rec.model(torch.from_numpy(padded).to(rec.device), None)
            if alnum_only:
                logits = logits + logit_bias.to(logits.device)
                idx_seq = logits.argmax(dim=-1).cpu().numpy()
                for seq in idx_seq:
                    collapsed = []
                    prev = -1
                    for idx in seq:
                        if idx != 0 and idx != prev:
                            collapsed.append(chars[int(idx)])
                        prev = int(idx)
                    raw = "".join(collapsed)
                    outs.append((raw, normalize_text(raw)))
            else:
                post = rec.post_process_class(logits, torch_tensor=True)
                for text, _ in post:
                    outs.append((text, normalize_text(text)))
        return outs

    def run_batch(self, engine, pipeline, masks):
        imgs = [str_preprocess(m, pipeline) for m in masks]
        keys = [self._key(engine, pipeline, im) for im in imgs]
        unique_missing = {}
        for im, k in zip(imgs, keys):
            if k not in self.cache and k not in unique_missing:
                unique_missing[k] = im

        if unique_missing:
            m_keys = list(unique_missing.keys())
            m_imgs = [unique_missing[k] for k in m_keys]
            # Share one forward pass across raw and alnum decoding for the same image
            if engine in ("parseq_nar_raw", "parseq_nar_alnum"):
                model, logit_bias = self._get_parseq(decode_ar=False, refine_iters=0)
                with torch.inference_mode():
                    for start in range(0, len(m_imgs), self.batch_size):
                        chunk_keys = m_keys[start : start + self.batch_size]
                        chunk_imgs = m_imgs[start : start + self.batch_size]
                        tensors = torch.stack([self.parseq_tfm(Image.fromarray(im).convert("RGB")) for im in chunk_imgs])
                        logits = model(tensors)
                        preds_raw, _ = model.tokenizer.decode(logits.softmax(-1))
                        preds_aln, _ = model.tokenizer.decode((logits + logit_bias.to(logits.device)).softmax(-1))
                        for (_, _, h_r, w_r, digest), r_txt, a_txt in zip(chunk_keys, preds_raw, preds_aln):
                            self.cache[("parseq_nar_raw", pipeline, h_r, w_r, digest)] = (r_txt, normalize_text(r_txt))
                            self.cache[("parseq_nar_alnum", pipeline, h_r, w_r, digest)] = (a_txt, normalize_text(a_txt))
            elif engine == "parseq_ar_alnum":
                outs = self._run_parseq(m_imgs, decode_ar=True, refine_iters=1, alnum_only=True)
                for k, out in zip(m_keys, outs):
                    self.cache[k] = out
            elif engine in ("svtrv2_ctc_raw", "svtrv2_ctc_alnum"):
                rec, logit_bias = self._get_svtrv2()
                chars = rec.post_process_class.character
                with torch.inference_mode():
                    for start in range(0, len(m_imgs), self.batch_size):
                        chunk_keys = m_keys[start : start + self.batch_size]
                        chunk_imgs = m_imgs[start : start + self.batch_size]
                        batch_data = []
                        max_h, max_w = 0, 0
                        for im in chunk_imgs:
                            rgb = np.repeat(im[:, :, None], 3, axis=2)
                            transformed = rec.transform({"image": rgb}, rec.ops[1:])
                            arr = transformed[0] if isinstance(transformed[0], np.ndarray) else transformed[0].numpy()
                            h, w = arr.shape[-2:]
                            max_h, max_w = max(max_h, h), max(max_w, w)
                            batch_data.append(arr)
                        padded = np.zeros((len(batch_data), 3, max_h, max_w), dtype=np.float32)
                        for i, arr in enumerate(batch_data):
                            h, w = arr.shape[-2:]
                            padded[i, :, :h, :w] = arr
                        logits = rec.model(torch.from_numpy(padded).to(rec.device), None)
                        post = rec.post_process_class(logits, torch_tensor=True)
                        idx_seq = (logits + logit_bias.to(logits.device)).argmax(dim=-1).cpu().numpy()
                        for (_, _, h_r, w_r, digest), (raw_txt, _), seq in zip(chunk_keys, post, idx_seq):
                            collapsed, prev = [], -1
                            for idx in seq:
                                if idx != 0 and idx != prev:
                                    collapsed.append(chars[int(idx)])
                                prev = int(idx)
                            aln_txt = "".join(collapsed)
                            self.cache[("svtrv2_ctc_raw", pipeline, h_r, w_r, digest)] = (raw_txt, normalize_text(raw_txt))
                            self.cache[("svtrv2_ctc_alnum", pipeline, h_r, w_r, digest)] = (aln_txt, normalize_text(aln_txt))
            else:
                raise ValueError(f"Unknown STR engine: {engine}")

        return [self.cache[k] for k in keys]


def evaluate_subset(runner, records, engine, pipeline):
    per_source_rows = {}
    for src in SOURCES:
        masks = [r["masks"][src] for r in records]
        preds = runner.run_batch(engine, pipeline, masks)
        src_rows = []
        for r, (raw_txt, norm_txt) in zip(records, preds):
            gt = r["meta"]["label"]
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
                    "edit_distance": levenshtein(gt, norm_txt),
                    "gt_len": len(gt),
                    "mask_iou": round(r["ious"][src], 6),
                    "face": r["meta"]["face"],
                    "size": r["meta"]["size"],
                    "dx": r["meta"]["dx"],
                    "dy": r["meta"]["dy"],
                    "dot": r["meta"]["dot"],
                }
            )
        per_source_rows[src] = src_rows
    return per_source_rows


def select_str_configs(runner, val_records):
    candidates = []
    for eng in ("parseq_nar_raw", "parseq_nar_alnum", "svtrv2_ctc_raw", "svtrv2_ctc_alnum"):
        for pipe in STR_PIPELINES:
            candidates.append((eng, pipe))

    val_sources = ("ground_truth", "cnn3d", "convlstm", "classical")
    sweep = []
    for eng, pipe in candidates:
        res_by_src = {}
        for src in val_sources:
            preds = runner.run_batch(eng, pipe, [r["masks"][src] for r in val_records])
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
        mean_tmp_exact = float(np.mean([res_by_src[s]["exact_accuracy"] for s in TEMPORAL_SOURCES]))
        mean_tmp_cer = float(np.mean([res_by_src[s]["cer"] for s in TEMPORAL_SOURCES]))
        family = "parseq" if eng.startswith("parseq") else "svtrv2"
        entry = {
            "engine": eng,
            "pipeline": pipe,
            "family": family,
            "ground_truth": res_by_src["ground_truth"],
            "cnn3d": res_by_src["cnn3d"],
            "convlstm": res_by_src["convlstm"],
            "classical": res_by_src["classical"],
            "mean_temporal_exact": mean_tmp_exact,
            "mean_temporal_cer": mean_tmp_cer,
        }
        sweep.append(entry)
        print(
            f"[val] {eng:16s} {pipe:24s} | GT={entry['ground_truth']['exact_accuracy']:.3f} "
            f"3D={entry['cnn3d']['exact_accuracy']:.3f} LSTM={entry['convlstm']['exact_accuracy']:.3f} "
            f"CL={entry['classical']['exact_accuracy']:.3f} | mean_tmp={mean_tmp_exact:.3f}",
            flush=True,
        )

    def best_for_family(fam):
        pool = [c for c in sweep if c["family"] == fam]
        return max(
            pool,
            key=lambda item: (
                1 if item["ground_truth"]["exact_accuracy"] >= 0.70 else 0,
                round(item["mean_temporal_exact"], 6),
                round(item["ground_truth"]["exact_accuracy"], 6),
                round(-item["mean_temporal_cer"], 6),
            ),
        )

    return sweep, best_for_family("parseq"), best_for_family("svtrv2")


def align_char_ops(gt, pred):
    """Return list of (op, gt_char, pred_char) for minimal-edit alignment."""
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if gt[i - 1] == pred[j - 1] else 1):
            ops.append(("ok" if gt[i - 1] == pred[j - 1] else "sub", gt[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", gt[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", pred[j - 1]))
            j -= 1
    return list(reversed(ops))


def analyze_errors(records, per_source_rows):
    """Quantify visual ambiguity, stroke fragmentation, contour fusion, and resolution factors."""
    rec_by_idx = {r["meta"]["index"]: r for r in records}
    out = {}
    for src in ("ground_truth", "cnn3d", "convlstm", "classical"):
        rows = per_source_rows[src]
        sub_pairs = Counter()
        del_chars = Counter()
        ins_chars = Counter()
        op_counts = Counter()

        ok_stats, fail_stats = defaultdict(list), defaultdict(list)
        by_dot = defaultdict(list)
        by_len = defaultdict(list)
        by_size = defaultdict(list)

        for row in rows:
            idx = row["index"]
            rec = rec_by_idx[idx]
            gt_mask = rec["masks"]["ground_truth"].astype(np.uint8)
            pred_mask = rec["masks"][src].astype(np.uint8)
            cc_gt = cv2.connectedComponentsWithStats(gt_mask, connectivity=8)[0] - 1
            cc_pred = cv2.connectedComponentsWithStats(pred_mask, connectivity=8)[0] - 1
            inter = int((gt_mask & pred_mask).sum())
            recall = inter / max(1, int(gt_mask.sum()))
            precision = inter / max(1, int(pred_mask.sum()))

            bucket = ok_stats if row["exact_match"] else fail_stats
            bucket["iou"].append(row["mask_iou"])
            bucket["recall"].append(recall)
            bucket["precision"].append(precision)
            bucket["cc_diff"].append(cc_pred - cc_gt)
            bucket["fragmented"].append(1 if cc_pred > cc_gt else 0)
            bucket["fused"].append(1 if cc_pred < cc_gt else 0)

            by_dot[f"dot_{row['dot']}"].append(row["exact_match"])
            by_len[f"len_{row['gt_len']}"].append(row["exact_match"])
            size_bin = "size_le22" if row["size"] <= 22 else ("size_23_25" if row["size"] <= 25 else "size_ge26")
            by_size[size_bin].append(row["exact_match"])

            if not row["exact_match"]:
                for op, gc, pc in align_char_ops(row["gt_label"], row["pred_text"]):
                    op_counts[op] += 1
                    if op == "sub":
                        sub_pairs[f"{gc}->{pc}"] += 1
                    elif op == "del":
                        del_chars[gc] += 1
                    elif op == "ins":
                        ins_chars[pc] += 1

        def summarize_bucket(b):
            if not b["iou"]:
                return {"count": 0}
            return {
                "count": len(b["iou"]),
                "mean_iou": float(np.mean(b["iou"])),
                "mean_recall": float(np.mean(b["recall"])),
                "mean_precision": float(np.mean(b["precision"])),
                "mean_cc_diff": float(np.mean(b["cc_diff"])),
                "frac_fragmented_cc_gt": float(np.mean(b["fragmented"])),
                "frac_fused_cc_lt": float(np.mean(b["fused"])),
            }

        out[src] = {
            "exact_count": sum(r["exact_match"] for r in rows),
            "n": len(rows),
            "edit_ops_on_failures": dict(op_counts),
            "top_substitutions": sub_pairs.most_common(12),
            "top_deletions": del_chars.most_common(8),
            "top_insertions": ins_chars.most_common(8),
            "success_morphology": summarize_bucket(ok_stats),
            "failure_morphology": summarize_bucket(fail_stats),
            "accuracy_by_dot": {k: {"n": len(v), "acc": float(np.mean(v))} for k, v in sorted(by_dot.items())},
            "accuracy_by_len": {k: {"n": len(v), "acc": float(np.mean(v))} for k, v in sorted(by_len.items())},
            "accuracy_by_size": {k: {"n": len(v), "acc": float(np.mean(v))} for k, v in sorted(by_size.items())},
        }
    return out


def main(args):
    t0 = time.monotonic()
    config = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(config["threads"])
    seed = config["seed"]

    runner = STRRunner(batch_size=args.batch_size)
    print(f"Generating validation masks (n={args.val_samples}, seed={seed})...", flush=True)
    val_records = generate_masks(args.out, "validation", args.val_samples, seed, "standard", "ordered8", verify_csv=False)
    sweep, best_parseq, best_svtrv2 = select_str_configs(runner, val_records)
    print(
        f"\nSelected PARSeq: {best_parseq['engine']} + {best_parseq['pipeline']} "
        f"(val GT={best_parseq['ground_truth']['exact_accuracy']:.3f}, val mean_tmp={best_parseq['mean_temporal_exact']:.3f})"
    )
    print(
        f"Selected SVTRv2: {best_svtrv2['engine']} + {best_svtrv2['pipeline']} "
        f"(val GT={best_svtrv2['ground_truth']['exact_accuracy']:.3f}, val mean_tmp={best_svtrv2['mean_temporal_exact']:.3f})"
    )

    # Also check AR mode on validation for direct context-free vs AR comparison
    ar_val = {}
    for src in ("ground_truth", "cnn3d", "convlstm", "classical"):
        preds = runner.run_batch("parseq_ar_alnum", best_parseq["pipeline"], [r["masks"][src] for r in val_records])
        ar_val[src] = sum(norm == r["meta"]["label"] for r, (_, norm) in zip(val_records, preds)) / len(val_records)
    print(f"[val] parseq_ar_alnum ({best_parseq['pipeline']}): {ar_val}", flush=True)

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
    main_rows = {}
    std_records = None

    for condition, variant, verify in eval_specs:
        print(f"\nEvaluating {condition}/{variant} (n={args.samples})...", flush=True)
        records = generate_masks(args.out, "test", args.samples, seed, condition, variant, verify_csv=verify)
        if condition == "standard" and variant == "ordered8":
            std_records = records

        runs = [
            ("parseq_nar", best_parseq["engine"], best_parseq["pipeline"]),
            ("svtrv2_ctc", best_svtrv2["engine"], best_svtrv2["pipeline"]),
        ]
        if condition == "standard" and variant == "ordered8":
            runs.extend(
                [
                    ("parseq_nar_raw", best_parseq["engine"], "raw"),
                    ("svtrv2_ctc_raw", best_svtrv2["engine"], "raw"),
                    ("parseq_ar", "parseq_ar_alnum", best_parseq["pipeline"]),
                ]
            )

        for role, engine, pipeline in runs:
            res = evaluate_subset(runner, records, engine, pipeline)
            if condition == "standard" and variant == "ordered8":
                main_rows[role] = res
            for src, rows in res.items():
                all_csv_rows.extend(rows)
                s = summarize_records(rows)
                summaries.append(
                    {
                        "role": role,
                        "engine": engine,
                        "pipeline": pipeline,
                        "condition": condition,
                        "input": variant,
                        "source": src,
                        **s,
                    }
                )
                print(
                    f"  [{role:14s}] {src:12s}: exact={s['exact_count']:3d}/{s['n']} ({s['exact_accuracy']:.3f}) "
                    f"char={s['char_accuracy']:.3f} CER={s['cer']:.3f}",
                    flush=True,
                )

    csv_path = args.out / "str_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_csv_rows)

    metrics = {
        "n": args.samples,
        "val_samples": args.val_samples,
        "seed": seed,
        "selected_parseq": best_parseq,
        "selected_svtrv2": best_svtrv2,
        "parseq_ar_val_exact": ar_val,
        "validation_sweep": sweep,
        "summaries": summaries,
        "standard_ordered8_error_breakdown": {
            role: error_breakdown(rows) for role, rows in main_rows.items()
        },
        "error_diagnostics": {
            "parseq_nar": analyze_errors(std_records, main_rows["parseq_nar"]),
            "svtrv2_ctc": analyze_errors(std_records, main_rows["svtrv2_ctc"]),
            "parseq_ar": analyze_errors(std_records, main_rows["parseq_ar"]),
        },
        "examples": {
            "parseq_nar": pick_examples(main_rows["parseq_nar"]),
            "svtrv2_ctc": pick_examples(main_rows["svtrv2_ctc"]),
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    metrics_path = args.out / "str_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved {csv_path} ({len(all_csv_rows)} rows) and {metrics_path} in {metrics['elapsed_seconds']}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--val-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-only", action="store_true")
    main(parser.parse_args())
