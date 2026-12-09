"""Lightweight domain-adapted CTC recogniser trained solely on degraded training masks.

Freezes all reconstruction networks untouched, trains one bounded CPU run on
procedurally corrupted train-split masks (covering both fused contours and
fragmented strokes), selects the checkpoint strictly on validation (n=64), and
evaluates on both the original held-out test set (seed=1701, n=160) and a
fresh untouched test set with disjoint strings (seed=4242, n=160).
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from classical import classical
from evaluate import load_models
from evaluate_ocr import (
    ALLOWLIST,
    SOURCES,
    TEMPORAL_SOURCES,
    error_breakdown,
    generate_masks,
    levenshtein,
    summarize_records,
)
from stimulus import partition, sample
from train import batch, overlap

CHAR_TO_ID = {ch: i + 1 for i, ch in enumerate(ALLOWLIST)}
ID_TO_CHAR = {i + 1: ch for i, ch in enumerate(ALLOWLIST)}
NUM_CLASSES = len(ALLOWLIST) + 1  # 0 = CTC blank, 1..36 = A-Z0-9


class CTCRecognizer(nn.Module):
    """Compact CNN + 2-layer BiGRU + CTC head operating directly on 32x80 masks."""

    def __init__(self, hidden=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d((2, 2)),  # 16 x 40
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d((2, 2)),  # 8 x 20
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.MaxPool2d((2, 1)),  # 4 x 20
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.MaxPool2d((4, 1)),  # 1 x 20
        )
        self.rnn = nn.GRU(128, hidden, num_layers=2, bidirectional=True, dropout=0.1)
        self.head = nn.Linear(hidden * 2, NUM_CLASSES)

    def forward(self, x):
        # x: (B, 1, 32, 80) in [-1, 1] -> logits: (T=20, B, C=37)
        feat = self.cnn(x).squeeze(2).permute(2, 0, 1)
        seq, _ = self.rnn(feat)
        return self.head(seq)


def decode_ctc_greedy(logits):
    """Greedy CTC decode (no dictionary or language model). logits: (T, B, C)."""
    indices = logits.argmax(dim=-1).transpose(0, 1).cpu().numpy()  # (B, T)
    results = []
    for seq in indices:
        chars = []
        prev = -1
        for idx in seq:
            idx = int(idx)
            if idx != 0 and idx != prev:
                chars.append(ID_TO_CHAR[idx])
            prev = idx
        results.append("".join(chars))
    return results


def encode_labels(labels):
    targets = []
    lengths = []
    for lbl in labels:
        ids = [CHAR_TO_ID[c] for c in lbl]
        targets.extend(ids)
        lengths.append(len(ids))
    return torch.tensor(targets, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def shift_mask(m, dy, dx):
    out = np.zeros_like(m)
    h, w = m.shape
    y0_dst, y1_dst = max(0, dy), min(h, h + dy)
    x0_dst, x1_dst = max(0, dx), min(w, w + dx)
    out[y0_dst:y1_dst, x0_dst:x1_dst] = m[y0_dst - dy : y1_dst - dy, x0_dst - dx : x1_dst - dx]
    return out


def degrade_mask(mask_bool, rng):
    """Apply procedural fused-contour or fragmented-stroke corruptions to a training mask."""
    m = mask_bool.astype(np.uint8)
    if rng.random() < 0.5:
        m = shift_mask(m, int(rng.integers(-1, 2)), int(rng.integers(-1, 2)))

    mode = rng.random()
    if mode < 0.15:
        # Clean or light 1px edge flip
        if rng.random() < 0.5:
            noise = rng.random(m.shape) < float(rng.uniform(0.002, 0.015))
            m = np.where(noise, 1 - m, m).astype(np.uint8)
        return m.astype(np.float32)

    if mode < 0.55:
        # Fused-contour augmentation (mimics CNN dilation, soft blur, and letter bridging)
        if rng.random() < 0.6:
            kh, kw = rng.choice([(2, 2), (2, 3), (3, 2)])
            m = cv2.dilate(m, np.ones((int(kh), int(kw)), np.uint8), iterations=1)
        else:
            sigma = float(rng.uniform(0.6, 1.3))
            blurred = cv2.GaussianBlur(m.astype(np.float32), (5, 5), sigmaX=sigma, sigmaY=sigma)
            thresh = float(rng.uniform(0.24, 0.45))
            m = (blurred >= thresh).astype(np.uint8)
        if rng.random() < 0.4:
            # Small foreground dropouts inside dilated blobs + stray border specks
            drop = rng.random(m.shape) < float(rng.uniform(0.02, 0.08))
            m = (m & (~drop)).astype(np.uint8)
        if rng.random() < 0.3:
            specks = (rng.random(m.shape) < float(rng.uniform(0.001, 0.008))).astype(np.uint8)
            m = np.clip(m | specks, 0, 1)
        return m.astype(np.float32)

    # Fragmented-stroke augmentation (mimics classical residual dropouts and broken bars)
    if rng.random() < 0.45:
        eroded = cv2.erode(m, np.ones((2, 2), np.uint8), iterations=1)
        if eroded.sum() >= 15:
            m = eroded
    # Random pixel dropout along strokes
    keep_prob = float(rng.uniform(0.62, 0.90))
    m = (m & (rng.random(m.shape) < keep_prob)).astype(np.uint8)
    # Occasional 1px horizontal or vertical stroke cuts
    if rng.random() < 0.5:
        for _ in range(int(rng.integers(1, 4))):
            if rng.random() < 0.5:
                y = int(rng.integers(0, m.shape[0]))
                x0 = int(rng.integers(0, m.shape[1] - 6))
                m[y, x0 : x0 + int(rng.integers(2, 7))] = 0
            else:
                x = int(rng.integers(0, m.shape[1]))
                y0 = int(rng.integers(0, m.shape[0] - 5))
                m[y0 : y0 + int(rng.integers(2, 6)), x] = 0
    # Sparse background speckles
    specks = (rng.random(m.shape) < float(rng.uniform(0.002, 0.015))).astype(np.uint8)
    m = np.clip(m | specks, 0, 1)
    return m.astype(np.float32)


@torch.inference_mode()
def eval_recognizer(model, records, sources=("ground_truth", "cnn3d", "convlstm", "classical")):
    model.eval()
    out = {}
    for src in sources:
        masks = np.stack([r["masks"][src].astype(np.float32) for r in records])
        x = torch.from_numpy(masks).unsqueeze(1) * 2.0 - 1.0
        preds = decode_ctc_greedy(model(x))
        rows = []
        for r, pred in zip(records, preds):
            gt = r["meta"]["label"]
            rows.append(
                {
                    "split_tag": r.get("split_tag", "test"),
                    "index": r["meta"]["index"],
                    "condition": r["condition"],
                    "input": r["input"],
                    "source": src,
                    "engine": "ctc_adapted",
                    "pipeline": "native_32x80",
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
        out[src] = rows
    return out


def train_ctc_recognizer(out, seed, steps, batch_size, val_every, val_records):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 77)

    # Pre-cache clean training-split masks (disjoint from validation/test via SHA-256 partition)
    pool_size = 12000
    print(f"Sampling {pool_size} train-split masks (seed={seed})...", flush=True)
    train_masks = []
    train_labels = []
    for idx in range(pool_size):
        _, mask, meta = sample(idx, split="train", seed=seed, frames=1)
        train_masks.append(mask)
        train_labels.append(meta["label"])

    model = CTCRecognizer(hidden=64)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"CTCRecognizer initialized with {param_count:,} parameters.", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-4)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    best_score = (-1.0, -1.0, -1.0)
    best_step = 0
    best_state = None
    history = []

    started = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        picks = rng.integers(0, pool_size, size=batch_size)
        imgs = np.stack([degrade_mask(train_masks[int(p)], rng) for p in picks])
        lbls = [train_labels[int(p)] for p in picks]

        x = torch.from_numpy(imgs).unsqueeze(1) * 2.0 - 1.0
        targets, target_lengths = encode_labels(lbls)
        logits = model(x)  # (T=20, B, C)
        log_probs = F.log_softmax(logits, dim=-1)
        input_lengths = torch.full((batch_size,), logits.shape[0], dtype=torch.long)
        loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if step % val_every == 0 or step == steps:
            val_res = eval_recognizer(model, val_records, sources=("ground_truth", "cnn3d", "convlstm", "classical"))
            val_summary = {s: summarize_records(val_res[s]) for s in val_res}
            mean_tmp_exact = float(np.mean([val_summary[s]["exact_accuracy"] for s in TEMPORAL_SOURCES]))
            mean_tmp_cer = float(np.mean([val_summary[s]["cer"] for s in TEMPORAL_SOURCES]))
            gt_exact = val_summary["ground_truth"]["exact_accuracy"]
            score_tuple = (round(mean_tmp_exact, 6), round(gt_exact, 6), round(-mean_tmp_cer, 6))
            if score_tuple > best_score:
                best_score = score_tuple
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elapsed = time.monotonic() - started
            history.append(
                {
                    "step": step,
                    "train_loss": float(loss.detach()),
                    "val_gt_exact": gt_exact,
                    "val_3d_exact": val_summary["cnn3d"]["exact_accuracy"],
                    "val_lstm_exact": val_summary["convlstm"]["exact_accuracy"],
                    "val_cl_exact": val_summary["classical"]["exact_accuracy"],
                    "val_mean_temporal_exact": mean_tmp_exact,
                    "val_mean_temporal_cer": mean_tmp_cer,
                    "seconds": round(elapsed, 2),
                }
            )
            print(
                f"  step {step:4d}/{steps} loss={float(loss.detach()):.3f} | "
                f"val GT={gt_exact:.3f} 3D={val_summary['cnn3d']['exact_accuracy']:.3f} "
                f"LSTM={val_summary['convlstm']['exact_accuracy']:.3f} "
                f"CL={val_summary['classical']['exact_accuracy']:.3f} (mean_tmp={mean_tmp_exact:.3f}) "
                f"[{elapsed:.1f}s]",
                flush=True,
            )

    model.load_state_dict(best_state)
    model.eval()
    ckpt = {
        "weights": best_state,
        "parameters": param_count,
        "step": best_step,
        "hidden": 64,
        "best_val_score": {
            "mean_temporal_exact": best_score[0],
            "gt_exact": best_score[1],
            "mean_temporal_cer": -best_score[2],
        },
        "history": history,
    }
    torch.save(ckpt, out / "ctc_recognizer.pt")
    print(f"Saved best CTCRecognizer checkpoint from step {best_step} to {out / 'ctc_recognizer.pt'}.", flush=True)
    return model, ckpt


def collect_disjoint_indices(n, fresh_seed, forbidden_labels):
    """Select n sample indices from split='test' under fresh_seed with strings disjoint from forbidden_labels."""
    indices = []
    seen = set()
    idx = 0
    while len(indices) < n:
        _, _, meta = sample(idx, split="test", seed=fresh_seed, frames=1)
        lbl = meta["label"]
        if partition(lbl) != "test":
            raise AssertionError(f"Non-test label encountered: {lbl}")
        if lbl not in forbidden_labels and lbl not in seen:
            seen.add(lbl)
            indices.append(idx)
        idx += 1
    return indices, seen


@torch.inference_mode()
def generate_masks_for_indices(out, indices, split, seed, condition, variant, split_tag):
    models = load_models(out)
    records = []
    for start in range(0, len(indices), 8):
        chunk = indices[start : start + 8]
        x, y, meta = batch(chunk, split, seed, "cpu", condition)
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

        ious_by_model = {k: overlap(preds[k], y)[0].tolist() for k in ("static", "cnn3d", "convlstm", "classical")}
        for i, m in enumerate(meta):
            records.append(
                {
                    "split_tag": split_tag,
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
            )
    return records


def main(args):
    config = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(config["threads"])
    seed = config["seed"]

    val_records = generate_masks(args.out, "validation", args.val_samples, seed, "standard", "ordered8", verify_csv=False)
    model, ckpt = train_ctc_recognizer(
        args.out, seed=seed, steps=args.steps, batch_size=args.batch_size, val_every=args.val_every, val_records=val_records
    )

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
    fresh_main_ctc = None
    fresh_main_parseq = None

    # 1. Original held-out test set (seed=1701, n=160)
    orig_labels = set()
    print(f"\nEvaluating domain-adapted CTC on original test set (seed={seed}, n={args.samples})...", flush=True)
    for condition, variant, verify in eval_specs:
        records = generate_masks(args.out, "test", args.samples, seed, condition, variant, verify_csv=verify)
        for r in records:
            r["split_tag"] = "orig_test"
            orig_labels.add(r["meta"]["label"])
        res = eval_recognizer(model, records, sources=SOURCES)
        if condition == "standard" and variant == "ordered8":
            orig_main_rows = res
        for src, rows in res.items():
            all_rows.extend(rows)
            s = summarize_records(rows)
            summaries.append(
                {
                    "split_tag": "orig_test",
                    "role": "ctc_adapted",
                    "engine": "ctc_adapted",
                    "pipeline": "native_32x80",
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

    # 2. Untouched fresh test set with disjoint strings & fresh seed
    fresh_indices, fresh_labels = collect_disjoint_indices(args.samples, args.fresh_seed, orig_labels)
    assert fresh_labels.isdisjoint(orig_labels), "Fresh test labels overlapped original test labels!"
    print(
        f"\nEvaluating on fresh untouched disjoint test set (seed={args.fresh_seed}, n={len(fresh_indices)}, "
        f"unique_labels={len(fresh_labels)}, orig_unique_labels={len(orig_labels)})...",
        flush=True,
    )
    fresh_main_parseq = None
    for condition, variant, _ in eval_specs:
        records = generate_masks_for_indices(
            args.out, fresh_indices, "test", args.fresh_seed, condition, variant, "fresh_test"
        )
        res = eval_recognizer(model, records, sources=SOURCES)
        if condition == "standard" and variant == "ordered8":
            fresh_main_ctc = res
        for src, rows in res.items():
            all_rows.extend(rows)
            s = summarize_records(rows)
            summaries.append(
                {
                    "split_tag": "fresh_test",
                    "role": "ctc_adapted",
                    "engine": "ctc_adapted",
                    "pipeline": "native_32x80",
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

        # Head-to-head pretrained PARSeq NAR check on untouched fresh standard/ordered8
        if condition == "standard" and variant == "ordered8":
            try:
                from evaluate_str import STRRunner
                str_runner = STRRunner(batch_size=32)
            except ImportError as exc:
                print(f"  [fresh_test PARSeq NAR skipped: install requirements-ocr.txt ({exc})]", flush=True)
                str_runner = None
            if str_runner is not None:
                fresh_main_parseq = {}
                for src in SOURCES:
                    preds = str_runner.run_batch("parseq_nar_raw", "inv_crop_pad2_up3", [r["masks"][src] for r in records])
                    p_rows = []
                    for r, (raw_txt, norm_txt) in zip(records, preds):
                        gt = r["meta"]["label"]
                        p_rows.append(
                            {
                                "split_tag": "fresh_test",
                                "index": r["meta"]["index"],
                                "condition": condition,
                                "input": variant,
                                "source": src,
                                "engine": "parseq_nar_raw",
                                "pipeline": "inv_crop_pad2_up3",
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
                    fresh_main_parseq[src] = p_rows
                    all_rows.extend(p_rows)
                    s = summarize_records(p_rows)
                    summaries.append(
                        {
                            "split_tag": "fresh_test",
                            "role": "parseq_nar",
                            "engine": "parseq_nar_raw",
                            "pipeline": "inv_crop_pad2_up3",
                            "condition": condition,
                            "input": variant,
                            "source": src,
                            **s,
                        }
                    )
                    print(
                        f"  [fresh_test PARSeq NAR] {src:12s}: exact={s['exact_count']:3d}/{s['n']} "
                        f"({s['exact_accuracy']:.3f}) char={s['char_accuracy']:.3f}",
                        flush=True,
                    )

    csv_path = args.out / "ctc_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    metrics = {
        "n": args.samples,
        "val_samples": args.val_samples,
        "orig_seed": seed,
        "fresh_seed": args.fresh_seed,
        "orig_unique_labels": len(orig_labels),
        "fresh_unique_labels": len(fresh_labels),
        "fresh_indices": fresh_indices,
        "disjoint_verified": fresh_labels.isdisjoint(orig_labels),
        "parameters": ckpt["parameters"],
        "selected_step": ckpt["step"],
        "training_steps": args.steps,
        "batch_size": args.batch_size,
        "best_val_score": ckpt["best_val_score"],
        "training_history": ckpt["history"],
        "summaries": summaries,
        "error_breakdown": {
            "orig_test_ctc": error_breakdown(orig_main_rows),
            "fresh_test_ctc": error_breakdown(fresh_main_ctc),
            "fresh_test_parseq_nar": error_breakdown(fresh_main_parseq) if fresh_main_parseq else None,
        },
    }
    metrics_path = args.out / "ctc_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved {csv_path} ({len(all_rows)} rows) and {metrics_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--val-samples", type=int, default=64)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--fresh-seed", type=int, default=4242)
    main(parser.parse_args())
