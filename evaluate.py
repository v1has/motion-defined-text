"""Paired held-out comparisons, prefix and motion ablations, and static leakage probes."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from classical import classical
from models import MODELS
from stimulus import sample
from train import batch, overlap


def load_models(out):
    loaded = {}
    for name, build in MODELS.items():
        state = torch.load(out/f"{name}.pt", map_location="cpu", weights_only=True)
        model = build().eval()
        model.load_state_dict(state["weights"])
        loaded[name] = model, state["threshold"]
    return loaded


def interval(values):
    values = np.asarray(values)
    indices = np.random.default_rng(923).integers(len(values), size=(2000, len(values)))
    lo, hi = np.quantile(values[indices].mean(1), [0.025, 0.975])
    return dict(mean=float(values.mean()), low=float(lo), high=float(hi))


def spatial_prior(seed, count):
    train_masks = [sample(i, "train", seed)[1] for i in range(min(512, count))]
    freq = torch.from_numpy(np.stack(train_masks).mean(0))
    _, val, _ = batch(range(64), "validation", seed, "cpu")
    levels = np.arange(0.05, 0.51, 0.025)
    scores = [float(overlap(freq >= t, val)[0].mean()) for t in levels]
    return freq >= levels[np.argmax(scores)]


def write_tables(out, report):
    names = ("prior", "static", "cnn3d", "convlstm", "classical")
    lookup = {(r["condition"], r["input"], r["model"]): r for r in report["summaries"]}
    def table(conditions, metric):
        lines = ["| Input | Location prior | Static CNN | 3D CNN | ConvLSTM | Classical |",
                 "|---|---:|---:|---:|---:|---:|"]
        for label, condition, variant in conditions:
            entries = [lookup[condition, variant, name][metric] for name in names]
            entries = [entry["mean"] if isinstance(entry, dict) else entry for entry in entries]
            lines.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in entries) + " |")
        return lines
    holdouts = [(label, cond, "ordered8") for label, cond in
                [("New strings", "standard"), ("New dot seed", "reseed"),
                 ("DejaVu Serif", "font"), ("STIX General", "stix"),
                 ("3 px/frame horizontally", "speed"), ("4 px/frame horizontally", "speed4")]]
    ablations = [(f"{k} frame{'s' if k > 1 else ''}", "standard", f"prefix{k}") for k in range(1, 8)]
    ablations.extend([("8 frames", "standard", "ordered8"), ("Frozen", "standard", "frozen"),
                      ("Shuffled", "standard", "shuffled"), ("Unrelated clip", "standard", "mismatched")])
    lines = ["# Held-out mask reconstruction", "",
             f"Each cell averages foreground overlap across {report['n']} clips. The variants are paired by sample index.",
             "", "## Mean intersection over union", "", *table(holdouts, "iou"),
             "", "## Mean Dice", "", *table(holdouts, "dice"),
             "", "## Number and order of frames", "", *table(ablations, "iou"),
             "", "Prefixes use the checkpoints and thresholds selected with eight validation frames.",
             "The classical decoder returns an empty mask when it observes no displacement.",
             "", "## Paired checks", "",
             "Means and 95% percentile bootstrap intervals resample whole clips (2,000 draws).",
             "They describe sample variability for this training run.", "",
             "| Measurement | Mean | 95% interval |", "|---|---:|---:|"]
    for group in ("paired_iou_differences", "static_audit"):
        for key, v in report[group].items():
            lines.append(f"| {key.replace('_', ' ')} | {v['mean']:.4f} | [{v['low']:.4f}, {v['high']:.4f}] |")
    lines += ["", "## Selected checkpoints", "", "| Model | Parameters | Step | Threshold |",
              "|---|---:|---:|---:|"]
    for name, spec in report["checkpoints"].items():
        lines.append(f"| {name} | {spec['parameters']:,} | {spec['step']} | {spec['threshold']:.2f} |")
    (out/"MASK_REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


@torch.inference_mode()
def evaluate(out, n, save_dir=None):
    dest = out if save_dir is None else save_dir
    dest.mkdir(parents=True, exist_ok=True)
    config = json.loads((out/"config.json").read_text())
    torch.set_num_threads(config["threads"])
    seed = config["seed"]
    models = load_models(out)
    prior = spatial_prior(seed, config["steps"] * config["batch"])
    rows, gaps = [], defaultdict(list)
    for condition in ("standard", "font", "stix", "speed", "speed4", "reseed"):
        for start in range(0, n, 8):
            x, y, meta = batch(range(start, min(n, start+8)), "test", seed, "cpu", condition)
            variants = {"ordered8": x}
            if condition == "standard":
                variants.update({f"prefix{k}": x[:, :k] for k in range(1, 8)})
                variants["frozen"] = x[:, :1].expand_as(x)
                rng = np.random.default_rng([seed, start, 42])
                variants["shuffled"] = torch.stack([clip[rng.permutation(8)] for clip in x])
                # Independent sample with the same target. A paired static-control null.
                other, _, _ = batch([(i+1) % n for i in range(start, start+len(x))], "test", seed, "cpu")
                variants["mismatched"] = other
                for clip, matte in zip(x.numpy(), y.numpy().astype(bool)):
                    gaps["density_fg_minus_bg"].append(clip[:, matte].mean() - clip[:, ~matte].mean())
                    # A clipped large dot could have a different adjacency statistic at a contour.
                    edge = matte[:, 1:] != matte[:, :-1]
                    pairs = clip[:, :, 1:] * clip[:, :, :-1]
                    gaps["pair_occupancy_boundary_minus_interior"].append(
                        pairs[:, edge].mean() - pairs[:, ~edge].mean())
            for variant, video in variants.items():
                preds = {k: model(video).sigmoid() >= t for k, (model, t) in models.items()}
                preds["classical"] = torch.from_numpy(np.stack([classical(c) for c in video.numpy()]))
                preds["prior"] = prior.expand_as(y)
                for name, pred in preds.items():
                    iou, dice = overlap(pred, y)
                    for m, j, d in zip(meta, iou.tolist(), dice.tolist()):
                        rows.append({**m, "condition": condition, "input": variant, "model": name,
                                     "iou": j, "dice": d})
    with (dest/"clips.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["condition"], r["input"], r["model"])].append((r["iou"], r["dice"]))
    summary = []
    for (cond, variant, name), metrics in grouped.items():
        j, d = np.asarray(metrics).T
        summary.append(dict(condition=cond, input=variant, model=name, n=len(j),
                            iou=interval(j), dice=float(d.mean())))
    def scores(variant, name):
        return np.array(grouped[("standard", variant, name)])[:, 0]
    differences = {
        "static_minus_mismatched_static": scores("ordered8", "static")-scores("mismatched", "static"),
        "convlstm_minus_cnn3d": scores("ordered8", "convlstm")-scores("ordered8", "cnn3d"),
        "convlstm_minus_classical": scores("ordered8", "convlstm")-scores("ordered8", "classical"),
    }
    checkpoints = {k: dict(parameters=sum(p.numel() for p in model.parameters()), threshold=t,
                           step=torch.load(out/f"{k}.pt", map_location="cpu", weights_only=True)["step"])
                   for k, (model, t) in models.items()}
    report = dict(n=n, seed=seed, summaries=summary, checkpoints=checkpoints,
                  paired_iou_differences={k: interval(v) for k, v in differences.items()},
                  static_audit={k: interval(v) for k, v in gaps.items()})
    (dest/"metrics.json").write_text(json.dumps(report, indent=2))
    write_tables(dest, report)
    for row in summary:
        if row["input"] == "ordered8":
            print(row["condition"], row["model"], round(row["iou"]["mean"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="Directory for MASK_REPORT.md, metrics.json, and clips.csv (defaults to --out)")
    parser.add_argument("--samples", type=int, default=160)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("At least two samples are required for the mismatch control")
    evaluate(args.out, args.samples, args.save_dir)
