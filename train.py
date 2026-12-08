"""Train on the same stream for each model. Select checkpoint and threshold on validation."""
import argparse
import csv
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch.nn import functional as F

from models import MODELS
from stimulus import sample


def batch(indices, split, seed, device, condition="standard"):
    clips, masks, meta = zip(*(sample(i, split, seed, condition) for i in indices))
    x, y = (torch.from_numpy(np.stack(a)).to(device, dtype=torch.float32) for a in (clips, masks))
    return x, y, meta


def overlap(pred, true):
    pred, true = pred.bool(), true.bool()
    inter = (pred & true).sum((-2, -1))
    union = (pred | true).sum((-2, -1))
    return inter/union.clamp_min(1), 2*inter/(inter + union).clamp_min(1)


def loss_fn(logits, true):
    prob = logits.float().sigmoid()
    dice = (2*(prob*true).sum((-2, -1))+1)/((prob+true).sum((-2, -1))+1)
    return F.binary_cross_entropy_with_logits(logits.float(), true) + 1 - dice.mean()


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.out.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "out": str(args.out), "device": device, "torch": str(torch.__version__),
              "python": platform.python_version(), "amp": device == "cuda"}
    (args.out/"config.json").write_text(json.dumps(config, indent=2))
    val = [batch(range(i, i+8), "validation", args.seed, device)[:2] for i in range(0, 64, 8)]
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    for name, build in MODELS.items():
        torch.manual_seed(args.seed)
        model = build().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        amp = torch.amp.GradScaler(device, enabled=device == "cuda")
        best = -1
        started = time.monotonic()
        with (args.out/f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step", "train_loss", "val_loss", "val_iou", "threshold", "seconds"])
            for step in range(1, args.steps+1):
                x, y, _ = batch(range((step-1)*args.batch, step*args.batch), "train", args.seed, device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device, enabled=device == "cuda"):
                    loss = loss_fn(model(x), y)
                amp.scale(loss).backward()
                amp.step(optimizer)
                amp.update()
                val_row = ["", "", ""]
                if step % args.validate_every == 0 or step == args.steps:
                    model.eval()
                    with torch.inference_mode():
                        logits = torch.cat([model(vx) for vx, _ in val])
                        target = torch.cat([vy for _, vy in val])
                        prob = logits.sigmoid()
                        scores = [float(overlap(prob >= t, target)[0].mean()) for t in thresholds]
                        score = max(scores)
                        threshold = thresholds[scores.index(score)]
                        val_row = [float(loss_fn(logits, target)), score, threshold]
                    if score > best:
                        best = score
                        torch.save(dict(weights=model.state_dict(), threshold=threshold, step=step),
                                   args.out/f"{name}.pt")
                    print(f"{name:9s} {step:4d} val IoU {score:.3f}  {time.monotonic()-started:.1f}s", flush=True)
                writer.writerow([step, float(loss.detach()), *val_row, round(time.monotonic()-started, 3)])
                if val_row[0] != "":
                    stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--out", type=Path, default=Path("results"))
    train(parser.parse_args())
