"""Render the first held-out clip, checkpoint predictions and training curves."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from classical import classical
from evaluate import load_models
from stimulus import FONT_DIR, sample
from train import overlap


PAPER = "#F0EFE8"
INK = "#15252B"
MUTED = "#485D61"
GREEN = "#387365"
ACCENT = "#94E3CA"
DISPLAY = { "static": "Static CNN", "cnn3d": "3D CNN", "convlstm": "ConvLSTM",
            "classical": "Shift + subtract" }


def typeface(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def bitmap(array, size, foreground=ACCENT):
    tile = Image.fromarray(array.astype(np.uint8)*255)
    from PIL import ImageOps
    return ImageOps.colorize(tile, black=INK, white=foreground).resize(size, Image.Resampling.NEAREST)


def curves(out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for name, color in zip(("static", "cnn3d", "convlstm"), ("#757273", "#117A74", "#9C422B")):
        with (out/f"{name}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        val = [r for r in rows if r["val_iou"]]
        steps = [int(r["step"]) for r in val]
        axes[0].plot(steps, [float(r["val_iou"]) for r in val], "o-", color=color, label=DISPLAY[name])
        losses = np.array([float(r["train_loss"]) for r in rows])
        window = min(20, len(losses))
        axes[1].plot(np.arange(window, len(losses)+1), np.convolve(losses, np.ones(window)/window, "valid"),
                     color=color, label=DISPLAY[name])
    for ax, title in zip(axes, ("Validation mask IoU", "Training loss · 20-step mean")):
        ax.set(xlabel="Optimizer step", title=title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False)
    fig.savefig(out/"curves.png", dpi=140)
    plt.close(fig)


def stimulus_sheet(out, seed):
    sheet = Image.new("RGB", (930, 710), PAPER)
    draw = ImageDraw.Draw(sheet)
    draw.text((24, 14), "Still-frame inspection", font=typeface(28, True), fill=INK)
    for col, title in enumerate(("Frame 1", "Frame 4", "Frame 8", "Target mask")):
        draw.text((24 + col*226, 61), title, font=typeface(18), fill=MUTED)
    for i in range(6):
        clip, target, _ = sample(i, "test", seed)
        for col, tile in enumerate((clip[0], clip[3], clip[7], target)):
            sheet.paste(bitmap(tile, (214, 86), PAPER), (24 + col*226, 97+i*100))
    sheet.save(out/"stimulus-check.png")


@torch.inference_mode()
def render(out, ffmpeg):
    config = json.loads((out/"config.json").read_text())
    torch.set_num_threads(config["threads"])
    video, target, meta = sample(0, "test", config["seed"])
    x = torch.from_numpy(video).float()[None]
    preds = {k: (model(x).sigmoid()[0] >= level).numpy()
             for k, (model, level) in load_models(out).items()}
    preds["classical"] = classical(video)
    scores = {k: float(overlap(torch.from_numpy(p), torch.from_numpy(target))[0]) for k, p in preds.items()}
    small, medium, heading = typeface(20), typeface(28, True), typeface(46, True)

    def scene(stage, t):
        page = Image.new("RGB", (960, 960), PAPER)
        draw = ImageDraw.Draw(page)
        draw.text((56, 38), "MOTION-DEFINED TEXT", font=small, fill=GREEN)
        draw.text((54, 84), ["Can you read this frame?", "Watch the dots move.", "What did each model recover?"][stage],
                  font=heading, fill=INK)
        desc = ["One frame from a held-out clip.", "The dots inside each letter move against the background.",
                "Eight frames, except for the single-frame control."][stage]
        draw.text((56, 158), desc, font=small, fill=MUTED)
        page.paste(bitmap(video[t], (848, 336), PAPER), (56, 219))
        if stage < 2:
            draw.text((56, 599), "Paused" if stage == 0 else "Playing eight frames on repeat", font=medium, fill=INK)
            for i in range(8):
                draw.rectangle((56+i*107, 664, 152+i*107, 672), fill=GREEN if i == t else "#CBD4CE")
            draw.text((56, 866), "Raw random-dot stimulus", font=small, fill=MUTED)
        else:
            for i, (key, mask) in enumerate(preds.items()):
                px, py = 56 + i % 2 * 436, 582 + i // 2 * 135
                draw.text((px, py), DISPLAY[key], font=small, fill=INK)
                draw.text((px+255, py), f"IoU {scores[key]:.2f}", font=small, fill=GREEN)
                page.paste(bitmap(mask, (260, 104)), (px, py+26))
            draw.line((56, 863, 904, 863), fill="#BCC9C1", width=2)
            draw.text((56, 889), f"Ground truth   {meta['label']}", font=medium, fill=INK)
            page.paste(bitmap(target, (180, 72)), (724, 875))
        return page

    scene(2, 0).save(out/"demo-poster.png")
    preview = [scene(1, t).resize((480, 480), Image.Resampling.LANCZOS) for t in range(8)]
    preview[0].save(out/"motion.gif", save_all=True, append_images=preview[1:], duration=100, loop=0)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "960x960", "-r", "20", "-i", "-", "-an", "-c:v", "libx264", "-crf", "16",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out/"motion-text.mp4")]
    # Freeze for two seconds, play for four, then hold the comparison for six.
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        cache = {}
        for i in range(240):
            stage = 0 if i < 40 else (1 if i < 120 else 2)
            t = 0 if stage == 0 else ((i-40)//2) % 8
            if (stage, t) not in cache:
                cache[stage, t] = scene(stage, t).tobytes()
            encoder.stdin.write(cache[stage, t])
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg could not encode the demonstration")
    curves(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    render(args.out, args.ffmpeg)
    stimulus_sheet(args.out, json.loads((args.out/"config.json").read_text())["seed"])
