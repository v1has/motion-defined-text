"""Render the LinkedIn film from the published experiment artifacts."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classical import classical
from evaluate import load_models
from stimulus import sample
from train import overlap
from scenes import Film, SIZE, OPENING_FRAMES, DURATION

FPS = 30
CLIP_INDEX = 48


@torch.inference_mode()
def classical_intermediates(clip):
    """Return genuine shift, bidirectional residuals, and normalized evidence from classical.py."""
    t, h, w = clip.shape
    a, b = clip[:-1], clip[1:]
    now = b[:, 1:h - 1, 4:w - 4]
    candidates = [(dy, dx) for dy in range(-1, 2) for dx in range(-4, 5)]
    bg = min(candidates, key=lambda v: float(np.mean(now != a[:, 1 - v[0]:h - 1 - v[0], 4 - v[1]:w - 4 - v[1]])))

    def residual(dy, dx):
        y0, y1 = max(0, dy), min(h, h + dy)
        x0, x1 = max(0, dx), min(w, w + dx)
        dest = np.s_[y0:y1, x0:x1]
        src = np.s_[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        diff = (b[:, dest[0], dest[1]] != a[:, src[0], src[1]]).mean(0)
        total, count = np.zeros((2, h, w), np.float32)
        for area in (dest, src):
            total[area] += diff
            count[area] += 1
        return total / np.maximum(1, count)

    res_bg_raw = residual(*bg)
    res_neg_raw = residual(-bg[0], -bg[1])
    ev_raw = np.clip(res_bg_raw - res_neg_raw, 0.0, None)
    norm_res = max(1e-6, float(max(res_bg_raw.max(), res_neg_raw.max())))
    norm_ev = max(1e-6, float(ev_raw.max()))
    return {
        "bg": bg,
        "res_bg": np.clip(res_bg_raw / norm_res, 0.0, 1.0),
        "res_neg": np.clip(res_neg_raw / norm_res, 0.0, 1.0),
        "evidence": np.clip(ev_raw / norm_ev, 0.0, 1.0),
    }


@torch.inference_mode()
def load_experiment():
    results = ROOT / "results"
    report = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    str_report = json.loads((results / "str_metrics.json").read_text(encoding="utf-8"))
    tmpl_report = json.loads((results / "template_metrics.json").read_text(encoding="utf-8"))
    ctc_report = json.loads((results / "ctc_metrics.json").read_text(encoding="utf-8"))
    torch.set_num_threads(2)

    opening, target, metadata = sample(CLIP_INDEX, "test", report["seed"], preroll=OPENING_FRAMES - 8)
    speed4_opening, speed4_target, _ = sample(
        CLIP_INDEX, "test", report["seed"], condition="speed4", preroll=OPENING_FRAMES - 8
    )
    if not np.array_equal(speed4_target, target):
        raise ValueError("Target mask differs between standard and speed4 conditions")

    video = opening[-8:]
    speed4_video = speed4_opening[-8:]
    batch_start = CLIP_INDEX // 8 * 8
    rng = np.random.default_rng([report["seed"], batch_start, 42])
    order = [rng.permutation(8) for _ in range(CLIP_INDEX - batch_start + 1)][-1]

    models = load_models(results)
    variants = (
        ("standard", "ordered8", "ordered8", video),
        ("standard", "shuffled", "shuffled", video[order]),
        ("speed4", "ordered8", "speed4", speed4_video),
    )
    masks = {}
    check_specs = {}
    for condition, csv_input, tile_variant, clip in variants:
        x = torch.from_numpy(clip).float()[None]
        masks[tile_variant] = {
            k: (model(x).sigmoid()[0] >= threshold).numpy()
            for k, (model, threshold) in models.items()
        }
        masks[tile_variant]["classical"] = classical(clip)
        check_specs[(condition, csv_input)] = tile_variant

    verified = set()
    with (results / "clips.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            spec = (row["condition"], row["input"])
            key = row["model"]
            if int(row["index"]) == CLIP_INDEX and spec in check_specs and key in masks[check_specs[spec]]:
                tile_variant = check_specs[spec]
                prediction = torch.from_numpy(masks[tile_variant][key])
                iou = float(overlap(prediction, torch.from_numpy(target))[0])
                if abs(iou - float(row["iou"])) > 1e-6:
                    raise ValueError(f"Prediction differs from the published trial: {spec}, {key}")
                verified.add((tile_variant, key))
    expected_verified = {(tv, k) for tv, outputs in masks.items() for k in outputs}
    if verified != expected_verified:
        raise ValueError("Missing published measurements for the selected clip")

    scores = {
        (r["condition"], r["model"], r["input"]): r["iou"]["mean"]
        for r in report["summaries"]
        if r["condition"] in ("standard", "speed4")
    }
    parameters = {k: report["checkpoints"][k]["parameters"] for k in ("static", "cnn3d", "convlstm")}

    def extract_metrics(rows, **filters):
        exact_m, char_m = {}, {}
        for row in rows:
            if all(row.get(k) == v for k, v in filters.items()):
                exact_m[row["source"]] = row["exact_accuracy"]
                char_m[row["source"]] = row["char_accuracy"]
        return exact_m, char_m

    parseq_exact, parseq_chars = extract_metrics(
        str_report["summaries"], role="parseq_nar", condition="standard", input="ordered8"
    )
    tmpl_exact, tmpl_chars = extract_metrics(
        tmpl_report["summaries"], split_tag="orig_test", condition="standard", input="ordered8"
    )
    ctc_exact, ctc_chars = extract_metrics(
        ctc_report["summaries"], split_tag="orig_test", condition="standard", input="ordered8"
    )

    sel_p = str_report["selected_parseq"]
    clip_pred = None
    with (results / "str_predictions.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (int(row["index"]) == CLIP_INDEX
                    and row["condition"] == "standard"
                    and row["input"] == "ordered8"
                    and row["source"] == "cnn3d"
                    and row["engine"] == sel_p["engine"]
                    and row["pipeline"] == sel_p["pipeline"]):
                clip_pred = row["pred_text"]
                break
    if clip_pred is None:
        raise ValueError("Missing PARSeq prediction for showcase clip")

    ocr_data = {
        "label": metadata["label"],
        "clip_pred": clip_pred,
        "n": str_report["n"],
        "parseq_exact": parseq_exact,
        "parseq_chars": parseq_chars,
        "template_exact": tmpl_exact,
        "template_chars": tmpl_chars,
        "ctc_exact": ctc_exact,
        "ctc_chars": ctc_chars,
        "ctc_params": ctc_report["parameters"],
    }
    classical_steps = classical_intermediates(video)
    return Film(opening, speed4_opening, target, order, masks, scores, report["n"], parameters, ocr_data, classical_steps)


def render(film, ffmpeg, output, preview):
    size = (544, 680) if preview else SIZE
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.stem + ".partial.mp4")

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{size[0]}x{size[1]}",
        "-framerate", str(FPS), "-i", "-",
        "-an",
        "-c:v", "libx264", "-preset", "veryfast" if preview else "medium",
        "-crf", "20" if preview else "15",
        "-threads", "2", "-filter_threads", "1", "-g", "60", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-vf", "scale=out_color_matrix=bt709", "-movflags", "+faststart", str(pending),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for frame in range(DURATION * FPS):
            page = film.draw(frame / FPS)
            if preview:
                page = page.resize(size, Image.Resampling.LANCZOS)
            encoder.stdin.write(page.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed to render the animation")
    pending.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    path = args.out or Path(__file__).with_name("preview.mp4" if args.preview else "motion-defined-text.mp4")
    render(load_experiment(), args.ffmpeg, path, args.preview)
