"""Render the LinkedIn film from the published experiment artifacts."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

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
from scenes import Film, SIZE, OPENING_FRAMES, DURATION, FREEZE, NETWORK, OCR

FPS = 30
CLIP_INDEX = 48


@torch.inference_mode()
def load_experiment():
    results = ROOT / "results"
    report = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    ocr_report = json.loads((results / "ocr_metrics.json").read_text(encoding="utf-8"))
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
    parameters = {k: report["checkpoints"][k]["parameters"] for k in ("cnn3d", "convlstm")}

    primary = ocr_report["selected_primary"]
    exact_map, chars_map = {}, {}
    for row in ocr_report["summaries"]:
        if row.get("role") == "primary" and row["condition"] == "standard" and row["input"] == "ordered8":
            exact_map[row["source"]] = row["exact_accuracy"]
            chars_map[row["source"]] = row["char_accuracy"]

    clip_pred = None
    with (results / "ocr_predictions.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (int(row["index"]) == CLIP_INDEX
                    and row["condition"] == "standard"
                    and row["input"] == "ordered8"
                    and row["source"] == "cnn3d"
                    and row["engine"] == primary["engine"]
                    and row["pipeline"] == primary["pipeline"]):
                clip_pred = row["pred_text"]
                break
    if clip_pred is None:
        raise ValueError("Missing OCR prediction for showcase clip")

    ocr_data = {
        "engine": "EasyOCR",
        "label": metadata["label"],
        "clip_pred": clip_pred,
        "n": ocr_report["n"],
        "exact": exact_map,
        "chars": chars_map,
    }
    return Film(opening, speed4_opening, target, order, masks, scores, report["n"], parameters, ocr_data)


def synthesize_ambient_wav(wav_path, duration=DURATION, sr=44100):
    """Minimal ambient electronic synth pad with a sharp cut when motion freezes."""
    n = int(duration * sr)
    t = np.linspace(0.0, duration, n, endpoint=False)

    # Warm D-minor/ninth drone (D3, A3, E4, F#4 subtle lift in OCR section)
    pad = (
        0.48 * np.sin(2 * np.pi * 146.83 * t)
        + 0.28 * np.sin(2 * np.pi * 220.00 * t + 0.4)
        + 0.14 * np.sin(2 * np.pi * 329.63 * t + 1.1)
        + 0.08 * np.sin(2 * np.pi * 293.66 * t + 0.2 * np.sin(2 * np.pi * 0.18 * t))
    )
    lift = np.clip((t - OCR) / 1.5, 0.0, 1.0)
    pad += lift * 0.10 * np.sin(2 * np.pi * 440.00 * t + 0.7)

    lfo = 0.85 + 0.15 * np.sin(2 * np.pi * 0.22 * t)
    env = np.ones_like(t)
    env *= np.clip(t / 0.8, 0.0, 1.0)
    cut_out = 1.0 - np.clip((t - FREEZE) / 0.015, 0.0, 1.0)
    cut_in = np.clip((t - NETWORK) / 0.9, 0.0, 1.0)
    env *= np.where(t < NETWORK, cut_out, cut_in)
    env *= np.clip((duration - t) / 1.2, 0.0, 1.0)

    mono = pad * lfo * env * 0.10
    left = mono
    right = np.roll(mono, int(0.004 * sr))
    right[:int(0.004 * sr)] = 0.0
    stereo = np.stack([left, right], axis=1)
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype("<i2")

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def render(film, ffmpeg, output, preview, silent=False):
    size = (544, 680) if preview else SIZE
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.stem + ".partial.mp4")

    wav_file = None
    if not silent:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        wav_file = Path(tmp.name)
        synthesize_ambient_wav(wav_file)

    try:
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{size[0]}x{size[1]}",
            "-framerate", str(FPS), "-i", "-",
        ]
        if wav_file is not None:
            cmd.extend(["-i", str(wav_file), "-c:a", "aac", "-b:a", "192k", "-shortest"])
        else:
            cmd.append("-an")
        cmd.extend([
            "-c:v", "libx264", "-preset", "veryfast" if preview else "medium",
            "-crf", "20" if preview else "15",
            "-threads", "2", "-filter_threads", "1", "-g", "60", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-vf", "scale=out_color_matrix=bt709", "-movflags", "+faststart", str(pending),
        ])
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
    finally:
        if wav_file is not None and wav_file.exists():
            wav_file.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    path = args.out or Path(__file__).with_name("preview.mp4" if args.preview else "motion-defined-text.mp4")
    render(load_experiment(), args.ffmpeg, path, args.preview, silent=args.silent)
