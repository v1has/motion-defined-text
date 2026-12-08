# Motion-defined text · LinkedIn animation

The full film is a silent 72-second H.264 MP4 at 1080 × 1350 and 30 fps (no audio track). Use `--preview` for a fast half-resolution local preview.

## Render

From the repository root, use the experiment's Python environment and an FFmpeg build with libx264 on PATH.

```sh
python -m pip install -r requirements.txt
python animation/render.py --preview
python animation/render.py
```

Use `--ffmpeg /path/to/ffmpeg` to select a binary, `--preview` for a half-resolution local render, or `--out path/to/video.mp4` to override the output. The default full-resolution deliverable is `animation/motion-defined-text.mp4`.

## Edit

- [scenes.py](scenes.py) defines typography (`Inter` and `IBM Plex Mono`), layout, easing, and scene timing.
- [render.py](render.py) loads the existing checkpoints and evaluation metrics (`results/metrics.json`, `results/str_metrics.json`, `results/template_metrics.json`, `results/ctc_metrics.json`), computes `classical.py` intermediates (`residual(+bg)`, `residual(-bg)`, `evidence`), validates clip masks and OCR predictions against `results/clips.csv` and `results/ocr_predictions.csv`, and encodes the silent H.264 frames.

The video progresses through ten scenes on held-out clip 48 (**HJY**, `dx=1, dy=0, dot=1`): opening motion (`6.5` s), frozen still (`3.0` s), single-frame Static CNN failure (`0.262` IoU, `0.0%` recognition), recurrent ConvLSTM (`11,324` params), joint spatial-temporal 3D CNN volume and sliding 3D kernel (`11,144` params), deterministic shift-and-subtract math (`0` params), four-way mask comparison, ordered-vs-shuffled temporal ablation across all three temporal decoders, unseen `4 px/frame` speed (`0.482` vs `0.174` / `0.168` mean IoU across 160 clips), and the mask-IoU vs exact/character recognition finale (`PARSeq`, `Template DP`, and domain `CTCRecognizer`). All aggregate numbers come directly from the 160-clip JSON result files.

The opening shows 6.5 seconds of uninterrupted motion at 15 source frames per second (two video frames per stimulus frame at 30 fps, avoiding pulldown judder), then freezes on the last frame (`opening[-1]`). The generator extends the texture fields backward in time via `preroll` while preserving the original eight frames and velocities. FFmpeg exports BT.709 H.264 with CRF 15 and fast start for the final file.
