# Motion-defined text · LinkedIn animation

The full film is a 42-second H.264 MP4 at 1080 × 1350 and 30 fps, with a restrained ambient electronic synth bed that cuts cleanly when the stimulus freezes (the film is also fully understandable muted; pass `--silent` to omit audio). The preview uses the same timeline at roughly half resolution.

## Render

From the repository root, use the experiment's Python environment and an FFmpeg build with libx264 on PATH.

```sh
python -m pip install -r requirements.txt
python animation/render.py --preview
python animation/render.py
```

Use `--ffmpeg /path/to/ffmpeg` to select a binary, `--silent` to omit the audio track, or `--out path/to/video.mp4` to override the output. The default outputs are `animation/preview.mp4` and `animation/motion-defined-text.mp4`.

## Edit

- [scenes.py](scenes.py) defines typography (`Inter` and `IBM Plex Mono`), layout, easing, and scene timing.
- [render.py](render.py) loads the existing checkpoints and OCR results, validates clip masks and OCR predictions against `results/clips.csv` and `results/ocr_predictions.csv`, synthesizes the optional ambient synth track, and encodes the frames.

The video uses held-out clip 48, **HJY**, where the random-dot stimulus moves cleanly (`dx=1, dy=0, dot=1`) and all three temporal decoders recover legible masks that EasyOCR reads accurately (`0.860` / `0.823` / `0.919` IoU, collapsing when shuffled), while at `4 px/frame` horizontal speed (`speed4`) only the classical decoder still recovers the letters (`0.615` vs `0.247` / `0.244` IoU on this clip; `0.482` vs `0.174` / `0.168` mean IoU across 160 clips). All aggregate mask IoU and OCR numbers in the film come directly from the 160-clip evaluation in `results/metrics.json` and `results/ocr_metrics.json`.

The opening shows 6.5 seconds of uninterrupted motion at 15 source frames per second (two video frames per stimulus frame at 30 fps, avoiding pulldown judder), then freezes on the last frame (`opening[-1]`). The generator extends the texture fields backward in time via `preroll` while preserving the original eight frames and velocities. FFmpeg exports BT.709 H.264 with CRF 15 and fast start for the final file.
