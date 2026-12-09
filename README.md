# Motion-defined text

Can a small neural network read words hidden purely in moving random dots? On any single still frame, foreground and background dots share the same distribution, so the text exists only in temporal change across frames.

![60-frame moving random-dot stimulus on held-out Clip 48, pausing on a single still](results/motion.gif)

![Clip 48 model mask reconstructions (Static CNN, ConvLSTM, 3D CNN, Classical) and PARSeq OCR output](results/clip48-reveal.png)

**[Step-by-step code walkthrough (Clip 48: HJY)](WALKTHROUGH.md)** · **[Watch the 72-second showcase (silent MP4)](animation/motion-defined-text.mp4)** · [Detailed technical report](results/REPORT.md) · [Literature review](REFERENCES.md)

## Key findings

- **Single frames carry zero letter cue.** The single-frame Static CNN (`11,908` params) memorizes word placement (`0.262` IoU vs `0.279` prior) and scores `0.0%` OCR across all six recognisers.
- **Tiny temporal networks reconstruct masks from raw frames alone.** Trained from scratch without optical flow, an `11,144`-parameter **3D CNN** reaches `0.767` mean mask IoU and an `11,324`-parameter **ConvLSTM** reaches `0.752` across 160 unseen strings—but both collapse when frames are shuffled (`0.197` / `0.201`) or accelerated to unseen `4 px/frame` speeds (`0.174` / `0.168`).
- **Deterministic shift-and-subtract generalizes better and reads cleaner.** A zero-parameter classical baseline ([classical.py](classical.py)) matches mask overlap (`0.756` IoU), transfers to unseen `4 px/frame` speed (`0.482` IoU), and produces sharper glyph edges—outperforming both CNNs under every recogniser.
- **Mask IoU is not readability.** On untouched disjoint known-font clips (`fresh_test`, `seed=4242`), Classical reconstruction paired with unprivileged font-aware **Template DP** (`0` learned params) reaches **90.0% exact-string accuracy** and **95.8% character accuracy** (`98.1%` / `99.4%` on clean ground truth).

## Reconstruction quality (Mask IoU)

Mean foreground intersection over union (IoU) across `n = 160` paired held-out clips (`seed = 1701`). No single method wins everywhere: learned temporal models score higher on unseen serif fonts (`font`, `stix`), while Classical wins on unseen motion speeds (`3–4 px/frame`) and 2-frame latency (`0.635` IoU at `2` frames vs `3` for 3D CNN and `5` for ConvLSTM).

| Decoder | Params trained | New strings | New dot seeds | STIX font | Unseen `4 px/frame` | Shuffled frames |
|---|---:|---:|---:|---:|---:|---:|
| Static CNN (1 frame) | 11,908 | 0.262 | 0.263 | 0.207 | 0.262 | 0.263 |
| 3D CNN (`VideoCNN`) | 11,144 | **0.767** | **0.767** | **0.655** | 0.174 | 0.197 |
| CNN + ConvLSTM | 11,324 | 0.752 | 0.748 | 0.636 | 0.168 | 0.201 |
| Classical shift-subtract | 0 | 0.756 | 0.757 | 0.613 | **0.482** | **0.348** |

- **Static control:** Paired Static CNN scores with matched vs unrelated clips differed by `0.0000` (95% bootstrap CI `[-0.0008, +0.0008]`). Exact tables and intervals: [REPORT.md](results/REPORT.md#mean-intersection-over-union).

![Mask IoU generalization and frame-count curves](results/generalization_and_prefixes.png)

## From masks to strings (Mask IoU vs exact & character accuracy)

We report three distinct metrics across six recognisers with zero dictionaries, language models, or privileged test metadata:
- **Mask IoU:** pixel overlap against the binary target mask (`0–1`).
- **Exact-string accuracy:** percentage of `2–4` character strings recognized cleanly without any error.
- **Character accuracy (`1 - CER`):** `1 - (total Levenshtein edits / total ground-truth chars)` (~15–25 pts higher than exact accuracy since one bad character fails a whole string).

We keep original **`orig_test` (`seed=1701`, `n=160`)** and untouched disjoint **`fresh_test` (`seed=4242`, `n=160`)** separate, and distinguish **trained experiment parameters** (`CTCRecognizer` `394,725`) and **zero-parameter CV** (`Template DP`) from **frozen pretrained baselines** (`PARSeq` `23.83M`, `SVTRv2` `20.98M`):

| Mask source | Test split | PARSeq NAR (`23.83M` frozen) | Domain CTC (`394,725` trained) | Template DP (`0` params, known fonts) |
|---|---|---:|---:|---:|
| Static CNN | `orig_test` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| 3D CNN | `orig_test` | 61.9% / 83.3% | 56.9% / 81.1% | 65.6% / 81.3% |
| 3D CNN | `fresh_test` | 58.1% / 82.1% | 56.2% / 81.0% | 69.4% / 85.3% |
| ConvLSTM | `orig_test` | 56.9% / 81.9% | 52.5% / 79.2% | 68.8% / 83.5% |
| ConvLSTM | `fresh_test` | 56.9% / 81.0% | 53.1% / 81.0% | 73.8% / 87.2% |
| **Classical shift-subtract** | `orig_test` | **73.1% / 89.8%** | **73.1% / 88.4%** | **83.8% / 92.9%** |
| **Classical shift-subtract** | `fresh_test` | **73.1% / 89.3%** | **74.4% / 88.8%** | **90.0% / 95.8%** |
| Ground truth | `orig_test` | 91.2% / 97.1% | 92.5% / 97.6% | 98.1% / 99.4% |
| Ground truth | `fresh_test` | 88.1% / 96.4% | 94.4% / 98.3% | 98.1% / 99.4% |

*(Values are `exact-string accuracy / character accuracy`. See [WALKTHROUGH.md](WALKTHROUGH.md#step-3--turning-reconstructed-masks-into-readable-text) for Clip 48 intermediates and [REPORT.md](results/REPORT.md#ocr-evaluation) for EasyOCR `41.2%` Classical / `76.2%` GT, Tesseract `37.5%` / `74.4%`, SVTRv2 `65.6%` / `91.9%`, CIs, and glyph audit details.)*

- **Why Classical + Template DP reaches `90.0%` / `95.8%` on `fresh_test`:** Classical avoids the fused contours introduced by learned `PixelShuffle` upsampling (`44.3%` fused contours on 3D CNN failures), while font-aware Template DP resolves small `DejaVuSansMono` `0/O` glyphs (`2–6 px` native difference at sizes `14–20 px`) that bicubic STR resizing blurs.
- **Unseen-font limitation:** Template DP builds templates strictly from the two training fonts, so accuracy drops on unseen serif faces (`57.5%` DejaVu Serif / `38.8%` STIX General GT vs `91.2%` / `90.0%` for zero-shot `PARSeq NAR`).

![Recognition benchmark across six recognisers](results/recognition_benchmark.png)

## Quick start (with included weights)

Core dependencies run on CPU (`requirements.txt`, plus FFmpeg on `PATH` if rendering `.mp4`):

```sh
python -m pip install -r requirements.txt
python demo.py --out results
```

Run `python -m unittest -v` for the 5 deterministic generator/model checks or `python evaluate.py --out results --samples 160` to rescore the supplied checkpoints. See [WALKTHROUGH.md](WALKTHROUGH.md) to trace Clip 48 (`HJY`) file-by-file.

## Full reproduction

Install core dependencies (`requirements.txt`) for training, glyph auditing, Template DP, Domain CTC, figure plotting, and animation rendering. Optional external OCR/STR evaluation (`evaluate_ocr.py`, `evaluate_str.py`) additionally requires [requirements-ocr.txt](requirements-ocr.txt) and Tesseract 5.x on `PATH`:

```sh
python -m pip install -r requirements.txt
python -m pip install -r requirements-ocr.txt   # optional: EasyOCR, PARSeq, SVTRv2
python -m unittest -v
python train.py --out runs/reproduction
python evaluate.py --out runs/reproduction --samples 160
python audit_glyphs.py
python evaluate_ocr.py --out runs/reproduction --samples 160
python evaluate_str.py --out runs/reproduction --samples 160
python template_ocr.py --out runs/reproduction --samples 160
python recognizer.py --out runs/reproduction --samples 160
python plot_figures.py --out runs/reproduction
python animation/render.py
```

## Repository layout

| Component | Purpose |
|---|---|
| [WALKTHROUGH.md](WALKTHROUGH.md) | Code-linked step-by-step guide tracing held-out Clip 48 (`HJY`) end-to-end |
| [stimulus.py](stimulus.py), [test_experiment.py](test_experiment.py) | Deterministic random-dot generator (`SHA-256` split partition) and 5 integrity checks |
| [models.py](models.py), [classical.py](classical.py), [train.py](train.py) | Static CNN (`11,908`), 3D CNN (`11,144`), ConvLSTM (`11,324`), and classical decoder (`0`) |
| [evaluate.py](evaluate.py), [audit_glyphs.py](audit_glyphs.py) | Paired mask evaluation and `40,320`-pair glyph distinguishability audit |
| [evaluate_ocr.py](evaluate_ocr.py), [evaluate_str.py](evaluate_str.py) | Frozen external OCR (`Tesseract`, `EasyOCR`) and STR (`PARSeq` `23.83M`, `SVTRv2` `20.98M`) |
| [template_ocr.py](template_ocr.py), [recognizer.py](recognizer.py) | Training-font 1D Template DP (`0` params) and domain-adapted `CTCRecognizer` (`394,725` trained params) |
| [plot_figures.py](plot_figures.py), [demo.py](demo.py) | Reproducible PNG figures (`results/*.png`) and Clip 48 animated GIF / Clip 0 reveal MP4 |
| [animation/](animation/README.md) | 10-scene storyboard (`scenes.py`), silent `1080×1350` MP4 renderer (`render.py`), bundled OFL fonts |
| [results/](results/REPORT.md) | Checkpoints (`.pt`), metrics (`.json`/`.csv`), figures (`.png`), and full [REPORT.md](results/REPORT.md) |

## Scope and license

This single-seed CPU study tests stationary 2–4 character uppercase alphanumeric masks under integer translations; continuous subpixel velocities, natural backgrounds, and real video transfer remain open. Showcase animation and `results/motion.gif` use held-out Clip 48 (`HJY`); the 12-second `results/motion-text.mp4` reveal uses Clip 0 (`2P8N`). See [REFERENCES.md](REFERENCES.md) for attribution to *Ghost Font* (Eric Lu), *Time Blindness* (CVPR 2026), and *Object Segmentation from Common Fate* (NeurIPS 2024).

Code is licensed under the [MIT License](LICENSE); bundled fonts in `animation/fonts/` remain under SIL OFL 1.1 ([OFL-Inter.txt](animation/fonts/OFL-Inter.txt), [OFL-IBMPlexMono.txt](animation/fonts/OFL-IBMPlexMono.txt)).
