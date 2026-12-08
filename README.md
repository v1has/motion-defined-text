# Motion-defined text

Can a small neural network read words hidden purely in moving random dots? On any single still frame, foreground and background dots follow the same random distribution, so letters only exist through motion across frames.

![Eight frames of the first held-out clip, shown in a loop](results/motion.gif)

**[Watch the 72-second showcase (silent MP4)](animation/motion-defined-text.mp4)** · [12-second reveal](results/motion-text.mp4) · [Detailed technical report](results/REPORT.md) · [Literature review](REFERENCES.md)

## Key findings

- **A single frame carries zero letter signal.** The single-frame Static CNN learns only where words tend to appear (`0.262` IoU vs `0.279` spatial prior; `0.0%` OCR accuracy across all recognisers).
- **Tiny temporal networks reconstruct masks from raw frames alone.** Without optical-flow preprocessing or pretraining, an `11,144`-parameter **3D CNN** reaches `0.767` mean mask IoU and an `11,324`-parameter **ConvLSTM** reaches `0.752` across 160 unseen strings. Both collapse when frames are shuffled or accelerated to unseen `4 px/frame` speeds (`0.174` / `0.168` IoU).
- **Deterministic shift-and-subtract generalizes better and reads cleaner.** A zero-parameter classical decoder ([classical.py](classical.py)) matches temporal mask overlap (`0.756` IoU), retains signal at unseen `4 px/frame` speed (`0.482` IoU), and preserves sharper glyph boundaries—outperforming both neural models under every tested text recogniser.
- **Mask overlap (`IoU`) is not readability (`OCR`).** On untouched disjoint known-font clips (`fresh_test`, `seed=4242`), Classical reconstruction paired with unprivileged font-aware **Template DP** reaches **90.0% exact-string accuracy** and **95.8% character accuracy** (`98.1%` / `99.4%` on ground truth).

## Reconstruction quality (Mask IoU)

Each score averages foreground intersection over union (IoU) across `n = 160` paired held-out clips (`seed = 1701`).

| Decoder | Params trained | New strings | New dot placements | STIX font | Unseen `4 px/frame` speed | Shuffled frames |
|---|---:|---:|---:|---:|---:|---:|
| Static CNN (1 frame) | 11,908 | 0.262 | 0.263 | 0.207 | 0.262 | 0.263 |
| 3D CNN | 11,144 | **0.767** | **0.767** | **0.655** | 0.174 | 0.197 |
| CNN + ConvLSTM | 11,324 | 0.752 | 0.748 | 0.636 | 0.168 | 0.201 |
| Classical shift-subtract | 0 | 0.756 | 0.757 | 0.613 | **0.482** | **0.348** |

- **How quickly do masks emerge?** Crossing `0.60` IoU takes `2` frames classically (`0.635`), `3` frames for the 3D CNN (`0.620`), and `5` frames for the ConvLSTM (`0.661`).
- **Control check:** Paired Static CNN scores with matched vs unrelated frames differed by `0.0000` (95% bootstrap CI `[-0.0008, +0.0008]`), confirming zero static spatial leakage.

![Mask IoU generalization and frame-count curves](results/generalization_and_prefixes.png)

## From reconstructed masks to readable text

We report three distinct metrics across six recognisers without dictionaries, language models, or per-sample test metadata:

- **Mask IoU:** pixel overlap against the binary target mask (`0`–`1`).
- **Exact-string accuracy:** percentage of clips where the entire `2–4` character string matches ground truth cleanly.
- **Character accuracy (`1 - CER`):** corpus-level character precision (`1 - total edit distance / total ground-truth chars`). Because one mistyped character fails a full string, character accuracy sits ~15–25 points higher than exact-string accuracy.

### Original (`seed=1701`) vs untouched fresh (`seed=4242`) held-out tests

All `160` labels in `fresh_test` are disjoint from `orig_test`. General-purpose pretrained engines (`PARSeq`, `SVTRv2`, `EasyOCR`, `Tesseract`) are evaluated frozen without fine-tuning; our **Domain CTC** model (`394,725` trained params) and **Template DP** (`0` trained params, templates built solely from the two training fonts) use no unseen-font or test data.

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

*(Values are `exact-string accuracy / character accuracy`. See [REPORT.md](results/REPORT.md) for EasyOCR `41.2%` Classical / `76.2%` GT, Tesseract `37.5%` / `74.4%`, SVTRv2 `65.6%` / `91.9%`, confidence intervals, and full ablations.)*

**Why those numbers behave as they do:**
1. **Why Classical beats CNNs on recognition:** Despite slightly lower mask IoU (`0.756` vs `0.767`), Classical shift-subtract avoids the fused character contours caused by learned `PixelShuffle` upsampling (`44.3%` fused contours on 3D CNN failures), reaching **90.0% exact / 95.8% char accuracy** on `fresh_test` with Template DP and leading all six recognisers.
2. **Why `0/O` fooled general OCR on ground truth:** A `40,320`-pair glyph audit ([audit_glyphs.py](audit_glyphs.py)) confirmed zero identical pairs, but `DejaVuSansMono-Bold` `0` and `O` differ by only `2–6` native pixels at `14–20 px`—which bicubic resizing blends to `2.3%` pixel difference under `PARSeq`.
3. **Unseen-font limitation of Template DP:** Because **Template DP** only stores templates for the two bold sans training fonts, exact accuracy drops sharply on unseen serif faces (`57.5%` DejaVu Serif / `38.8%` STIX General ground truth vs `91.2%` / `90.0%` for zero-shot `PARSeq NAR`). Generalization across arbitrary fonts requires a general-purpose STR model or unseen font templates.

![Recognition benchmark across six recognisers](results/recognition_benchmark.png)

![Qualitative mask reconstructions and failure modes](results/qualitative_gallery.png)

## Quick start (using included checkpoints)

Requires Python 3.12 and FFmpeg on `PATH` (for MP4 rendering). Core checkpoints (`static.pt`, `cnn3d.pt`, `convlstm.pt`, `ctc_recognizer.pt`) run directly on CPU:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python evaluate.py --out results --samples 160
python plot_figures.py
python demo.py --out results
```

## Full reproduction

Install core dependencies for training, glyph auditing, Template DP, Domain CTC, figure plotting, and showcase rendering (`requirements.txt`). Optional external OCR/STR benchmarks (`evaluate_ocr.py`, `evaluate_str.py`) additionally require [requirements-ocr.txt](requirements-ocr.txt) and a Tesseract 5.x binary on `PATH`:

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
| `stimulus.py`, `test_experiment.py` | Deterministic random-dot text generator (`SHA-256` split partition) and 5 integrity checks |
| `models.py`, `classical.py`, `train.py` | Static CNN (`11,908`), 3D CNN (`11,144`), ConvLSTM (`11,324`), and classical shift-and-subtract decoder |
| `evaluate.py`, `audit_glyphs.py` | Paired mask reconstruction evaluation and 40,320-pair glyph distinguishability audit |
| `evaluate_ocr.py`, `evaluate_str.py` | Frozen external OCR (`Tesseract`, `EasyOCR`) and STR (`PARSeq` `23.83M`, `SVTRv2` `20.98M`) benchmarks |
| `template_ocr.py`, `recognizer.py` | Training-font 1D Template DP (`0` params) and domain-adapted `CTCRecognizer` (`394,725` trained params) |
| `plot_figures.py`, `demo.py` | Reproducible figure generation and 12-second reveal / poster asset scripts |
| [animation/](animation/README.md) | 10-scene storyboard (`scenes.py`), silent `1080×1350` MP4 renderer (`render.py`), bundled OFL fonts |
| [results/](results/REPORT.md) | Saved `.pt` weights, `.json` / `.csv` metrics, diagnostic figures, and full [REPORT.md](results/REPORT.md) |

## Stimulus, scope, and license

Each clip renders an 8-frame `80 × 32` binary dot stimulus where stationary glyphs move opposite the background at `1–2 px/frame` (and `3–4 px/frame` in speed holdouts). Because foreground and background use matching Bernoulli densities and 2×2 dot stamping, single frames carry zero static glyph cues. Training, validation, and test strings are strictly partitioned by `SHA-256(label)`.

This single-seed CPU run studies stationary 2–4 character uppercase alphanumeric masks under integer translations; continuous subpixel velocities, background clutter, and natural video transfer remain open. Showcase animation uses held-out clip 48 (`HJY`), while the 12-second reveal uses clip 0 (`2P8N`). See [REFERENCES.md](REFERENCES.md) for attribution to *Ghost Font* (Eric Lu), *Time Blindness* (CVPR 2026), and *Object Segmentation from Common Fate* (NeurIPS 2024).

Code is released under the [MIT License](LICENSE); bundled fonts in `animation/fonts/` remain licensed under SIL OFL 1.1 ([OFL-Inter.txt](animation/fonts/OFL-Inter.txt), [OFL-IBMPlexMono.txt](animation/fonts/OFL-IBMPlexMono.txt)).
