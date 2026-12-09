# Motion-defined text

Can a small neural network read words hidden purely in moving random dots? On any single still frame, foreground and background dots follow the exact same random distribution, so letters exist only in temporal change across frames.

![60-frame moving random-dot stimulus on held-out Clip 48, pausing on a single still](results/motion.gif)

![Clip 48 model mask reconstructions (Static CNN, ConvLSTM, 3D CNN, Classical) and PARSeq OCR output](results/clip48-reveal.png)

**[Step-by-step code walkthrough (Clip 48: HJY)](WALKTHROUGH.md)** · [Detailed technical report](results/REPORT.md) · [Literature review](REFERENCES.md)

---

## Step-by-step experiment story

### 1. Why a single frame carries zero signal

Inside [stimulus.py](stimulus.py), text and background use identical Bernoulli dot densities and common `2×2` dot stamping, drifting at `±1 px/frame` in opposite directions. A single still frame contains zero static luminance or edge cue (`density fg minus bg = -0.0001`). As a result, a single-frame **Static CNN** (`11,908` params) memorizes where words tend to appear (`0.262` IoU vs `0.279` spatial prior) and fails OCR completely (`0.0%` across all six recognisers).

![Why a single frame fails: Static CNN control and 0.262 IoU / 0.0% recognition](results/slides/01_single_frame_fails.png)

### 2. Three ways to extract text from motion

Given `8` binary frames (`8 × 32 × 80`), we compare three mechanisms with zero optical-flow pretraining:

1. **Recurrent memory (`CNN + ConvLSTM`, `11,324` params, [models.py](models.py)):** Encodes each frame with a shared `Conv2d`, updates a persistent `16×40` spatial hidden state sequentially from `h1` through `h8`, and upsamples `h8` to the mask.
2. **Joint spatial-temporal filtering (`3D CNN`, `11,144` params, [models.py](models.py)):** Stacks all 8 frames as a `(8, 32, 80)` volume and applies `Conv3d (2×5×5) → (2×3×3)` directly across 3-frame pockets without recurrence.
3. **Deterministic math (`Classical shift-and-subtract`, `0` learned params, [classical.py](classical.py)):** Tests `27` integer shifts (`dx ∈ [-4..4], dy ∈ [-1..1]`), aligns frames at minimum mismatch `bg`, subtracts `residual(+bg) − residual(−bg)`, and thresholds the smoothed difference (`> 0.03`).

![Recurrent ConvLSTM architecture and Clip 48 mask](results/slides/02_convlstm.png)

![Joint 3D CNN spatial-temporal volume and sliding 3D kernel](results/slides/03_cnn3d.png)

![Deterministic Classical shift-and-subtract equations and intermediates on Clip 48](results/slides/04_classical.png)

### 3. Mask reconstruction comparison (`n = 160` held-out clips)

Across `160` paired held-out strings (`seed = 1701`), the smaller **3D CNN** edges ahead on foreground pixel overlap (`0.767` IoU vs `0.752` ConvLSTM and `0.756` Classical), showing recurrent state is unnecessary over 8-frame windows. Paired Static CNN scores on matched vs unrelated clips differ by `0.0000` (95% bootstrap CI `[-0.0008, +0.0008]`).

| Decoder | Params trained | New strings | New dot seeds | STIX font | Unseen `4 px/frame` | Shuffled frames |
|---|---:|---:|---:|---:|---:|---:|
| Static CNN (1 frame) | 11,908 | 0.262 | 0.263 | 0.207 | 0.262 | 0.263 |
| 3D CNN (`VideoCNN`) | 11,144 | **0.767** | **0.767** | **0.655** | 0.174 | 0.197 |
| CNN + ConvLSTM | 11,324 | 0.752 | 0.748 | 0.636 | 0.168 | 0.201 |
| Classical shift-subtract | 0 | 0.756 | 0.757 | 0.613 | **0.482** | **0.348** |

![Four-way mask reconstruction comparison on Clip 48 and 160-clip IoU](results/slides/05_four_way_comparison.png)

![Mask IoU generalization across fonts, speeds, shuffled frames, and 1–8 frame prefixes](results/generalization_and_prefixes.png)

### 4. Controls: temporal order, unseen speeds, and unseen fonts

No single method wins under every shift:
- **Shuffled frames:** Scrambling the 8 frames collapses both CNNs below the static baseline (`0.197` / `0.201` IoU vs `0.262`), proving they rely on frame order rather than single-frame textures.
- **Unseen speed (`4 px/frame`):** Trained only on `1–2 px/frame`, both neural models smear and fail at `4 px/frame` (`0.174` / `0.168` IoU, `0.0%` OCR), whereas **Classical shift-and-subtract** searches `dx ∈ [-4..4]` explicitly and still recovers readable letters (`0.482` IoU; `61.5%` Clip 48 IoU).
- **Unseen fonts & frame latency:** Learned networks generalize slightly better to unseen serif fonts (`0.655` 3D CNN vs `0.613` Classical on STIX General), while Classical crosses `0.60` IoU fastest (`0.635` at `2` frames vs `3` for 3D CNN and `5` for ConvLSTM).

![Temporal shuffling ablation across 3D CNN, ConvLSTM, and Classical](results/slides/06_temporal_ablation.png)

![Unseen 4 px/frame speed holdout comparison](results/slides/07_unseen_speed.png)

### 5. Mask overlap ≠ readable text (OCR benchmark)

Because a tiny stroke break changes a letter without heavily hurting pixel IoU, we evaluate six recognisers with zero dictionaries, language models, or test metadata, reporting three separate metrics: **Mask IoU**, **Exact-string accuracy** (every character right), and **Character accuracy (`1 - CER`)** (~15–25 pts higher since one wrong character fails the full string).

We keep original **`orig_test` (`seed=1701`, `n=160`)** and untouched disjoint **`fresh_test` (`seed=4242`, `n=160`)** separate, and distinguish **parameters trained here** (`CTCRecognizer` `394,725`) and **zero-parameter CV** (`Template DP`) from **frozen pretrained STR models** (`PARSeq` `23.83M`, `SVTRv2` `20.98M`).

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

*(Values are `exact-string accuracy / character accuracy`. See [REPORT.md](results/REPORT.md#ocr-evaluation) for EasyOCR `41.2%` Classical / `76.2%` GT, Tesseract `37.5%` / `74.4%`, SVTRv2 `65.6%` / `91.9%`, CIs, and glyph audit details.)*

- **Why Classical + Template DP reaches `90.0%` / `95.8%` on `fresh_test`:** Classical preserves clean stroke separation instead of the fused contours caused by learned `PixelShuffle` upsampling (`44.3%` fused contours on 3D CNN failures), while font-aware Template DP resolves subtle `DejaVuSansMono` `0/O` differences (`2–6` native pixels at sizes `14–20 px`) blurred by bicubic STR resizing.
- **Unseen-font limitation:** Template DP only stores templates for the two bold sans training fonts, so accuracy drops on unseen serif faces (`57.5%` DejaVu Serif / `38.8%` STIX General GT vs `91.2%` / `90.0%` for zero-shot `PARSeq NAR`).

![Mask overlap vs exact-string and character accuracy across 160 clips](results/slides/08_ocr_results.png)

![Recognition benchmark across all six recognisers](results/recognition_benchmark.png)

---

## Quick start (with included weights)

All core scripts and included checkpoints run on CPU (`requirements.txt`, no FFmpeg needed):

```sh
python -m pip install -r requirements.txt
python demo.py --out results
```

Run `python -m unittest -v` for the 5 generator/model sanity checks, or `python evaluate.py --out results --samples 160` to rescore the saved checkpoints. See [WALKTHROUGH.md](WALKTHROUGH.md) for a file-by-file trace of Clip 48 (`HJY`).

## Full reproduction

Install core dependencies (`requirements.txt`) for training, glyph auditing, Template DP, Domain CTC, figure plotting, and demos. Optional external OCR/STR evaluation (`evaluate_ocr.py`, `evaluate_str.py`) additionally requires [requirements-ocr.txt](requirements-ocr.txt) and Tesseract 5.x on `PATH`:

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
| [plot_figures.py](plot_figures.py), [demo.py](demo.py) | Reproducible PNG plots and Clip 48 animated GIF / reveal asset generator |
| `results/slides/`, [results/](results/REPORT.md) | Inline visual slides, checkpoints (`.pt`), metrics (`.json`/`.csv`), figures (`.png`), and [REPORT.md](results/REPORT.md) |

## Scope and license

This single-seed CPU study tests stationary 2–4 character uppercase alphanumeric masks under integer translations; continuous subpixel velocities, natural backgrounds, and real video transfer remain open. Inline slides and `results/motion.gif` follow held-out Clip 48 (`HJY`). See [REFERENCES.md](REFERENCES.md) for attribution to *Ghost Font* (Eric Lu), *Time Blindness* (CVPR 2026), and *Object Segmentation from Common Fate* (NeurIPS 2024).

Released under the [MIT License](LICENSE).
