# Motion-defined text

Can a small neural network read words hidden purely in moving random dots? On any single still frame, foreground and background dots share the exact same distribution, so letters exist only in temporal change across frames.

![60-frame moving random-dot stimulus on held-out Clip 48, pausing on one still frame](results/motion.gif)

Watch the box above: while moving (`60` frames at `±1 px/frame`), the letters **HJY** stand out cleanly. The instant motion stops (`PAUSED`), the word disappears back into uniform noise. Here is what four different decoders recover from those same eight frames, followed by the target mask:

![Four-way comparison on Clip 48: Static CNN (0.30), ConvLSTM (0.82), 3D CNN (0.86), Classical (0.92), Ground truth (HJY)](results/fig_four_way.png)

**[Step-by-step code walkthrough (Clip 48: HJY)](WALKTHROUGH.md)** · [Detailed technical report](results/REPORT.md) · [Literature review](REFERENCES.md)

---

## 1. Why a single frame carries zero signal

Inside [stimulus.py](stimulus.py), foreground and background dots are drawn from independent Bernoulli fields with equal density (`density fg minus bg = -0.0001` across 160 clips) and shared `2×2` dot stamping. Because a single still contains no luminance or boundary cue, the single-frame **Static CNN** (`11,908` params) memorizes only where words tend to sit on the canvas (`0.262` IoU vs `0.279` spatial prior) and fails OCR completely (`0.0%` across all six recognisers).

![Static 2D CNN single-frame control on Clip 48 showing blurred spatial prior output (IoU 0.30) vs HJY](results/fig_static_control.png)

---

## 2. Three ways to read motion across 8 frames

Given an `8 × 32 × 80` binary clip with zero optical-flow pretraining, we compare three distinct mechanisms:

### Recurrent memory — CNN + ConvLSTM (`11,324` params)
[`RecurrentCNN`](models.py#L37) encodes each frame with a shared `Conv2d` layer, passes a persistent `10`-channel hidden state `(16×40)` sequentially from `h1` through `h8`, and upsamples `h8` via `PixelShuffle(2)` (`0.752` mean IoU across 160 clips; `0.82` on Clip 48).

![ConvLSTM recurrent architecture unrolling frames 01–08 through shared encoder and h1–h8 states to HJY](results/fig_convlstm.png)

### Joint spatial-temporal filtering — 3D CNN (`11,144` params)
[`VideoCNN`](models.py#L21) stacks all 8 frames into a `(8, 32, 80)` volume, sweeps `Conv3d (2×5×5)` and `(2×3×3)` kernels across 3-frame pockets, mean-pools over time, and upsamples (`0.767` mean IoU across 160 clips; `0.86` on Clip 48). In this single-seed run on stationary 8-frame synthetic clips, the tested 3D CNN (`11,144` params) slightly outperformed the tested ConvLSTM (`11,324` params) (`0.767` vs `0.752` IoU); longer sequences, moving targets, or different capacities remain untested.

![3D CNN stacking frames 01–08 with a 3-frame spatial-temporal kernel prism to decode HJY](results/fig_cnn3d.png)

### Deterministic math — Classical shift-and-subtract (`0` learned params)
[`classical`](classical.py#L7) needs no training at all. Across adjacent frames, it searches `27` integer shifts (`dx ∈ [-4..4], dy ∈ [-1..1]`) to find the background velocity `bg` with minimum pixel mismatch (`bg = (+0, -1)` on Clip 48). Subtracting opposite-shift residuals `residual(+bg) − residual(−bg)` cancels random background noise, leaving a clean glyph evidence map (`> 0.03` after `3×3` smoothing → `0.756` mean IoU; `0.92` on Clip 48).

![Classical shift-and-subtract pipeline on Clip 48 subtracting residual(+bg) minus residual(-bg) to recover HJY](results/fig_classical.png)

---

## 3. Mask reconstruction across `n = 160` held-out clips

| Decoder | Params trained | New strings | New dot seeds | STIX font | Unseen `4 px/frame` | Shuffled frames |
|---|---:|---:|---:|---:|---:|---:|
| Static CNN (1 frame) | 11,908 | 0.262 | 0.263 | 0.207 | 0.262 | 0.263 |
| 3D CNN (`VideoCNN`) | 11,144 | **0.767** | **0.767** | **0.655** | 0.174 | 0.197 |
| CNN + ConvLSTM | 11,324 | 0.752 | 0.748 | 0.636 | 0.168 | 0.201 |
| Classical shift-subtract | 0 | 0.756 | 0.757 | 0.613 | **0.482** | **0.348** |

- **Static control:** Paired Static CNN scores on matched vs unrelated clips differ by `0.0000` (95% bootstrap CI `[-0.0008, +0.0008]`).
- **Evidence speed:** Crossing `0.60` IoU takes `2` frames classically (`0.635`), `3` frames for the 3D CNN (`0.620`), and `5` frames for the ConvLSTM (`0.661`).
- **Font generalization:** Learned models transfer slightly better to unseen serif fonts (`0.655` 3D CNN vs `0.613` Classical on STIX General).

![Mask IoU generalization across fonts, speeds, shuffled frames, and 1–8 frame prefixes](results/generalization_and_prefixes.png)

---

## 4. Controls: temporal order & unseen speeds

### Shuffling frame order destroys neural reconstructions
When the exact same 8 frames are reordered randomly, both neural networks drop below the static baseline (`0.197` and `0.201` IoU vs `0.262`), proving they rely on temporal transitions rather than single-frame textures. Classical retains partial pairwise motion structure (`0.348` mean IoU; `0.12` on Clip 48).

![Ordered vs shuffled Clip 48 mask outputs across 3D CNN, ConvLSTM, and Classical](results/fig_shuffled.png)

### Faster unseen motion (`4 px/frame`) breaks both CNNs
During training, words move horizontally at only `1–2 px/frame`. When accelerated to an unseen `4 px/frame` (`speed4` below), both learned networks smear horizontally (`0.174` / `0.168` mean IoU; `0.0%` exact OCR), whereas [`classical`](classical.py#L7) searches `dx ∈ [-4..4]` explicitly and still recovers legible letters (`0.482` mean IoU; `0.62` and `"HJY"` on Clip 48).

![Clip 48 stimulus accelerated to unseen 4 px/frame horizontal speed](results/speed4.gif)

![Four-way comparison on Clip 48 at unseen 4 px/frame speed showing Classical recovery (IoU 0.62) while neural models smear](results/fig_speed4.png)

---

## 5. Mask overlap ≠ readable text (OCR benchmark)

Higher mask IoU does not guarantee readability: thin merged strokes barely lower pixel overlap yet flip characters during recognition. Compare **Clip 48** (`"HJY"`) against **Clip 12 (`C4XY`)**, where the 3D CNN reaches higher IoU (`0.816`) yet `PARSeq` misreads `"CAXY"`, while Classical scores lower IoU (`0.682`) yet keeps the `4` separated so `PARSeq` reads **`"C4XY"`**:

![Clip 48 clean recognition vs Clip 12 IoU reversal (3D CNN 0.816 IoU -> CAXY vs Classical 0.682 IoU -> C4XY)](results/fig_ocr_contrast.png)

We evaluate six recognisers with zero dictionaries, language models, or privileged test metadata across **original held-out test (`orig_test`, `seed=1701`, `n=160`)** and an untouched disjoint **fresh test (`fresh_test`, `seed=4242`, `n=160`)**, reporting three distinct metrics:
- **Mask IoU:** binary pixel overlap (`0–1`).
- **Exact-string accuracy:** percentage of full `2–4` char strings matched cleanly.
- **Character accuracy (`1 - CER`):** `1 - (total Levenshtein edits / total ground-truth chars)` (~15–25 pts higher since one wrong character fails a string).

We distinguish **trained experiment models** (`CTCRecognizer` `394,725` params trained solely on degraded training masks) and **zero-parameter CV** (`Template DP`) from **frozen pretrained STR models** (`PARSeq` `23.83M`, `SVTRv2` `20.98M`):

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

- **Why Classical + Template DP reaches `90.0%` / `95.8%` on `fresh_test`:** Classical avoids the fused contours of learned upsampling (`44.3%` fused contours on 3D CNN failures), and font-aware Template DP resolves small `DejaVuSansMono` `0/O` differences (`2–6 px` natively at sizes `14–20 px`) blurred by bicubic STR resizing.
- **Unseen-font limitation:** Because Template DP uses templates built strictly from the two training fonts, accuracy drops on unseen serif faces (`57.5%` DejaVu Serif / `38.8%` STIX General GT vs `91.2%` / `90.0%` for zero-shot `PARSeq NAR`).

![Recognition benchmark across all six recognisers](results/recognition_benchmark.png)

---

## Quick start (with included weights)

Core scripts and saved checkpoints run on CPU (`requirements.txt`, pure Python, no FFmpeg needed):

```sh
python -m pip install -r requirements.txt
python demo.py --out results
```

Run `python -m unittest -v` for the 5 generator/model sanity checks, or `python evaluate.py --out results --save-dir runs/eval --samples 160` to write `MASK_REPORT.md`, `metrics.json`, and `clips.csv` into `runs/eval/` without touching [REPORT.md](results/REPORT.md). See [WALKTHROUGH.md](WALKTHROUGH.md) to trace Clip 48 (`HJY`) file-by-file.

## Full reproduction

Install core dependencies (`requirements.txt`, which includes OpenCV for glyph auditing, Template DP, and Domain CTC training/eval). Optional external OCR/STR evaluation (`evaluate_ocr.py`, `evaluate_str.py`, and the optional PARSeq check in `recognizer.py`) additionally requires [requirements-ocr.txt](requirements-ocr.txt) and Tesseract 5.x on `PATH`:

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
| [plot_figures.py](plot_figures.py), [demo.py](demo.py) | Generates `results/fig_*.png`, `results/motion.gif`, `results/speed4.gif`, and summary charts |
| [results/](results/REPORT.md) | Saved weights (`.pt`), metrics (`.json`/`.csv`), figures (`.png`/`.gif`), and [REPORT.md](results/REPORT.md) |

## Scope and license

This single-seed CPU study tests stationary 2–4 character uppercase alphanumeric masks under integer translations; continuous subpixel velocities, natural backgrounds, and real video transfer remain open. Illustrations follow held-out Clip 48 (`HJY`). See [REFERENCES.md](REFERENCES.md) for attribution to *Ghost Font* (Eric Lu), *Time Blindness* (CVPR 2026), and *Object Segmentation from Common Fate* (NeurIPS 2024).

Released under the [MIT License](LICENSE).
