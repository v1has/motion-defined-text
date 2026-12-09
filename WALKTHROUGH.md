# Code Walkthrough: Following Held-Out Clip 48 (`HJY`) End-to-End

This walkthrough traces one real held-out test sample—**Clip 48** (`HJY`, `split="test"`, `seed=1701`, `DejaVuSans-Bold.ttf`, `size=28`, `dx=1, dy=0, dot=1`)—through every stage of the repository. Every image, tensor activation, IoU score, and decoded string below comes directly from the saved weights and result files.

---

## Step 1 · Raw Moving Dots and Why One Frame Hides the Word

- **Code:** [`sample`](stimulus.py#L36) in [stimulus.py](stimulus.py), [`StaticCNN`](models.py#L11) in [models.py](models.py), and [`save_clip48_gif`](demo.py#L83) in [demo.py](demo.py).
- **Input:** `sample(48, split="test", seed=1701)` (or `preroll=56` for 64 continuous frames in `demo.py`). Returns a binary tensor `frames` of shape `(8, 32, 80)` and ground-truth boolean target `mask` of shape `(32, 80)`.
- **What changes (and what stays invariant):** Inside [`sample`](stimulus.py#L36), foreground and background dots are drawn from independent Bernoulli fields with the exact same probability (`density = 0.418` on Clip 48) and drift in opposite directions (`±1 px/frame`). Because both regions share the same spatial distribution—even after 2×2 dot stamping—any single frame (`frames[t]`) has zero static edge signal separating the letters from the background (`density fg minus bg = -0.0001` across 160 clips; see [`test_density_and_static_edge_statistics`](test_experiment.py#L40)).
- **Output:** The single-frame control [`StaticCNN`](models.py#L11) (`11,908` params) sees only `frames[:, :1]` and predicts a blurred center rectangle memorizing where words tend to appear:
  - Clip 48 Static CNN mask IoU: **`0.302`** (`0/3` recognition across engines: `L` on EasyOCR, `2EN0` on PARSeq, `IBB8` on Template DP).
  - 160-clip Static CNN mean IoU: **`0.262`** vs **`0.279`** training-set location prior (`0.0%` exact OCR across all six recognisers).

![60-frame moving random-dot stimulus on held-out Clip 48, pausing on one still frame](results/motion.gif)

![Four-way comparison on Clip 48: Static CNN (0.30), ConvLSTM (0.82), 3D CNN (0.86), Classical (0.92), Ground truth (HJY)](results/fig_four_way.png)

---

## Step 2 · Turning Frame-to-Frame Motion Into a Text Mask

Because pixels along the moving glyph boundaries turn on or off differently from pixels moving rigidly with the background dot field, three decoders extract that temporal cue in completely different ways:

| Method | Code | Trained params | Mechanism on `(8, 32, 80)` clip | Clip 48 IoU |
|---|---|---:|---|---:|
| Classical shift-subtract | [`classical`](classical.py#L7) | `0` | Tests 27 integer shifts (`dx ∈ [-4..4], dy ∈ [-1..1]`), cancels background at minimum mismatch `bg`, subtracts `residual(+bg) - residual(-bg)` | **`0.919`** |
| 3D CNN (`VideoCNN`) | [`VideoCNN`](models.py#L21) | `11,144` | Stacks all 8 frames as a `(1, 8, 32, 80)` volume, applies `Conv3d (2×5×5)` → `Conv3d (2×3×3)`, mean-pools over time, and upsamples with `PixelShuffle(2)` | **`0.860`** |
| CNN + ConvLSTM | [`RecurrentCNN`](models.py#L37) | `11,324` | Encodes each frame with `Conv2d`, updates `(hidden, cell)` sequentially for `t = 1..8`, and decodes `h8` via `PixelShuffle(2)` | **`0.823`** |

![Genuine intermediate maps and activations on Clip 48 for Classical, 3D CNN, and ConvLSTM](results/walkthrough_internals.png)

- **Input:** `frames` `(8, 32, 80)` from [`sample(48, "test", 1701)`](stimulus.py#L36).
- **What changes across each pipeline (shown above in [walkthrough_internals.png](results/walkthrough_internals.png)):**
  1. **Classical ([classical.py](classical.py#L7)):** Finds dominant background motion `bg = (+0, -1)` px/frame. `residual(+bg)` isolates disagreements around the moving `H J Y` glyphs while leaving empty background near zero; `residual(-bg)` inverts the pattern (high mismatch across the background noise floor). Subtracting `residual(+bg) - residual(-bg)` gives the net `evidence` map, which a `3×3` average pool (`> 0.03`) turns into a clean binary mask (`0.919` IoU).
  2. **3D CNN ([`VideoCNN`](models.py#L21)):** `Conv3d (2×5×5)` (`20` channels) detects short-range 3-frame motion pockets directly in `(T, H, W)` without recurrence, refines into a pooled `16×40` map, and decodes via `PixelShuffle(2)` (`>= 0.40` threshold → `0.860` IoU).
  3. **ConvLSTM ([`RecurrentCNN`](models.py#L37)):** At `h2` (2 frames), the hidden state is still dominated by random dot texture; by `h5` (5 frames) and `h8` (8 frames), the `H J Y` contours accumulate cleanly inside the 10-channel spatial state before decoding (`>= 0.50` threshold → `0.823` IoU).
- **Output:** Three `(32, 80)` boolean masks recovering `HJY`. Across `160` held-out test clips (`orig_test`), mean mask IoU reaches **`0.767`** (3D CNN), **`0.752`** (ConvLSTM), and **`0.756`** (Classical).

---

## Step 3 · Turning Reconstructed Masks Into Readable Text

Pixel overlap (`Mask IoU`) does not equal text readability: a thin break in one letter stroke barely changes IoU yet changes the predicted word.

- **Code:** Pretrained STR ([`STRRunner`](evaluate_str.py#L66) in [evaluate_str.py](evaluate_str.py)), external OCR ([`OCREngineRunner`](evaluate_ocr.py#L173) in [evaluate_ocr.py](evaluate_ocr.py)), font-aware DP ([`recognize_mask_dp`](template_ocr.py#L119) in [template_ocr.py](template_ocr.py)), domain-adapted CTC ([`CTCRecognizer`](recognizer.py#L44) in [recognizer.py](recognizer.py)), and pixel glyph check ([`audit_glyphs.py`](audit_glyphs.py)).
- **Input:** Each decoder's `(32, 80)` boolean mask (plus `ground_truth` as a reference ceiling). All evaluation runs without dictionaries, language models, or ground-truth hints.
- **What changes:**
  - General OCR/STR (`EasyOCR`, `Tesseract`, `SVTRv2`, `PARSeq`) invert, tight-crop, pad, and upscale the binary mask (validation-selected preprocessing) and decode logits greedily / context-free.
  - Font-aware [`recognize_mask_dp`](template_ocr.py#L119) (`0` learned params, templates rendered strictly from the two training fonts) matches local IoU + Chamfer distance via 1D dynamic programming.
  - Domain [`CTCRecognizer`](recognizer.py#L44) (`394,725` params trained solely on procedurally corrupted `train` masks) reads `32×80` native masks in `26.8 ms/clip` (`bs=160`).
- **Output on Clip 48 (`HJY`):**
  - `Static CNN`: `L` (EasyOCR), `2EN0` (PARSeq), `WNNN` (CTC), `IBB8` (Template DP) — complete failure.
  - `3D CNN` & `ConvLSTM`: **`HJY`** across EasyOCR, PARSeq NAR, Domain CTC, and Template DP.
  - `Classical`: **`HJY`** on EasyOCR, PARSeq NAR, and Domain CTC (`IIJY` on Template DP due to a slight serif-like notch on the `H`).
- **Output across full 160-clip benchmarks (original `seed=1701` vs disjoint `fresh_test` `seed=4242`):**
  - Even though `3D CNN` has slightly higher mean Mask IoU (`0.767` vs `0.756`), **Classical wins across every single recogniser** (`73.1%` vs `61.9%` PARSeq; `83.8%` vs `65.6%` Template DP on `orig_test`; **`90.0%` exact / `95.8%` char acc** vs `69.4%` exact on `fresh_test`). CNN `PixelShuffle` upsampling merges adjacent strokes (`44.3%` fused contours on 3D CNN failures), whereas Classical keeps crisp character separation.
  - Because one mistyped character fails the whole string, **character accuracy (`1 - CER`)** sits ~15–25 points higher than **exact-string accuracy** (`92.9%` vs `83.8%` on `orig_test`; `95.8%` vs `90.0%` on `fresh_test`).
  - **Known limitation:** **Template DP** knows only the two bold sans training fonts, so accuracy drops on unseen serif fonts (`57.5%` DejaVu Serif / `38.8%` STIX General GT vs `91.2%` / `90.0%` for `23.83M`-param frozen **PARSeq NAR**).

![Recognition benchmark across all six recognisers and IoU vs exact vs character accuracy](results/recognition_benchmark.png)

Full tables, confidence intervals, parameter counts (trained vs frozen pretrained), and the `40,320`-pair glyph audit are in [REPORT.md#ocr-evaluation](results/REPORT.md#ocr-evaluation) and [REPORT.md#unified-recognition-comparison-standard-ordered8-n--160](results/REPORT.md#unified-recognition-comparison-standard-ordered8-n--160).

---

## Step 4 · What the Controls Tell Us

- **Code:** Control variant generator in [`evaluate`](evaluate.py#L83) in [evaluate.py](evaluate.py) and figure generator in [`plot_qualitative_gallery`](plot_figures.py#L343) in [plot_figures.py](plot_figures.py).
- **Input:** Paired rerenders of the exact same `160` strings under shuffled frame order (`shuffled`) and faster horizontal motion (`speed` = `3 px/frame`, `speed4` = `4 px/frame`), plus unseen serif fonts (`font` = DejaVu Serif, `stix` = STIX General).
- **What changes & Output on Clip 48 + 160-clip aggregate:**
  - **Shuffled frames:** Scrambling the 8 frames destroys coherent motion. Clip 48 collapses from `0.860 / 0.823 / 0.919` to **`0.180`** (3D CNN, PARSeq: `FRRE`), **`0.206`** (ConvLSTM, PARSeq: `7OR`), and **`0.122`** (Classical, PARSeq: `NEEM`). Across `160` clips, both CNNs drop below the static baseline (`0.197` / `0.201` vs `0.262`), while Classical retains partial residual structure (`0.348` IoU).
  - **Faster unseen motion (`4 px/frame`, `speed4`):** Training clips only cover `1–2 px/frame` horizontally. On Clip 48 `speed4`, both CNNs smear horizontally (`0.247` → PARSeq `200`; `0.244` → `2R`), while [`classical`](classical.py#L7) searches `dx ∈ [-4..4]` and still recovers **`HJY`** cleanly (`0.615` IoU on Clip 48 under both PARSeq NAR and Template DP). Across `160` clips, mean IoU drops to `0.174` (3D CNN) and `0.168` (ConvLSTM) (`0.0%` exact OCR), whereas Classical holds **`0.482`** IoU and **`43.1%` / `51.2%`** Template DP exact accuracy (`orig_test` / `fresh_test`).
  - **No single decoder wins everywhere:** Learned temporal models edge ahead on **unseen serif fonts** ([`REPORT.md`](results/REPORT.md#mean-intersection-over-union): `0.655` 3D CNN vs `0.613` Classical on STIX General) and slightly on pixel IoU within training speeds, whereas Classical shift-subtract wins on **unseen speeds**, **2-frame latency** (`0.635` IoU at `prefix2`, see [`REPORT.md#number-and-order-of-frames`](results/REPORT.md#number-and-order-of-frames)), and **stroke readability**.

![Qualitative mask reconstructions across Clip 48 and failure modes](results/qualitative_gallery.png)

![Mask IoU generalization across fonts, speeds, shuffled frames, and prefix lengths](results/generalization_and_prefixes.png)

---

## Step 5 · Shortest Demo Command With Existing Weights

To verify the data invariants and regenerate the demo assets (`results/motion.gif`, `results/speed4.gif`, `results/demo-poster.png`, `results/curves.png`, `results/stimulus-check.png`) directly from the included weights in `results/` on CPU:

```sh
python -m pip install -r requirements.txt
python demo.py --out results
```

- **Input:** Included checkpoints (`results/static.pt`, `results/cnn3d.pt`, `results/convlstm.pt`) and deterministic clip samples from `stimulus.py`.
- **Output:** Renders [`render`](demo.py#L175) artifacts into `results/` directly without FFmpeg or retraining. To run the 160-clip mask evaluation safely from those checkpoints into a separate folder (`MASK_REPORT.md`, `metrics.json`, `clips.csv`), run `python evaluate.py --out results --save-dir runs/eval --samples 160`; see [Full reproduction](README.md#full-reproduction) for end-to-end training and optional external OCR/STR benchmarks.
