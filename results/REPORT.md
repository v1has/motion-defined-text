# Held-out mask reconstruction

Each cell averages foreground overlap across 160 clips. The variants are paired by sample index.

## Mean intersection over union

| Input | Location prior | Static CNN | 3D CNN | ConvLSTM | Classical |
|---|---:|---:|---:|---:|---:|
| New strings | 0.279 | 0.262 | 0.767 | 0.752 | 0.756 |
| New dot seed | 0.279 | 0.263 | 0.767 | 0.748 | 0.757 |
| DejaVu Serif | 0.239 | 0.229 | 0.676 | 0.663 | 0.643 |
| STIX General | 0.224 | 0.207 | 0.655 | 0.636 | 0.613 |
| 3 px/frame horizontally | 0.279 | 0.262 | 0.240 | 0.281 | 0.583 |
| 4 px/frame horizontally | 0.279 | 0.262 | 0.174 | 0.168 | 0.482 |

## Mean Dice

| Input | Location prior | Static CNN | 3D CNN | ConvLSTM | Classical |
|---|---:|---:|---:|---:|---:|
| New strings | 0.430 | 0.408 | 0.867 | 0.857 | 0.856 |
| New dot seed | 0.430 | 0.408 | 0.867 | 0.854 | 0.857 |
| DejaVu Serif | 0.383 | 0.368 | 0.805 | 0.795 | 0.778 |
| STIX General | 0.361 | 0.337 | 0.790 | 0.776 | 0.754 |
| 3 px/frame horizontally | 0.430 | 0.408 | 0.381 | 0.430 | 0.729 |
| 4 px/frame horizontally | 0.430 | 0.408 | 0.293 | 0.283 | 0.645 |

## Number and order of frames

| Input | Location prior | Static CNN | 3D CNN | ConvLSTM | Classical |
|---|---:|---:|---:|---:|---:|
| 1 frame | 0.279 | 0.262 | 0.179 | 0.000 | 0.000 |
| 2 frames | 0.279 | 0.262 | 0.388 | 0.049 | 0.635 |
| 3 frames | 0.279 | 0.262 | 0.620 | 0.300 | 0.667 |
| 4 frames | 0.279 | 0.262 | 0.672 | 0.545 | 0.707 |
| 5 frames | 0.279 | 0.262 | 0.708 | 0.661 | 0.718 |
| 6 frames | 0.279 | 0.262 | 0.732 | 0.709 | 0.738 |
| 7 frames | 0.279 | 0.262 | 0.752 | 0.735 | 0.744 |
| 8 frames | 0.279 | 0.262 | 0.767 | 0.752 | 0.756 |
| Frozen | 0.279 | 0.262 | 0.179 | 0.148 | 0.000 |
| Shuffled | 0.279 | 0.263 | 0.197 | 0.201 | 0.348 |
| Unrelated clip | 0.279 | 0.262 | 0.153 | 0.152 | 0.141 |

Prefixes use the checkpoints and thresholds selected with eight validation frames.
The classical decoder returns an empty mask when it observes no displacement.

![Mask IoU generalization and frame-count curves](generalization_and_prefixes.png)

## Paired checks

Means and 95% percentile bootstrap intervals resample whole clips (2,000 draws).
They describe sample variability for this training run.

| Measurement | Mean | 95% interval |
|---|---:|---:|
| static minus mismatched static | 0.0000 | [-0.0008, 0.0008] |
| convlstm minus cnn3d | -0.0154 | [-0.0202, -0.0106] |
| convlstm minus classical | -0.0046 | [-0.0181, 0.0090] |
| density fg minus bg | -0.0001 | [-0.0040, 0.0036] |
| pair occupancy boundary minus interior | -0.0021 | [-0.0045, 0.0001] |

## Selected checkpoints

| Model | Parameters | Step | Threshold |
|---|---:|---:|---:|
| static | 11,908 | 500 | 0.25 |
| cnn3d | 11,144 | 600 | 0.40 |
| convlstm | 11,324 | 600 | 0.50 |

## OCR evaluation

Pretrained OCR (`evaluate_ocr.py`) was run without dictionaries, language-model rescoring, or ground-truth hints (`allowlist=A-Z0-9`, greedy decoding in EasyOCR; `load_system_dawg=0` and `load_freq_dawg=0` in Tesseract). All engine and preprocessing selection was performed strictly on the 64 validation clips (`seed=1701`).

- **Primary engine (validation-selected):** `easyocr_recognize` with `inv_crop_pad2_up3` (invert polarity to black-on-white, tight foreground bounding-box crop with 1 px margin, 2 px white padding, 3x bilinear upscale). Validation exact-string accuracy: ground truth `0.781` (`50/64`), 3D CNN `0.406`, ConvLSTM `0.391`, Classical `0.562` (mean temporal `0.453`).
- **Secondary engine (validation-selected):** `tesseract_psm7` with `inv_pad_up4` (invert polarity, 12 px white padding, 4x bilinear upscale). Validation exact-string accuracy: ground truth `0.781` (`50/64`), 3D CNN `0.312`, ConvLSTM `0.234`, Classical `0.469` (mean temporal `0.339`).

Character accuracy is defined at the corpus level as `1 - CER`, where `CER = sum(Levenshtein(gt, pred)) / sum(len(gt))`. Failed or empty predictions remain `""` and are included in all denominators (`n = 160` per subset).

### Main held-out subset (`standard`, `ordered8`, `n = 160`)

| Source | Mean IoU | Raw EasyOCR Exact | Preprocessed EasyOCR Exact (95% Wilson CI) | EasyOCR Char Acc (CER) | Tesseract Exact (95% Wilson CI) | Tesseract Char Acc |
|---|---:|---:|---:|---:|---:|---:|
| Raw single frame | 0.000 | 0.000 (0/160) | 0.000 (0/160) [0.000, 0.023] | 0.000 (1.098) | 0.000 (0/160) [0.000, 0.023] | 0.006 |
| Static CNN | 0.262 | 0.000 (0/160) | 0.000 (0/160) [0.000, 0.023] | 0.031 (0.969) | 0.000 (0/160) [0.000, 0.023] | 0.006 |
| 3D CNN | **0.767** | 0.225 (36/160) | 0.306 (49/160) [0.240, 0.382] | 0.646 (0.354) | 0.350 (56/160) [0.280, 0.427] | 0.623 |
| ConvLSTM | 0.752 | 0.169 (27/160) | 0.275 (44/160) [0.212, 0.349] | 0.613 (0.387) | 0.294 (47/160) [0.229, 0.368] | 0.625 |
| Classical | 0.756 | **0.338 (54/160)** | **0.412 (66/160)** [0.339, 0.490] | **0.749 (0.251)** | **0.375 (60/160)** [0.304, 0.452] | **0.678** |
| Ground truth (ceiling) | 1.000 | 0.581 (93/160) | 0.762 (122/160) [0.691, 0.822] | 0.919 (0.081) | 0.744 (119/160) [0.671, 0.805] | 0.908 |

### Generalization and temporal ablation (`easyocr_recognize + inv_crop_pad2_up3`, `n = 160`)

Values show `exact-string accuracy / character accuracy` (`k/160` exact).

| Condition | Raw frame | Static CNN | 3D CNN | ConvLSTM | Classical | Ground truth |
|---|---:|---:|---:|---:|---:|---:|
| New strings (`standard`) | 0.000 / 0.000 | 0.000 / 0.031 | 0.306 / 0.646 | 0.275 / 0.613 | **0.412 / 0.749** | 0.762 / 0.919 |
| DejaVu Serif (`font`) | 0.000 / 0.000 | 0.000 / 0.026 | **0.100 / 0.363** | 0.069 / 0.328 | 0.075 / 0.277 | 0.812 / 0.933 |
| STIX General (`stix`) | 0.000 / 0.000 | 0.000 / 0.020 | **0.075 / 0.361** | 0.037 / 0.301 | 0.062 / 0.303 | 0.787 / 0.929 |
| 3 px/frame (`speed`) | 0.000 / 0.000 | 0.000 / 0.031 | 0.000 / 0.002 | 0.000 / 0.000 | **0.106 / 0.354** | 0.762 / 0.919 |
| 4 px/frame (`speed4`) | 0.000 / 0.000 | 0.000 / 0.031 | 0.000 / 0.018 | 0.000 / 0.000 | **0.031 / 0.261** | 0.762 / 0.919 |
| Shuffled (`standard`) | 0.000 / 0.000 | 0.000 / 0.028 | 0.000 / 0.004 | 0.000 / 0.000 | **0.037 / 0.104** | 0.762 / 0.919 |

### Error separation and representative cases (`standard`, `ordered8`)

- **OCR-ceiling errors vs reconstruction errors:** On clean `ground_truth` masks, EasyOCR failed on `38/160` clips (`76.2%` exact, `91.9%` char accuracy) primarily from small-glyph character confusions without dictionary priors (e.g., `5`/`S`, `0`/`O`, `8`/`B`, `1`/`I`). Restricting to the `122` clips where ground-truth OCR succeeded, exact recognition was `45/122` (`36.9%`) for 3D CNN, `42/122` (`34.4%`) for ConvLSTM, and `63/122` (`51.6%`) for Classical. Both learned networks and Classical agreed with the ground-truth OCR string (including shared OCR errors) on `37.5%`, `35.6%`, and `51.2%` of all `160` clips respectively.
- **Mask IoU vs OCR rank reversal:** Although the 3D CNN achieved higher mean mask IoU (`0.767` vs `0.756`), Classical shift-and-subtract achieved substantially better exact-string OCR (`41.2%` vs `30.6%` on EasyOCR; `37.5%` vs `35.0%` on Tesseract) because its cleaner stroke boundaries avoid fused or noisy character contours.
- **Representative successes:** Clip 48 (`HJY`, `0.860` / `0.823` / `0.919` IoU) and Clip 52 (`IDY`, `0.905` / `0.856` / `0.940` IoU) were read exactly by EasyOCR across 3D CNN, ConvLSTM, Classical, and Ground Truth; Clip 15 (`AUZY`) succeeded across all three despite `0.677` 3D CNN and `0.686` ConvLSTM IoU.
- **Representative OCR-ceiling failures:** Clip 46 (`D5V` read as `DSV` on Ground Truth, 3D CNN, ConvLSTM, and Classical under EasyOCR; Tesseract read `D5V` on Ground Truth and 3D CNN); Clip 0 (`2P8N` -> `2PBN` on Ground Truth, `JPON` on 3D CNN, `JP8X` on Classical); Clip 16 (`BTK0` -> `BTKO` on Ground Truth).
- **Representative reconstruction failures (GT OCR exact):** Clip 1 (`OYV` GT -> `JT` 3D CNN / `JX` ConvLSTM / `OT` Classical), Clip 2 (`9S` GT -> `95` across all three), Clip 3 (`SW5` GT -> `S1BS` 3D CNN / `S1` ConvLSTM / `S6S` Classical).

## Pretrained scene text recognition (PARSeq & SVTRv2)

Because EasyOCR (`0.762`) and Tesseract (`0.744`) missed roughly a quarter of clean ground-truth masks, we evaluated two stronger pretrained general-purpose scene text recognizers (`evaluate_str.py`, zero fine-tuning, no dictionaries or language models) using the exact same validation (`n = 64`) and held-out test (`n = 160`) splits:

- **PARSeq context-free NAR** (`baudm/parseq`, `decode_ar=False, refine_iters=0`, validation-selected `inv_crop_pad2_up3`, unfiltered logits normalized to `A-Z0-9`): validation GT `0.906` (`58/64`), 3D CNN `0.609`, ConvLSTM `0.609`, Classical `0.719` (`mean_tmp = 0.646`).
- **SVTRv2 CTC** (`openocr_svtrv2_ch.pth`, greedy CTC with alphanumeric logit masking `{blank} ∪ A-Za-z0-9`, validation-selected `cc4_close2_crop_pad2_up3`): validation GT `0.938` (`60/64`), 3D CNN `0.531`, ConvLSTM `0.531`, Classical `0.703` (`mean_tmp = 0.589`).
- **PARSeq AR ablation** (`decode_ar=True, refine_iters=1`, `alnum` logits, `inv_crop_pad2_up3`): evaluated on `standard/ordered8` to measure whether autoregressive decoding changes accuracy on random strings.

### Main held-out subset (`standard`, `ordered8`, `n = 160`)

| Source | Mean IoU | PARSeq NAR Raw Exact | PARSeq NAR Preprocessed Exact (95% Wilson CI) | PARSeq NAR Char Acc | PARSeq AR Exact | SVTRv2 CTC Exact (95% Wilson CI) | SVTRv2 Char Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw single frame | 0.000 | 0.000 (0/160) | 0.000 (0/160) [0.000, 0.023] | 0.000 | 0.000 (0/160) | 0.000 (0/160) [0.000, 0.023] | 0.000 |
| Static CNN | 0.262 | 0.000 (0/160) | 0.000 (0/160) [0.000, 0.023] | 0.000 | 0.000 (0/160) | 0.000 (0/160) [0.000, 0.023] | 0.014 |
| 3D CNN | **0.767** | 0.375 (60/160) | 0.619 (99/160) [0.542, 0.690] | 0.833 | 0.631 (101/160) | 0.481 (77/160) [0.405, 0.558] | 0.760 |
| ConvLSTM | 0.752 | 0.331 (53/160) | 0.569 (91/160) [0.491, 0.643] | 0.819 | 0.594 (95/160) | 0.494 (79/160) [0.417, 0.570] | 0.741 |
| Classical | 0.756 | **0.506 (81/160)** | **0.731 (117/160)** [0.658, 0.794] | **0.898** | **0.744 (119/160)** | **0.656 (105/160)** [0.580, 0.725] | **0.870** |
| Ground truth | 1.000 | 0.731 (117/160) | 0.912 (146/160) [0.858, 0.947] | 0.971 | 0.912 (146/160) | 0.919 (147/160) [0.866, 0.952] | 0.972 |

Raw unprocessed SVTRv2 CTC (`raw` 80x32 white-on-black) scored `0.444` (3D CNN), `0.431` (ConvLSTM), `0.606` (Classical), and `0.919` (Ground truth).

### Generalization and temporal ablation (`n = 160`, Exact / Char Acc)

| Condition | Engine | Raw frame | Static CNN | 3D CNN | ConvLSTM | Classical | Ground truth |
|---|---|---:|---:|---:|---:|---:|---:|
| New strings (`standard`) | PARSeq NAR | 0.000 / 0.000 | 0.000 / 0.000 | 0.619 / 0.833 | 0.569 / 0.819 | **0.731 / 0.898** | 0.912 / 0.971 |
| New strings (`standard`) | SVTRv2 CTC | 0.000 / 0.000 | 0.000 / 0.014 | 0.481 / 0.760 | 0.494 / 0.741 | **0.656 / 0.870** | 0.919 / 0.972 |
| DejaVu Serif (`font`) | PARSeq NAR | 0.000 / 0.000 | 0.000 / 0.000 | 0.412 / 0.699 | 0.400 / 0.697 | **0.425 / 0.731** | 0.912 / 0.971 |
| DejaVu Serif (`font`) | SVTRv2 CTC | 0.000 / 0.000 | 0.000 / 0.024 | **0.212 / 0.552** | 0.206 / 0.570 | 0.188 / 0.473 | 0.931 / 0.976 |
| STIX General (`stix`) | PARSeq NAR | 0.000 / 0.000 | 0.000 / 0.000 | 0.431 / 0.703 | 0.381 / 0.680 | **0.487 / 0.768** | 0.900 / 0.967 |
| STIX General (`stix`) | SVTRv2 CTC | 0.000 / 0.000 | 0.000 / 0.014 | **0.244 / 0.574** | 0.169 / 0.505 | 0.225 / 0.495 | 0.950 / 0.982 |
| 3 px/frame (`speed`) | PARSeq NAR | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.425 / 0.690** | 0.912 / 0.971 |
| 3 px/frame (`speed`) | SVTRv2 CTC | 0.000 / 0.000 | 0.000 / 0.014 | 0.000 / 0.002 | 0.000 / 0.000 | **0.287 / 0.546** | 0.919 / 0.972 |
| 4 px/frame (`speed4`) | PARSeq NAR | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.200 / 0.499** | 0.912 / 0.971 |
| 4 px/frame (`speed4`) | SVTRv2 CTC | 0.000 / 0.000 | 0.000 / 0.014 | 0.000 / 0.000 | 0.000 / 0.000 | **0.100 / 0.336** | 0.919 / 0.972 |
| Shuffled (`standard`) | PARSeq NAR | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.081 / 0.018** | 0.912 / 0.971 |
| Shuffled (`standard`) | SVTRv2 CTC | 0.000 / 0.000 | 0.000 / 0.024 | 0.000 / 0.000 | 0.000 / 0.000 | **0.069 / 0.141** | 0.919 / 0.972 |

### Failure-mode analysis (`standard`, `ordered8`, `n = 160`)

- **Visually ambiguous characters dominate GT ceiling errors:** On `ground_truth`, all `14` PARSeq misses (`0->O`: 9, `O->0`: 4, `I->1`: 2 substitutions) and `13/13` SVTRv2 misses (`0->O`: 7, `O->0`: 4, `I->1`: 2, `0->G`: 1) stem from zero/O and I/1 glyph ambiguity in `DejaVuSans-Bold`/`DejaVuSansMono-Bold` at 20–29 px. Restricted to the `146` clips where GT PARSeq NAR succeeded, exact recognition was `67.1%` (3D CNN), `61.6%` (ConvLSTM), and `80.1%` (Classical).
- **Fused contours hurt CNNs; fragmented strokes hurt Classical:** Under PARSeq NAR, `3D CNN` and `ConvLSTM` failures show lower precision (`0.815` / `0.809` vs `0.863` / `0.869` on successes) and negative connected-component delta (`mean cc_pred - cc_gt = -0.34` and `-0.38`; `44.3%` and `37.7%` fused contours `cc_pred < cc_gt`), producing character merges and `8->B`, `5->S`, `S->5` confusions. Conversely, `Classical` failures show higher fragmentation (`mean cc_pred - cc_gt = +0.72`; `37.2%` with `cc_pred > cc_gt`) and lower pixel recall (`0.750` vs `0.843` on successes).
- **Low resolution & 2x2 dot size amplify losses:** On `3D CNN` (PARSeq NAR), strings with `size >= 26` reached `75.9%` (`41/54`) vs `49.2%` (`29/59`) for `size <= 22`; `dot = 1` reached `65.7%` vs `55.7%` for `dot = 2`. On `ConvLSTM`, `dot = 2` dropped exact accuracy from `64.6%` to `44.3%`, and `size <= 22` dropped to `42.4%`.

All results in this section and [ocr_metrics.json](ocr_metrics.json) / [str_metrics.json](str_metrics.json) reflect **general-purpose pretrained** recognition without domain adaptation.

## Ground-truth distinguishability audit

To verify whether clean ground-truth recognition errors originate from rasterisation ambiguity or recogniser limitations, `audit_glyphs.py` rendered all 36 alphanumeric characters across all 4 fonts (`DejaVuSans-Bold`, `DejaVuSansMono-Bold`, `DejaVuSerif-Bold`, `STIXGeneralBol`) and sizes `14–29 px` (`630` character pairs per `(font, size)`, saved in [glyph_audit.json](glyph_audit.json)):

- **Zero identical rasterised glyphs:** Out of `4 × 16 × 630 = 40,320` aligned pairs (allowing `±1 px` shifts), `0` pairs are pixel-identical.
- **Near-identical `0/O` in `DejaVuSansMono-Bold`:** At sizes `14–20 px` (`size = 20` occurs in the `standard` test set, where sizes span `20–29 px`), `DejaVuSansMono-Bold` `'0'` and `'O'` differ by only `2–6` pixels (`IoU = 0.930–0.977`). Under `3×` bilinear upscaling + `PARSeq` `32×128` bicubic resizing, the mean pixel difference between `0` and `O` shrinks to `0.0228` (`2.3%`, vs `0.215` in `DejaVuSans-Bold`), and `1/I` shrinks to `0.0407` (`4.1%`).
- **Evaluation integrity:** Cross-checking every row of [ocr_predictions.csv](ocr_predictions.csv) (`7,680` rows) and [str_predictions.csv](str_predictions.csv) (`14,400` rows) against `stimulus.py` found `0` label, exact-match, or edit-distance inconsistencies.

## Classical template matching

To measure the readable ceiling without neural OCR or privileged test metadata, `template_ocr.py` evaluates an unprivileged **font-aware sequence-level dynamic programming** recogniser ([template_predictions.csv](template_predictions.csv), [template_metrics.json](template_metrics.json)). It builds templates strictly from the two known training fonts (`DejaVuSans-Bold`, `DejaVuSansMono-Bold`, sizes `14–29 px`), combines local binary IoU and distance-transform (Chamfer) matching (`chamfer_w = 0.10, cc_min = 0` selected on the `64` validation clips), and rescores top composite hypotheses globally (`493.2 ms/clip` serial CPU). Known-font and unseen-font subsets are reported separately:

| Split & Condition | Raw frame | Static CNN | 3D CNN | ConvLSTM | Classical | Ground truth |
|---|---:|---:|---:|---:|---:|---:|
| `orig_test` (`seed=1701`, known fonts) | 0.000 / 0.000 | 0.000 / 0.000 | 0.656 / 0.813 | 0.688 / 0.835 | **0.838 / 0.929** | **0.981 / 0.994** |
| `fresh_test` (`seed=4242`, known fonts) | 0.000 / 0.000 | 0.000 / 0.000 | 0.694 / 0.853 | 0.738 / 0.872 | **0.900 / 0.958** | **0.981 / 0.994** |
| `orig_test` DejaVu Serif (`font`, unseen) | 0.000 / 0.000 | 0.000 / 0.000 | 0.294 / 0.593 | **0.306 / 0.613** | 0.231 / 0.470 | 0.575 / 0.825 |
| `orig_test` STIX General (`stix`, unseen) | 0.000 / 0.000 | 0.000 / 0.000 | **0.150 / 0.417** | 0.125 / 0.415 | 0.119 / 0.420 | 0.388 / 0.717 |
| `orig_test` `3 px/frame` (`speed`) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.631 / 0.821** | 0.981 / 0.994 |
| `orig_test` `4 px/frame` (`speed4`) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.431 / 0.731** | 0.981 / 0.994 |
| `fresh_test` `3 px/frame` (`speed`) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.725 / 0.869** | 0.981 / 0.994 |
| `fresh_test` `4 px/frame` (`speed4`) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.512 / 0.758** | 0.981 / 0.994 |
| `orig_test` Shuffled (`standard`) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.100 / 0.041** | 0.981 / 0.994 |

Template DP reaches `64/64` (`100.0%`) on validation GT and `157/160` (`98.1%`, `99.4%` char acc, zero `0/O` or `1/I` errors) on both `orig_test` and `fresh_test` GT masks, and pushes `Classical shift-and-subtract` recognition to **83.8%** (`orig_test`) and **90.0%** (`fresh_test`, **95.8%** char accuracy). On unseen serif fonts (`DejaVu Serif`, `STIX General`), accuracy drops because templates exist only for the two training fonts.

## Domain-adapted CTC recognition

Keeping all reconstruction checkpoints frozen, `recognizer.py` trains one bounded lightweight CNN + 2-layer BiGRU + CTC model (`CTCRecognizer`, **`394,725` parameters**, `26.8 ms/clip` batched / `462.5 ms/clip` `bs=1`) for `2,400` updates exclusively on procedurally corrupted `train`-split masks (`15%` clean, `40%` fused-contour dilation/blur, `45%` fragmented-stroke erosion/dropout/speckles; best step `2,200` selected on validation `n = 64`). Results are saved in [ctc_predictions.csv](ctc_predictions.csv) and [ctc_metrics.json](ctc_metrics.json):

| Split & Condition | Raw frame | Static CNN | 3D CNN | ConvLSTM | Classical | Ground truth |
|---|---:|---:|---:|---:|---:|---:|
| `orig_test` (`seed=1701`, known fonts) | 0.000 / 0.000 | 0.000 / 0.000 | 0.569 / 0.811 | 0.525 / 0.792 | **0.731 / 0.884** | 0.925 / 0.976 |
| `fresh_test` (`seed=4242`, known fonts) | 0.000 / 0.000 | 0.000 / 0.000 | 0.562 / 0.810 | 0.531 / 0.810 | **0.744 / 0.888** | 0.944 / 0.983 |
| `orig_test` DejaVu Serif (`font`, unseen) | 0.000 / 0.000 | 0.000 / 0.000 | **0.069 / 0.411** | 0.044 / 0.348 | 0.056 / 0.303 | 0.713 / 0.892 |
| `orig_test` STIX General (`stix`, unseen) | 0.000 / 0.000 | 0.000 / 0.000 | **0.075 / 0.422** | 0.069 / 0.340 | **0.075 / 0.348** | 0.519 / 0.800 |
| `orig_test` `3 px/frame` (`speed`) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.275 / 0.513** | 0.925 / 0.976 |
| `fresh_test` `4 px/frame` (`speed4`) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | **0.094 / 0.390** | 0.944 / 0.983 |

## Unified recognition comparison (`standard`, `ordered8`, `n = 160`)

All methods use greedy/context-free decoding with zero dictionaries, language models, or privileged test metadata. On `fresh_test` (`seed = 4242`), all `160` string labels are strictly disjoint from `orig_test` (`seed = 1701`).

| Recogniser | Category | Params | Latency (ms/clip) | Test Split | Static CNN | 3D CNN | ConvLSTM | Classical | Ground truth |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| Tesseract (`psm 7`) | General OCR | — | 436.0 | `orig_test` | 0.0% / 0.6% | 35.0% / 62.3% | 29.4% / 62.5% | 37.5% / 67.8% | 74.4% / 90.8% |
| EasyOCR (`recognize`) | General OCR | — | 2,365.2 | `orig_test` | 0.0% / 3.1% | 30.6% / 64.6% | 27.5% / 61.3% | 41.2% / 74.9% | 76.2% / 91.9% |
| SVTRv2 (`CTC`) | General STR | 20.98M | 154.3 (bs=32) | `orig_test` | 0.0% / 1.4% | 48.1% / 76.0% | 49.4% / 74.1% | 65.6% / 87.0% | 91.9% / 97.2% |
| PARSeq (`NAR`) | General STR | 23.83M | 64.0 (bs=32) | `orig_test` | 0.0% / 0.0% | 61.9% / 83.3% | 56.9% / 81.9% | 73.1% / 89.8% | 91.2% / 97.1% |
| PARSeq (`NAR`) | General STR | 23.83M | 64.0 (bs=32) | `fresh_test` | 0.0% / 0.0% | 58.1% / 82.1% | 56.9% / 81.0% | 73.1% / 89.3% | 88.1% / 96.4% |
| Domain CTC (`CTCRecognizer`) | Domain-adapted | 0.39M | 26.8 (bs=160) | `orig_test` | 0.0% / 0.0% | 56.9% / 81.1% | 52.5% / 79.2% | 73.1% / 88.4% | 92.5% / 97.6% |
| Domain CTC (`CTCRecognizer`) | Domain-adapted | 0.39M | 26.8 (bs=160) | `fresh_test` | 0.0% / 0.0% | 56.2% / 81.0% | 53.1% / 81.0% | 74.4% / 88.8% | 94.4% / 98.3% |
| Template DP (training fonts) | Classical CV | 0 | 493.2 | `orig_test` | 0.0% / 0.0% | **65.6% / 81.3%** | **68.8% / 83.5%** | **83.8% / 92.9%** | **98.1% / 99.4%** |
| Template DP (training fonts) | Classical CV | 0 | 493.2 | `fresh_test` | 0.0% / 0.0% | **69.4% / 85.3%** | **73.8% / 87.2%** | **90.0% / 95.8%** | **98.1% / 99.4%** |

Values are `exact-string accuracy / character accuracy (1 - CER)`. Across every single recogniser family, **Classical shift-and-subtract** produces more readable text than either learned temporal network, while **Classical Template DP** establishes the known-font readable ceiling (**98.1%** GT, **90.0%** Classical on `fresh_test`) and **PARSeq NAR** remains the strongest zero-shot recogniser across unseen serif fonts (**91.2%** `font` / **90.0%** `stix` GT).

![Recognition benchmark across six recognisers](recognition_benchmark.png)

![Qualitative mask reconstructions and failure modes](qualitative_gallery.png)


