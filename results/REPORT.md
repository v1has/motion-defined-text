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
