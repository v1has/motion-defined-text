# Motion-defined text

Can a small network reconstruct a word when the letters exist only in the motion of random dots? This experiment compares a single-frame CNN, a 3D CNN, a CNN with a ConvLSTM, and a deterministic shift-and-subtract decoder. The learned models start from random weights and receive binary video frames directly.

![Eight frames of the first held-out clip, shown in a loop](results/motion.gif)

[Watch the 48-second showcase (silent)](animation/motion-defined-text.mp4) · [12-second reveal](results/motion-text.mp4) · [Compare the measured results](results/REPORT.md) · [Inspect individual frames](results/stimulus-check.png)

## What happened

The **11,324-parameter ConvLSTM recovered unseen text directly from eight raw frames**. A slightly smaller 3D CNN scored higher. The table shows mean foreground mask IoU on 160 paired clips per condition.

| Decoder | New strings | New dot placements | STIX font | Faster motion, 4 px/frame |
|---|---:|---:|---:|---:|
| Static CNN | 0.262 | 0.263 | 0.207 | 0.262 |
| 3D CNN | **0.767** | **0.767** | **0.655** | 0.174 |
| CNN + ConvLSTM | 0.752 | 0.748 | 0.636 | 0.168 |
| Shift + subtract | 0.756 | 0.757 | 0.613 | **0.482** |

**How soon does a mask emerge?** With two frames, the classical decoder already reached 0.635 IoU. The 3D CNN first crossed 0.60 at three frames (0.620), and the ConvLSTM at five (0.661). These are prefix measurements with the eight-frame checkpoints. Shuffling all eight frames dropped the 3D CNN to 0.197 and the ConvLSTM to 0.201.

**Could one still reveal the text?** The single-frame CNN scored 0.262 both with the matching frame and with a frame taken from another clip. The paired difference had a 95% bootstrap interval of −0.0008 to +0.0008. A fixed mask built from average training-set placement scored 0.279. These controls account for the static model's apparent success.

**Where did learning help?** Both learned temporal models scored higher than shift-and-subtract on each held-out font. At three and four horizontal pixels per frame, both fell behind the classical decoder, whose displacement search covers those speeds. Accuracy on fresh dot placements stayed close to the original scores. The models learned a motion cue that transfers across text appearance more readily than across displacement.

![Mask IoU generalization and frame-count curves](results/generalization_and_prefixes.png)

## Can OCR read the reconstructed masks?

Achieving ~0.76 mask IoU does **not** guarantee high exact-string OCR, and recognition accuracy depends strongly on the recogniser family. Evaluating six recognisers without dictionaries, language models, or test metadata across `n = 160` held-out clips (`seed = 1701`) and an untouched disjoint test set (`seed = 4242`, `n = 160`) separates general-purpose OCR/STR from font-aware classical template matching and domain-adapted CTC recognition:

| Source | Mean IoU | EasyOCR (General) | PARSeq NAR (General) | Domain CTC (0.39M) | Template DP (0 params, known fonts) |
|---|---:|---:|---:|---:|---:|
| Static CNN | 0.262 | 0.0% / 3.1% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| 3D CNN | **0.767** | 30.6% / 64.6% | 61.9% / 83.3% | 56.9% / 81.1% | **65.6% / 81.3%** (`69.4%` fresh) |
| CNN + ConvLSTM | 0.752 | 27.5% / 61.3% | 56.9% / 81.9% | 52.5% / 79.2% | **68.8% / 83.5%** (`73.8%` fresh) |
| Shift + subtract | 0.756 | **41.2% / 74.9%** | **73.1% / 89.8%** | **73.1% / 88.4%** | **83.8% / 92.9%** (**`90.0%`** fresh) |
| Ground-truth masks | 1.000 | 76.2% / 91.9% | 91.2% / 97.1% | 92.5% / 97.6% (`94.4%` fresh) | **98.1% / 99.4%** |

Values are `exact-string accuracy / character accuracy (1 - CER)` on `orig_test` (`seed = 1701`). Key conclusions:
1. **Why general OCR missed ~24% of ground truth:** An exhaustive glyph audit (`0` identical pairs across `40,320` comparisons) shows `DejaVuSansMono-Bold` `0/O` differs by only `2–6` native pixels at sizes `14–20`, which resizing blurs. Font-aware **Template DP** resolves those cleanly (**98.1%** GT).
2. **IoU vs readability reversal:** Despite slightly lower mask IoU (`0.756` vs `0.767`), **Shift + subtract** consistently achieves the highest OCR accuracy across all six recognisers (**90.0%** exact / **95.8%** char acc on `fresh_test` via Template DP) because CNN upsampling fuses narrow strokes while Shift + subtract keeps boundaries sharper.
3. **Generalisation tradeoff:** Domain-adapted `CTCRecognizer` (`394,725` params, trained solely on procedurally degraded train masks) beats PARSeq on in-domain ground truth (`94.4%` vs `88.1%` on `fresh_test`), while general-purpose **PARSeq NAR** retains strong zero-shot accuracy on unseen serif fonts (`91.2%` / `90.0%` GT).

![Recognition benchmark across six recognisers](results/recognition_benchmark.png)

![Qualitative mask reconstructions and failure modes](results/qualitative_gallery.png)

[Glyph audit](audit_glyphs.py) · [OCR eval](evaluate_ocr.py) · [PARSeq & SVTRv2 eval](evaluate_str.py) · [Template DP](template_ocr.py) · [Domain CTC](recognizer.py) · [Plot figures](plot_figures.py) · [Full report](results/REPORT.md#ocr-evaluation)

## Reproduce the run

Use Python 3.12, the packages below, and an FFmpeg executable with libx264 on PATH for MP4 export. The included checkpoints also work on CPU. From the repository directory, run the following commands in an activated virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python train.py --out runs/reproduction
python evaluate.py --out runs/reproduction --samples 160
python audit_glyphs.py
python evaluate_ocr.py --out runs/reproduction --samples 160
python evaluate_str.py --out runs/reproduction --samples 160
python template_ocr.py --out runs/reproduction --samples 160
python recognizer.py --out runs/reproduction --samples 160
python plot_figures.py
python demo.py --out runs/reproduction
python animation/render.py
```

To evaluate the supplied weights directly, use `python evaluate.py` and `python evaluate_ocr.py` (requires Tesseract 5.x + EasyOCR). To rerender figures, the demo, or the showcase animation from saved results, run `python plot_figures.py`, `python demo.py`, or `python animation/render.py` (optionally supply `--ffmpeg /path/to/ffmpeg`). Training selects CUDA with mixed precision when available and float32 on CPU. Different hardware or library builds can change the fitted weights.

## Repository layout

| Component | Purpose |
|---|---|
| `stimulus.py`, `test_experiment.py` | Deterministic random-dot text generator (`SHA-256` split partition) and 5 integrity checks |
| `models.py`, `classical.py`, `train.py` | Static CNN (`11,908`), 3D CNN (`11,144`), ConvLSTM (`11,324`), and classical shift-and-subtract baseline |
| `evaluate.py`, `audit_glyphs.py` | Paired mask reconstruction evaluation and 40,320-pair glyph distinguishability audit |
| `evaluate_ocr.py`, `evaluate_str.py` | General-purpose OCR (`Tesseract`, `EasyOCR`) and scene text recognition (`PARSeq`, `SVTRv2`) |
| `template_ocr.py`, `recognizer.py` | Training-font 1D Template DP recogniser (`0` learned params) and domain-adapted `CTCRecognizer` (`394,725` params) |
| `plot_figures.py`, `demo.py` | Reproducible figure generation and 12-second reveal / poster asset scripts |
| `animation/` | [Showcase renderer](animation/render.py), [8-scene storyboard](animation/scenes.py), bundled OFL fonts, and silent MP4 export |
| `results/` | Saved `.pt` weights, `.json` / `.csv` metrics, diagnostic figures, and [REPORT.md](results/REPORT.md) |

## Stimulus and controls

Each indexed sample supplies an eight-frame, 80 × 32 clip, a binary text mask and the label, font, dot size, density and velocity. A SHA-256 partition assigns every possible two- to four-character uppercase alphanumeric string to exactly one split. Separate pseudorandom streams control layout, motion style and particle placement. Labels are kept for inspection. Models predict masks, and the reported metrics measure pixel reconstruction.

```python
from stimulus import sample

frames, mask, metadata = sample(0, split="test", seed=1701)
print(frames.shape, mask.shape, metadata["label"])  # (8, 32, 80) (32, 80) 2P8N
```

Foreground and background are independent, identically distributed Bernoulli fields translated behind a fixed mask. At any time, each output centre selects a distinct independent input draw with the same probability. A single frame therefore has the same distribution for every mask at a fixed style. Larger particles are painted with a common 2 × 2 footprint **after** combining the centres. This preserves the single-frame property even across glyph boundaries. Oversized fields supply off-screen dots throughout the clip without wrapping or respawning. Occlusion at the glyph boundary supplies a genuine temporal cue.

The ink coverage target varies from 20–46%. Text moves right by one or two pixels per frame. In 30% of clips it also moves up or down by one pixel. The background moves oppositely. The speed holdouts increase the horizontal component to three and four pixels per frame. Training uses the bold DejaVu Sans and Sans Mono faces bundled with Matplotlib. The font holdouts use DejaVu Serif Bold and STIX General Bold. Font substitution can change glyph widths and fitted placement.

[Inspect the generator](stimulus.py) · [See the four stimulus and model checks](test_experiment.py)

## Training and scoring

All three networks see the same 4,800 generated training clips in the same order, in batches of eight with 600 AdamW updates at a learning rate of 0.003. The static network receives the first frame only. The 3D CNN aggregates three-frame features over time. The ConvLSTM encodes each frame, updates a spatial hidden state and decodes its final state. Each model has a lightweight subpixel upsampling head. Training minimizes binary cross-entropy plus soft Dice loss.

Every 100 updates, 64 fixed validation clips determine the best checkpoint and probability threshold by mean foreground intersection over union (IoU). The test set is used only after selection. The deterministic baseline estimates dominant translation by minimizing adjacent-frame disagreement over a common valid region. It compares the local residual for that shift and its opposite, averages along time and smooths spatially. It receives neither displacement metadata nor masks.

The main test uses 160 held-out clips. Paired rerenders isolate dot seed, font and speed. Prefixes from one to eight frames measure how quickly the eight-frame models acquire usable evidence. A frozen clip retains one still, a shuffled clip retains all frames, and an unrelated clip tests agreement due to mask placement alone. A fixed position-only baseline uses up to 512 training masks and a validation-selected threshold. Mean IoU gives every clip equal weight. Dice, per-clip measurements and bootstrap intervals are also included.

[Training configuration](results/config.json) · [Training curves](results/curves.png) · [Per-clip measurements](results/clips.csv) · [Machine-readable results](results/metrics.json)

## Scope

This run tests one training seed, stationary glyph masks, two training fonts, binary dots and a small family of integer translations. Its frame-count curves use the same eight-frame training regime at every prefix length. Compression robustness, arbitrary velocities and transfer to natural video remain open. The first held-out example supplies the 12-second reveal independently of its score, while the 48-second LinkedIn animation uses held-out clip 48 (`HJY`).

SpookyBench studies video-language understanding. Tangemann and colleagues study zero-shot transfer to dots. Ghost Font and its existing decoder explicitly discuss recovery by motion analysis. This experiment asks how much a small network can learn **with direct mask supervision on dots**. [Sources, methods, limitations and proposed directions](REFERENCES.md)
