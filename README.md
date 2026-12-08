# Motion-defined text

Can a small network reconstruct a word when the letters exist only in the motion of random dots? This experiment compares a single-frame CNN, a 3D CNN, a CNN with a ConvLSTM, and a deterministic shift-and-subtract decoder. The learned models start from random weights and receive binary video frames directly.

![Eight frames of the first held-out clip, shown in a loop](results/motion.gif)

[Watch the 12-second reveal](results/motion-text.mp4) · [Compare the measured results](results/REPORT.md) · [Inspect individual frames](results/stimulus-check.png)

## Reproduce the run

Use Python 3.12, the packages below, and an FFmpeg executable with libx264 on PATH for MP4 export. The included checkpoints also work on CPU. From the repository directory, run the following commands in an activated virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python train.py --out runs/reproduction
python evaluate.py --out runs/reproduction --samples 160
python demo.py --out runs/reproduction
```

To evaluate the supplied weights directly, use `python evaluate.py`. To rerender the demo, use `python demo.py` (optionally supply `--ffmpeg /path/to/ffmpeg`). Training selects CUDA with mixed precision when available and float32 on CPU. Different hardware or library builds can change the fitted weights.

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

This run tests one training seed, stationary glyph masks, two training fonts, binary dots and a small family of integer translations. Its frame-count curves use the same eight-frame training regime at every prefix length. OCR accuracy, compression robustness, arbitrary velocities and transfer to natural video remain open. The first held-out example supplies the demonstration independently of its score.

SpookyBench studies video-language understanding. Tangemann and colleagues study zero-shot transfer to dots. Ghost Font and its existing decoder explicitly discuss recovery by motion analysis. This experiment asks how much a small network can learn **with direct mask supervision on dots**. [Sources, methods, limitations and proposed directions](REFERENCES.md)
