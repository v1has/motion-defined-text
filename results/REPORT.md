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
