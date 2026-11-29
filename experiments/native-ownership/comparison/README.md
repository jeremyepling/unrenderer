# Direct reader checkpoint comparison

4 train images from 2 template families. Counts are pooled across images. Registration maximizes coordinate overlap independently per build.

| Checkpoint | Position F1 | Position + ID F1 | Missing | Extras | Correct positions | Correct IDs at position | Own photographed block | Own block + ID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 96x60 baseline, epoch 200 | 23.51% | 15.80% | 1156 | 1206 | 363 | 244 | 29 | 24 |
| Native ownership, epoch 100 | 24.94% | 16.63% | 913 | 2734 | 606 | 404 | 36 | 29 |
| Native ownership, epoch 200 | 29.16% | 24.16% | 703 | 3261 | 816 | 676 | 65 | 53 |

The two examples use predetermined manifest positions. The colored map paints visible reference blocks by their outcome. Extras are counted in the table. A blue hit means the winning image sample did not identify that photographed block.

![repeated-arcade-03-v0-p0-near-frontal-morning](repeated-arcade-03-v0-p0-near-frontal-morning.png)
![gable-eaves-12-v1-p1-left-afternoon](gable-eaves-12-v1-p1-left-afternoon.png)

[Per-image metrics and artifact hashes](scores.json)
