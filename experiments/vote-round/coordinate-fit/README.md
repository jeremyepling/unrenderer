# Direct reader checkpoint comparison

4 train images from 2 template families. Counts are pooled across images. Registration maximizes coordinate overlap independently per build.

| Checkpoint | Position F1 | Position + ID F1 | Missing | Extras | Correct positions | Correct IDs at position | Own photographed block | Own block + ID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reader.pt | 29.16% | 24.16% | 703 | 3261 | 816 | 676 | 65 | 53 |
| reader.epoch-100.pt | 27.74% | 21.02% | 1201 | 456 | 318 | 241 | 23 | 22 |
| reader.pt | 39.65% | 34.74% | 978 | 669 | 541 | 474 | 119 | 115 |

The two examples use predetermined manifest positions. The colored map paints visible reference blocks by their outcome. Extras are counted in the table. A blue hit means the winning image sample did not identify that photographed block.

![repeated-arcade-03-v0-p0-near-frontal-morning](repeated-arcade-03-v0-p0-near-frontal-morning.png)
![gable-eaves-12-v1-p1-left-afternoon](gable-eaves-12-v1-p1-left-afternoon.png)

[Per-image metrics and artifact hashes](scores.json)
