# Direct reader checkpoint comparison

16 validation images from 8 template families. Counts are pooled across images. Registration maximizes coordinate overlap independently per build.

| Checkpoint | Position F1 | Position + ID F1 | Missing | Extras | Correct positions | Correct IDs at position | Own photographed block | Own block + ID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reader.pt | 20.02% | 0.00% | 2613 | 16528 | 2395 | 0 | 65 | 0 |
| reader.pt | 22.50% | 0.00% | 3933 | 3474 | 1075 | 0 | 21 | 0 |

The two examples use predetermined manifest positions. The colored map paints visible reference blocks by their outcome. Extras are counted in the table. A blue hit means the winning image sample did not identify that photographed block.

![split-doorway-03-v0-p0-near-frontal-afternoon](split-doorway-03-v0-p0-near-frontal-afternoon.png)
![cross-gable-12-v1-p1-left-afternoon](cross-gable-12-v1-p1-left-afternoon.png)

[Per-image metrics and artifact hashes](scores.json)
