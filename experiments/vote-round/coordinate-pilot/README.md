# Direct reader checkpoint comparison

16 validation images from 8 template families. Counts are pooled across images. Registration maximizes coordinate overlap independently per build.

| Checkpoint | Position F1 | Position + ID F1 | Missing | Extras | Correct positions | Correct IDs at position | Own photographed block | Own block + ID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| regression.pt | 22.36% | 0.64% | 3755 | 4947 | 1253 | 36 | 35 | 0 |
| classification.pt | 17.62% | 0.34% | 4233 | 3016 | 775 | 15 | 11 | 0 |

The two examples use predetermined manifest positions. The colored map paints visible reference blocks by their outcome. Extras are counted in the table. A blue hit means the winning image sample did not identify that photographed block.

![split-doorway-03-v0-p0-near-frontal-afternoon](split-doorway-03-v0-p0-near-frontal-afternoon.png)
![cross-gable-12-v1-p1-left-afternoon](cross-gable-12-v1-p1-left-afternoon.png)

[Per-image metrics and artifact hashes](scores.json)
