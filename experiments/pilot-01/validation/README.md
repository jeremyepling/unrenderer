# Direct reader checkpoint comparison

16 validation images from 8 template families. Counts are pooled across images. Registration maximizes coordinate overlap independently per build.

| Checkpoint | Position F1 | Position + ID F1 | Missing | Extras | Correct positions | Correct IDs at position | Own photographed block | Own block + ID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reader.epoch-1.pt | 0.00% | 0.00% | 5008 | 0 | 0 | 0 | 0 | 0 |
| reader.epoch-10.pt | 19.51% | 0.71% | 4236 | 2134 | 772 | 28 | 51 | 0 |
| reader.pt | 19.52% | 0.47% | 4215 | 2326 | 793 | 19 | 29 | 3 |

The two examples use predetermined manifest positions. The colored map paints visible reference blocks by their outcome. Extras are counted in the table. A blue hit means the winning image sample did not identify that photographed block.

![split-doorway-03-v0-p0-near-frontal-afternoon](split-doorway-03-v0-p0-near-frontal-afternoon.png)
![cross-gable-12-v1-p1-left-afternoon](cross-gable-12-v1-p1-left-afternoon.png)

[Per-image metrics and artifact hashes](scores.json)
