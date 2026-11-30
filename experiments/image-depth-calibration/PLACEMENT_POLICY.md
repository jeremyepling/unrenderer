# Placement-target offset policy

**Decision. Retire this placement-target policy.** It lowers extras and increases coordinate hits on both development folds, while losing correctly placed and named photographed owners on both. It also loses 46 exact photographed matches in training-family cross-validation. The same bank has substantial reference headroom and the depth-target ridge recovers more of it. Keep affine as the fixed-coordinate comparator and use the existing prospective test to assess the continuous depth-target calibrator. [Scores and per-family outcomes](placement-policy.json)

## Method

Fit only on the 48 frozen camera-relative training images from 24 families. The 13 scalar offsets and common per-image output counts match the [reference replay](OFFSET_HEADROOM.md). The budget is the minimum output count across the scalar bank and the five median, pose and ray reference builds. Every candidate is graded with the same source vote-count ranking and with the same inference checkpoint and material evidence. Each family contributes two equally weighted fitting rows.

For each training image and bank candidate, use its exact photographed ID gain over affine after ordinary alignment and equal-output filtering. If it adds extras, assign at most minus one ID. Normalize the gain by the number of visible reference owners. The fitted policy predicts one gain per scalar with the [same nine source features](POOLED_FEATURES.md) and a fixed mean-loss ridge penalty of 2.0. It requires a predicted gain above one correctly placed and named owner per 1,000 visible owners. Otherwise it keeps zero. The constant control uses training mean gains and the same threshold. The depth-target control takes the same image feature representation, fits the previously used median-depth-error ridge and rounds its prediction to the nearest available bank offset.

Six training-only cross-validation folds keep whole families together. Both model fits, the feature scaling and encoder PCA are rebuilt inside each fold. No parameter changes follow the cross-validation or development scores. The final choices for both development folds are saved before the candidate outcome receipt opens. Each method's choices are evaluated unchanged under both registration policies, with and without equal-output filtering. The reference-only row chooses by equal-count ordinary placement with no per-image extras increase, then reuses those choices under the fixed alignment.

| Split and arm at equal outputs | Ordinary correct / missed / extras | Ordinary photographed own / own + ID | Fixed photographed own / own + ID | Fixed extras |
| --- | ---: | ---: | ---: | ---: |
| Training-family CV · Affine | 6,823 / 9,321 / 17,028 | 829 / 258 | 829 / 258 | 17,028 |
| Training-family CV · Constant | 6,924 / 9,220 / 16,927 | 769 / 210 | 735 / 220 | 17,339 |
| Training-family CV · Snapped depth target | 7,019 / 9,125 / 16,832 | 790 / 229 | 483 / 189 | 18,110 |
| Training-family CV · Placement target | 6,918 / 9,226 / 16,933 | 787 / 212 | 653 / 188 | 17,518 |
| Training-family CV · Reference chooser | 7,512 / 8,632 / 16,339 | 1,424 / 500 | 829 / 312 | 17,744 |
| Primary · Affine and constant | 1,827 / 2,738 / 6,300 | 221 / 31 | 221 / 31 | 6,300 |
| Primary · Snapped depth target | 1,880 / 2,685 / 6,247 | 254 / 40 | 220 / 42 | 6,438 |
| Primary · Placement target | 1,886 / 2,679 / 6,241 | 218 / 30 | 239 / 37 | 6,300 |
| Primary · Reference chooser | 1,995 / 2,570 / 6,132 | 365 / 115 | 130 / 26 | 6,600 |
| Secondary · Affine and constant | 1,863 / 3,635 / 5,948 | 232 / 46 | 232 / 46 | 5,948 |
| Secondary · Snapped depth target | 1,970 / 3,528 / 5,841 | 328 / 71 | 156 / 36 | 6,261 |
| Secondary · Placement target | 1,890 / 3,608 / 5,921 | 215 / 45 | 208 / 48 | 6,008 |
| Secondary · Reference chooser | 2,041 / 3,457 / 5,770 | 433 / 122 | 93 / 9 | 6,545 |

The final placement model applies a nonzero offset on seven views per fold. It loses one exact photographed match in each fold with ordinary registration. It improves no primary families on that metric and splits secondary gains and losses across three families each. Ordinary placement F1 rises from 28.79% to 29.72% on primary and from 28.00% to 28.40% on secondary. The fixed-affine translation shows six more correctly placed and named owners on primary and two more on secondary. Secondary also loses 24 correctly placed photographed owners and adds 60 extras at that alignment. Unfiltered ordinary results lose three exact photographed matches on each fold. The training constant keeps zero on all 32 views after fitting the full 48 training cases.

This experiment compares two small policies with shared source features. The direct policy estimates 13 utilities with stronger shrinkage. The depth-target policy estimates one scalar and snaps it to the bank. The outcome applies to the specified placement utility and fitted model. It leaves richer source observations and other ranking objectives unmeasured.

## Reproduce

Use the frozen feature cache from the [pooled-feature calibration](POOLED_FEATURES.md#reproduce) and the private score receipt from the [oracle replay](OFFSET_HEADROOM.md#reproduce).

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
& $torch -m evaluation.depth_offset_placement_policy --self-test
& $torch -m evaluation.depth_offset_placement_policy --root D:/MinecraftDatasets/visible-block-training-v1 --camera-run ../camera-relative/runs/camera-pilot --features ../hour-performance/runs/hour-performance/frozen-depth-features --oracle runs/depth-offset-headroom/full.json --out runs/depth-offset-placement-policy-check
```

The first run took about 105 seconds on one CPU thread. Its private outputs include the fitted transforms and coefficients, frozen source choices, and score receipt. Repeating the run produced byte-identical fitted coefficients and frozen source choices, with identical scores across all 80 images. No GPU, sealed images or Minecraft launch was used.
