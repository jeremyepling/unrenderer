# Image-wide depth offset headroom

**Decision. Keep frozen affine depth as the source comparator.** At equal output counts with no per-image increase in extras, a reference placement chooser raises exact photographed matches from 31 to 115 on primary and from 46 to 122 on secondary. These gains apply to a fresh reconstruction with a new whole-build translation. Applying the same choices at the original affine translation drops exact matches to 26 and nine. A chooser optimized specifically for that fixed translation reaches 48 and 49. A bounded source-only placement ranking trial has room to improve fresh builds. The results offer little reason to fit another depth-error-only head or to reuse the ordinary choices in a registered build.

## Matched comparison

Use frozen V1 affine forward depth, the RGB reader's center rays and upright pose, and the original foreground, material logits and confidence. The thirteen source-generated candidates add one constant depth offset before world projection and anchored integer placement. The bank contains zero, ±0.5, ±1, ±2, ±3, ±4 and the prior fitting range endpoints of −4.783 and +5.781 blocks. The positive-depth floor can tighten the negative offset for a given image. The vote anchor and collision consumer remain unchanged. Both the zero-offset affine builds and the previously scored true-median builds replay their archived hashes on all 32 images.

Candidate generation uses RGB-derived evidence only. The reference selector maximizes the number of correctly placed and named photographed owners, then correctly placed photographed owners, then typed coordinate hits and coordinate hits. Ties favor fewer extras and proximity to zero. Each row that caps extras includes the incumbent and disallows any per-image increase. The equal-count budget uses each frame's lowest output count across the bank and the reference arms. It retains the source-ranked prefix by vote count, material confidence and coordinate. Those budgets keep 8,127 of 11,316 primary and 7,811 of 10,615 secondary unfiltered affine outputs. Ordinary scoring uses each unfiltered candidate's best whole-build translation and retains it after filtering. Fixed scoring always uses the original unfiltered affine translation.

| Fold and choice at equal outputs | Ordinary correct / missed / extras | Ordinary own / own + ID | Fixed correct / missed / extras | Fixed own / own + ID |
| --- | ---: | ---: | ---: | ---: |
| Primary affine | 1,827 / 2,738 / 6,300 | 221 / 31 | 1,827 / 2,738 / 6,300 | 221 / 31 |
| Primary bounded true median | 1,970 / 2,595 / 6,157 | 385 / 83 | 1,415 / 3,150 / 6,712 | 105 / 12 |
| Primary best grid depth MAE | 1,977 / 2,588 / 6,150 | 379 / 77 | 1,399 / 3,166 / 6,728 | 97 / 13 |
| Primary best ordinary ID, no extra increase | 1,995 / 2,570 / 6,132 | 365 / 115 | 1,527 / 3,038 / 6,600 | 130 / 26 |
| Primary best fixed ID, no extra increase | 1,915 / 2,650 / 6,212 | 225 / 37 | 1,889 / 2,676 / 6,238 | 266 / 48 |
| Secondary affine | 1,863 / 3,635 / 5,948 | 232 / 46 | 1,863 / 3,635 / 5,948 | 232 / 46 |
| Secondary bounded true median | 1,971 / 3,527 / 5,840 | 309 / 65 | 1,460 / 4,038 / 6,351 | 114 / 10 |
| Secondary best grid depth MAE | 1,976 / 3,522 / 5,835 | 313 / 56 | 1,462 / 4,036 / 6,349 | 123 / 9 |
| Secondary best ordinary ID, no extra increase | 2,041 / 3,457 / 5,770 | 433 / 122 | 1,266 / 4,232 / 6,545 | 93 / 9 |
| Secondary best fixed ID, no extra increase | 1,905 / 3,593 / 5,906 | 271 / 69 | 1,901 / 3,597 / 5,910 | 244 / 49 |

The no-extra ordinary choice lifts placement and typed coordinate F1 from 28.79% and 4.33% to 31.44% and 5.72% on primary, and from 28.00% and 4.67% to 30.67% and 5.47% on secondary. It gains 100 exact photographed owners and loses 16 on primary, and gains 91 and loses 15 on secondary. The net typed-owner gain occurs in eight of eight primary families and seven of eight secondary families. The fixed no-extra choice gains 25 and loses eight on primary and gains five and loses two on secondary, with net gains in four and two families respectively. The unfiltered ordinary no-extra choice also improves exact photographed IDs from 35 to 81 and from 52 to 102, while dropping 15 and 112 correct coordinates. The count match answers a different tradeoff from the unfiltered extras constraint. [Candidate curve and per-frame scores](offset-headroom.json)

## Calibration target and other geometry

The earlier oracle chose the bounded median signed depth error. This replay also lets labels select the grid point that minimizes mean absolute center-depth error over photographed owners. The best grid depth choice cuts mean per-image owner MAE from 3.285 to 1.504 blocks on primary and from 4.026 to 1.850 on secondary. The equal-count ordinary placement chooser has worse depth MAE of 2.292 and 2.834 blocks yet recovers 38 and 66 more exact photographed IDs than the best-depth grid choice. Their exact offset choices agree on four and two of 16 views. For the fixed placement chooser the agreements fall to zero and one. The bounded continuous median is a useful reference for ordinary placement, especially on the primary fold. It leaves substantial placement headroom and regresses the fixed-alignment case on both folds. The best common-count uniform offset in this bank is +2 blocks on both folds, selected after scoring. It adds 23 and 29 exact photographed IDs but increases extras by 95 and seven. [Earlier median-depth replay](../pretrained-depth-prior/depth-global-shift.json)

| Fold and reference substitution at equal outputs | Ordinary own / own + ID | Ordinary extras | Fixed own / own + ID | Fixed extras |
| --- | ---: | ---: | ---: | ---: |
| Primary true pose | 335 / 57 | 6,042 | 127 / 15 | 6,809 |
| Primary exact center ray | 244 / 64 | 6,248 | 329 / 56 | 6,424 |
| Primary true pose and ray | 436 / 61 | 5,976 | 251 / 23 | 6,827 |
| Primary true pose, ray and median | 1,092 / 172 | 5,569 | 197 / 35 | 6,906 |
| Secondary true pose | 332 / 59 | 5,827 | 244 / 26 | 6,255 |
| Secondary exact center ray | 368 / 62 | 5,822 | 211 / 42 | 6,284 |
| Secondary true pose and ray | 556 / 116 | 5,602 | 141 / 23 | 6,375 |
| Secondary true pose, ray and median | 1,032 / 222 | 5,333 | 150 / 17 | 6,528 |

Only the exact-ray arms use first-hit owner rays on true foreground. They keep the original rays for false foreground. The exact pose and ray substitutions confirm that calibration still matters after those errors are removed. The combined reference result depends on alignment and is not a prediction or a sum of independently recoverable gains. Any next ranking test should score the same candidates at a common output count, keep zero as an option, and require family-level gains in exact photographed IDs and positions. The bank is evaluated on reused development scenes. It does not establish which source evidence can select beneficial offsets on new scenes.

## Reproduce

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
& $torch -m evaluation.depth_offset_headroom --self-test
& $torch -m evaluation.depth_offset_headroom --root D:/MinecraftDatasets/visible-block-training-v1 --camera-run ../camera-relative/runs/camera-pilot --out runs/depth-offset-headroom/replay.json
```

The first primary frame took 2.20 seconds and the complete two-fold CPU replay took 61.91 seconds. The registration test compares the vectorized mode against the ordinary scorer with the same translation tie-break. Candidate scores include all 16 images on both development folds. No new fitting, GPU work, sealed data or Minecraft launch was used.
