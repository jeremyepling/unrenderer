# One offset per image from pooled depth features

The pooled-feature calibrator improved photographed placement on both camera-relative holdouts when each build could receive one integer translation. It recovered 70 more photographed owners on the primary fold and 139 on the secondary fold at equal output counts. With the original affine translation fixed, it gained seven on primary and lost 82 on secondary. Keep the frozen affine comparator for fixed-coordinate placement.

The unchanged ridge lost exact photographed IDs at equal output counts on the subsequent Front 100 transfer. [Front 100 results](FRONT100_TRANSFER.md)

The calibrator predicts one metric forward-depth offset per image. Its nine inputs are the camera-minus-affine foreground median, affine foreground median and interquartile range, fraction at the far affine limit, inner 10–90% height and width of predicted foreground, and three whitened components of the foreground-area-weighted V2 encoder embedding. The target is the median across photographed owners of truth minus the owner's median affine depth. Fit the scaler, PCA, ridge regression and 5th-to-95th-percentile offset bounds on the 48 camera-relative training images from 24 families. The standardized ridge penalty is 0.25. A constant control uses the same training target mean, −0.408 blocks. Camera pose, rays, material logits, confidence, foreground and decoding are shared.

In six fixed family-grouped training-only folds, all fitted transformations were rebuilt within each fold. Mean absolute error for the median offset target was 2.393 blocks for ridge, 2.658 for no correction, 2.700 for the training constant, and 2.769 for the historical one-feature fit. The choices were frozen before held-out scoring.

| Fold and arm | Median depth error, blocks | Nearby order | Ordinary placement / typed F1 | Ordinary photographed own / own + ID | Extras |
|---|---:|---:|---:|---:|---:|
| Primary · Camera depth | 3.453 | 53.40% | 23.15% / 2.80% | 137 / 33 | 7,614 |
| Primary · Affine | 2.712 | 73.28% | 26.56% / 3.87% | 257 / 35 | 9,207 |
| Primary · Training constant | 2.700 | 73.28% | 27.26% / 4.41% | 183 / 32 | 8,934 |
| Primary · Historical one feature | 2.640 | 73.28% | 27.06% / 4.14% | 200 / 31 | 9,097 |
| Primary · V2 residual median | 2.598 | 73.28% | 27.37% / 4.43% | 232 / 56 | 9,191 |
| Primary · Pooled-feature ridge | 2.529 | 73.28% | 27.99% / 4.39% | 328 / 42 | 8,811 |
| Secondary · Camera depth | 4.871 | 54.61% | 22.06% / 2.31% | 222 / 28 | 7,576 |
| Secondary · Affine | 3.558 | 70.07% | 26.82% / 4.32% | 264 / 52 | 8,454 |
| Secondary · Training constant | 3.649 | 70.07% | 26.93% / 3.99% | 268 / 36 | 8,163 |
| Secondary · Historical one feature | 3.616 | 70.07% | 27.17% / 4.09% | 245 / 32 | 8,479 |
| Secondary · V2 residual median | 2.318 | 70.07% | 27.18% / 4.52% | 296 / 54 | 8,777 |
| Secondary · Pooled-feature ridge | 2.192 | 70.07% | 28.54% / 4.65% | 412 / 76 | 8,448 |

| Fold and arm | Equal-output own / own + ID | Extras | Equal-output own / own + ID, affine shift | Extras |
|---|---:|---:|---:|---:|
| Primary · Affine | 228 / 32 | 6,930 | 228 / 32 | 6,930 |
| Primary · Training constant | 164 / 26 | 6,863 | 215 / 35 | 6,911 |
| Primary · Historical one feature | 182 / 25 | 6,916 | 225 / 30 | 6,960 |
| Primary · V2 residual median | 215 / 54 | 6,862 | 211 / 41 | 7,152 |
| Primary · Pooled-feature ridge | 298 / 40 | 6,834 | 235 / 43 | 7,047 |
| Secondary · Affine | 234 / 47 | 6,975 | 234 / 47 | 6,975 |
| Secondary · Training constant | 244 / 35 | 6,979 | 218 / 41 | 6,976 |
| Secondary · Historical one feature | 215 / 27 | 6,951 | 211 / 32 | 6,964 |
| Secondary · V2 residual median | 263 / 51 | 6,907 | 158 / 29 | 7,271 |
| Secondary · Pooled-feature ridge | 373 / 73 | 6,878 | 152 / 37 | 7,276 |

The two 16-view holdouts cover eight families each. The equal-output budget includes camera depth and all five arms shown. Ridge improves own-position counts in five families per fold with each arm's translation, and exact photographed IDs improve by eight on primary and 26 on secondary. With affine registration fixed, the ridge arm adds 117 and 301 extras. Its secondary photographed own-position loss begins before winner selection, where the number of owners with any exact coordinate candidate falls from 664 to 488.

Depth metrics use 4,305 primary and 5,218 secondary owners on identical predicted foreground. Nearby order compares owners whose true forward center depths differ by 0.5–1 block. Every ridge correction retained the affine patch order and ties. The run reproduced 64 archived camera and affine scores and all 32 historical one-feature and 32 V2-median build fingerprints. Fresh encoder and depth inference on a standalone copy of the first primary RGB produced the exact scored 827-block ridge build. The main run took 99 seconds on CPU. [Fitting diagnostics, per-frame scores, translations, and hashes](pooled-features.json)

## Reproduce

Use the frozen V2 feature cache from the [two-fold spatial feature probe](../hour-performance/DEPTH_FEATURES.md#reproduce).

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$data = 'D:/MinecraftDatasets/visible-block-training-v1'
$legacy = 'C:/code/minecraft/minecraft-image-reconstruction'
$torch = "$legacy/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe"
$prior = '../camera-relative/runs/camera-pilot'
$features = '../hour-performance/runs/hour-performance/frozen-depth-features'
$out = 'runs/image-depth-calibration-replay'
& $torch -m evaluation.image_depth_calibration fit-score --root $data --train datasets/camera-relative/train.json --primary datasets/camera-relative/development.json --secondary datasets/camera-relative/secondary.json --features $features --camera-run $prior --historical experiments/pretrained-depth-prior/depth-global-shift.json --v2-median experiments/hour-performance/depth-residual.json --out $out
```
