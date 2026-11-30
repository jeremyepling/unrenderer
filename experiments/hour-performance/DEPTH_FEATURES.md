# Frozen spatial depth features

The frozen Depth Anything V2 Small encoder improved metric center depth over the matched native RGB features on both held-out folds. Keep the existing affine depth baseline. The fitted residual's placement gains over affine were small at equal outputs and reversed when all builds used the original affine alignment.

Two 449-parameter pointwise heads used the same frozen affine depth as their zero-residual starting point. Both received the same ten camera and foreground channels and sixteen additional spatial features. The RGB arm used the frozen native reader's last 32-channel ReLU. The V2 arm used the final 384-channel encoder residual tensor of the pinned quantized graph, with its class token removed. Its 37 × 59 grid was bilinearly sampled at the native patch centers. Each arm fitted PCA and unit-variance scaling on the same 240 RGB-derived locations per training image. The 11,520 samples per arm and all fitting labels came from the 48-image training cohort. PCA, heads and camera settings stayed fixed for both 16-image holdouts.

The heads used the same zero-output initialization, owner-weighted Smooth L1, 20 epochs, 960 Adam updates, and initialization and shuffle seeds of 17. Owner-weighted fitting loss ended at 2.411 blocks for native RGB and 2.045 for V2. The heads changed only forward depth. The foreground mask, predicted material and confidence, center rays, camera rotation and voxel decoder were shared.

| Fold and arm | Median error, blocks | Near-pair depth order | Ordinary placement / typed F1 | Ordinary own position / own + ID | Ordinary extras |
|---|---:|---:|---:|---:|---:|
| Primary · Camera depth | 3.453 | 53.40% | 23.15% / 2.80% | 137 / 33 | 7,614 |
| Primary · Affine depth | 2.712 | 73.28% | 26.56% / 3.87% | 257 / 35 | 9,207 |
| Primary · Native RGB residual | 2.938 | 66.46% | 24.99% / 3.81% | 286 / 47 | 12,995 |
| Primary · V2 residual | 2.469 | 68.21% | 27.32% / 4.69% | 292 / 56 | 11,156 |
| Secondary · Camera depth | 4.871 | 54.61% | 22.06% / 2.31% | 222 / 28 | 7,576 |
| Secondary · Affine depth | 3.558 | 70.07% | 26.82% / 4.32% | 264 / 52 | 8,454 |
| Secondary · Native RGB residual | 2.982 | 64.35% | 26.11% / 2.43% | 357 / 59 | 12,658 |
| Secondary · V2 residual | 2.304 | 64.12% | 27.66% / 2.86% | 349 / 55 | 11,217 |

Depth error and near-pair order cover the same 4,305 primary and 5,218 secondary photographed owners on common foreground. Near pairs have a 0.5-to-1-block difference in true forward center depth. Ordinary placements give each decoded build one best integer translation. Equal-output scores retain the same per-image count by ranking blocks on vote support, material confidence and coordinate. The shared-shift columns apply the original unfiltered affine build's integer translation to every arm.

| Fold and arm | Equal-output own / own + ID | Extras | Equal-output own / own + ID, affine shift | Extras |
|---|---:|---:|---:|---:|
| Primary · Affine depth | 230 / 32 | 7,078 | 230 / 32 | 7,078 |
| Primary · Native RGB residual | 211 / 39 | 7,212 | 84 / 22 | 8,030 |
| Primary · V2 residual | 235 / 44 | 7,023 | 131 / 23 | 7,501 |
| Secondary · Affine depth | 234 / 47 | 7,140 | 234 / 47 | 7,140 |
| Secondary · Native RGB residual | 274 / 50 | 7,112 | 61 / 3 | 8,149 |
| Secondary · V2 residual | 256 / 44 | 7,106 | 118 / 23 | 7,731 |

With equal output counts and each arm's own alignment, the V2 residual gains five primary and 22 secondary photographed positions over affine. Those gains cover 0.11 and 0.40 percentage points of all photographed owners, and occur across five of eight primary and four of eight secondary families. The primary fold gains 12 exact photographed IDs and the secondary fold loses three. Holding affine's alignment removes 99 and 116 photographed positions and nine and 24 exact IDs compared with affine. Even before selection at that alignment, V2 supplies an exact coordinate candidate for 447 and 443 owners compared with 662 and 664 for affine. Affine also retains better local depth ordering on both folds. [Per-frame counts, translations, build hashes and training provenance](depth-features.json)

The CPU feature extractor cached all 80 images in about 106 seconds. The fit and scoring took about 113 seconds. The original graph, instrumented graph and archived raw depth gave byte-identical scalar depth on one frame per cohort. Replay reproduced all 64 per-frame ordinary scores for the two archived depth controls. Both checks use development data and private runtime outputs.

## Reproduce

```powershell
$data = 'D:/MinecraftDatasets/visible-block-training-v1'
$legacy = 'C:/code/minecraft/minecraft-image-reconstruction'
$runtime = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/runtime'
$prior = 'C:/code/minecraft/unrenderer-worktrees/camera-relative/runs/camera-pilot'
$onnx = 'C:/Users/jerem/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$torch = "$legacy/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe"
$train = 'datasets/camera-relative/train.json'
$primary = 'datasets/camera-relative/development.json'
$secondary = 'datasets/camera-relative/secondary.json'
$out = 'runs/depth-feature-replay'

$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = "$runtime/onnxruntime-1.23.2"
& $onnx -m evaluation.cache_frozen_depth_features --root $data --legacy $legacy --model "$runtime/surface-models/depth-v2-small-uint8.onnx" --snapshot $train --snapshot $primary --snapshot $secondary --threads 4 --out "$out/features"

$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
& $torch -m evaluation.frozen_depth_feature_probe --root $data --train $train --primary $primary --secondary $secondary --features "$out/features" --baseline "$prior/baseline.pt" --challenger "$prior/camera.pt" --calibration "$prior/calibrated-depth.json" --train-cache "$prior/source-depth-train" --primary-cache "$prior/v1-full" --secondary-cache "$prior/source-depth-secondary" --secondary-control "$prior/secondary-depth.json" --out "$out/probe" --epochs 20 --seed 17 --shuffle-seed 17
```
