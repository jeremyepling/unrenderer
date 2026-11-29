# Camera-relative pilot and frozen-depth follow-up

The objective is to place each visible photographed block at its exact relative integer coordinate and identify its block ID from one screenshot. The Python runs use the private artifact directories below. The shared source data is read-only.

## Frozen cohorts

Withhold the fourth producer training family in each of eight archetypes. Fit on 48 images from the remaining 24 families. Evaluate on 16 views from seeds 07 and 18 across the withheld families. The previous pilot used different development families and different views. The two new fitted checkpoints have no family overlap with this holdout. Its captures remain in the producer's training split, so it is a new development fold and does not access the sealed data.

- [Fitting manifest](../../datasets/camera-relative/train.json) SHA-256 `e9a61164ddc1024ca535bfb65849b75fe7f6fe95353e6db813e5dfd693986c75`.
- [Development manifest](../../datasets/camera-relative/development.json) SHA-256 `9675952400e72361f7d10cf5732316dcf13dc6f60151903f5413aa78844cc69e`.

## Phase 1. Camera representation and external controls

The baseline predicts relative XYZ directly. The challenger predicts the photographed owner's projected center relative to the native sample ray and the center's camera-forward depth in blocks. Its separate RGB head predicts an upright continuous camera rotation. The geometry comparison holds foreground, material logits and confidence to the regression reader for all three arms. The same finished voxel candidates and registration are reused for each material comparison. Both fits used 40 epochs, 1,920 updates, Adam at 0.003, initialization seed 17 and independent shuffle seed 17. The paired training vocabulary contains 57 IDs.

| Geometry arm | Position F1 | Coordinate hits | Extras | Own position | Own position + learned ID | Own position + atlas ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native regression | 22.60% | 1,493 | 7,153 | 55 | 14 | 9 |
| Camera-relative with RGB-estimated pose | 23.15% | 1,594 | 7,614 | 137 | 33 | 31 |
| Camera-relative with reference pose | 22.19% | 1,526 | 7,662 | 170 | 36 | 41 |

Camera-relative votes improved photographed ownership, while the atlas effects depended on geometry and family. The restricted atlas gained hits in several families but lost 16 on screen-wall with RGB-estimated rotation. The RGB rotation estimate averaged 10.66 degrees error, with two of 16 views within five degrees and none within two. The reference rotation arm is a diagnostic. Both camera arms used the same predicted center and depth votes and train-fixed intrinsics.

The reference substitutions retain learned foreground and original background errors. At reference pose, supplying the true center ray increased own-position hits from 170 to 259. Supplying the true center depth increased it to 2,714. Supplying both increased it to 4,294 out of 4,565 visible blocks. This identifies much more headroom in depth than in ray refinement under this decoder. [Matched camera metrics](camera-scores.json) · [Reference substitutions](geometry-oracles.json)

### Appearance Grid from the archived V1 repository

Run `fb1c5e7` on each same RGB image in isolation and decode the actual datapack. Under the shared translation-only scorer, it produced 480 correct positions, 4,085 misses, 651 extras and 268 typed coordinate hits. Placement F1 was 16.85%, typed F1 was 9.41% and median runtime was 31.33 seconds per screenshot. Its reconstructed chart provenance yields 205 own-coordinate matches and 183 position-and-ID matches at the projected cell center. A majority-pixel and half-face-overlap check independently counted 182 typed cells. The chart-center check differs from the native reader's single strongest patch evidence and each arm uses its own best translation.

The frozen V1 inverse-depth field orders 515,028 of 558,280 photographed-owner pairs separated by at least two blocks correctly (92.25%). The learned center-depth field orders 362,587 (64.95%) under the same true-owner median evaluation. A per-image affine reference calibration of the V1 signal puts 1,406 of 4,458 sampled owners within half a block of their true center depth. The uncalibrated learned center-depth predictor puts 363 within half a block. The affine reference fit diagnoses signal quality and uses development truth. It is not a deployable metric calibration. [Decoded V1 score](v1-scores.json) · [Chart provenance](v1-ownership.json) · [Depth ordering audit](depth-order.json)

## Reproduction

Use an active PyTorch environment for native fits and scoring, the pinned local ONNX runtime for archived Appearance Grid and depth inference, and fresh private output directories.

```powershell
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$train = 'datasets/camera-relative/train.json'
$dev = 'datasets/camera-relative/development.json'
$shared = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures'
$atlas = "$shared/floating-front-100-v1-java26.3/atlas"
$fit = @('--root',$root,'--snapshot',$train,'--epochs','40','--seed','17','--shuffle-seed','17','--track','--device','cuda')
python -m training.train @fit --native-ownership --out runs/camera-pilot/baseline.pt
python -m training.camera_relative @fit --out runs/camera-pilot/camera.pt
python -m evaluation.camera_relative_pilot --root $root --train $train --development $dev --baseline runs/camera-pilot/baseline.pt --challenger runs/camera-pilot/camera.pt --atlas $atlas --out runs/camera-pilot/scores.json
python -m evaluation.camera_geometry_oracles --root $root --train $train --development $dev --baseline runs/camera-pilot/baseline.pt --challenger runs/camera-pilot/camera.pt --out runs/camera-pilot/oracles.json
```

For the archived control use the cached Python 3.12 environment with the pinned ONNX Runtime and OpenCV wheels from the fixture library. The scripts resolve the cached dependencies from `--runtime`.

```powershell
& $scorePython -m evaluation.v1_control --root $root --train $train --development $dev --legacy ../../minecraft-image-reconstruction --runtime "$shared/runtime" --atlas $atlas --out runs/camera-pilot/v1-full
& $scorePython -m evaluation.v1_ownership_audit --root $root --development $dev --legacy ../../minecraft-image-reconstruction --runtime "$shared/runtime" --replay runs/camera-pilot/v1-full --out runs/camera-pilot/v1-ownership.json
& $scorePython -m evaluation.cache_source_depth --root $root --snapshot $train --legacy ../../minecraft-image-reconstruction --runtime "$shared/runtime" --out runs/camera-pilot/source-depth-train
python -m evaluation.depth_order_audit --root $root --development $dev --checkpoint runs/camera-pilot/camera.pt --legacy-run runs/camera-pilot/v1-full --out runs/camera-pilot/depth-order.json
```
