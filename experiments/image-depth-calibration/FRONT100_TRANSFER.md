# Front 100 transfer of the frozen image offset

Keep the frozen affine depth calibrated for the unrenderer camera reader. The pooled-feature ridge offset did not carry its camera-relative gains to this Front 100 panel. At equal output counts it gained 12 photographed positions and lost seven exact photographed IDs. Holding affine alignment also lost 11 photographed positions and added 115 extras.

This single replay used the existing nonsealed ruler panel of 24 full-block noon captures from 12 Front 100 families. The 12 family IDs are disjoint from the 24 camera-relative families used to fit the offset. The panel has prior exposure in unrelated ruler and pose experiments and contains four images from the Front 100 archive's validation split. The checkpoint, PCA directions, feature scaling, design, bounds and training constant came from the [camera-relative experiment](POOLED_FEATURES.md). This replay used zero training updates.

All three source arms used the original V4 RGB pose, frozen affine depth, and identical predicted rays, foreground, material, confidence and decoder. The three arms changed only their scalar offsets. Encoder inference used the exact instrumented graph and preprocessing from fitting. All 24 sampled scalar depth maps were byte-identical to the earlier cache, and the unadjusted RGB-pose affine build matched the established `depth_only` source implementation on every frame. A separate replay reproduced all 24 archived **legacy-normal** affine hashes and ordinary scores. All source builds were staged before scoring labels were opened.

| Arm | Median error, blocks | Near-pair order | Ordinary placement / typed F1 | Correct / missing / extras | Photographed own / own + ID |
|---|---:|---:|---:|---:|---:|
| Affine | 41.874 | 70.32% | 8.49% / 0.55% | 2,461 / 40,556 / 12,518 | 54 / 13 |
| Training constant | 42.283 | 70.32% | 8.45% / 0.57% | 2,434 / 40,583 / 12,169 | 63 / 12 |
| Pooled-feature ridge | 42.492 | 70.32% | 8.47% / 0.45% | 2,419 / 40,598 / 11,680 | 65 / 6 |

| Arm | Equal-output own / own + ID | Extras | Equal-output own / own + ID, affine shift | Extras |
|---|---:|---:|---:|---:|
| Affine | 52 / 13 | 11,603 | 52 / 13 | 11,603 |
| Training constant | 63 / 12 | 11,596 | 48 / 12 | 11,641 |
| Pooled-feature ridge | 64 / 6 | 11,550 | 41 / 7 | 11,718 |

The 24 equal-output budgets total 13,960 positions per arm. Ridge improves photographed placement in five families and regresses in two with each arm's alignment. It loses six exact photographed IDs in arcade and two in bell tower and gains one in skybridge. On the four archive-validation images it gains two photographed positions at equal output and keeps two exact IDs. The depth comparison covers 40,498 common photographed owners out of 43,017 visible. The affine arm's median signed error is −41.874 blocks. The ridge applies a median offset of −1.04 blocks and shifts 19 images nearer, worsening an existing depth underestimate. No ridge prediction reaches the frozen bounds. [Per-frame counts, shifts, and replay fingerprints](front100-transfer.json)

Recreating the five builds with any exact photographed ID reproduced their original build hashes and output budgets. Among the nine lost owners under each registration, the equal-output ridge either omitted the coordinate or gave its winning vote to a different photographed owner. [Per-owner coordinate and winning-ID audit](front100-id-audit.json)

| Equal-output alignment | Exact owners kept | Lost with coordinate absent | Lost with different owner evidence | Lost with same owner, wrong ID | Exact owners gained |
|---|---:|---:|---:|---:|---:|
| Each build's translation | 4 | 5 | 4 | 0 | 2 |
| Affine translation shared | 4 | 8 | 1 | 0 | 3 |

Encoder caching took 34 seconds on CPU. Source staging and complete scoring took 173 seconds, including 33 seconds of source staging and archive checks.

## Reproduce

Use the fitted `offset-model.json` from the [camera-relative replay](POOLED_FEATURES.md#reproduce) and the existing [Front 100 source cache](../camera-texture-ruler/RUN.md#score-from-existing-caches).

```powershell
$legacy = 'C:/code/minecraft/minecraft-image-reconstruction'
$runtime = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/runtime'
$fixture = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3'
$onnx = 'C:/Users/jerem/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$torch = "$legacy/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe"
$prior = '../camera-relative/runs'
$features = '../hour-performance/runs/hour-performance/frozen-depth-features'
$calibrationRun = 'runs/image-depth-calibration-replay'
$snapshot = 'datasets/front100-ruler/full-noon.json'
$out = 'runs/image-depth-front100-replay'

$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = "$runtime/onnxruntime-1.23.2"
& $onnx -m evaluation.cache_front100_depth_encoder --fixture-root $fixture --snapshot $snapshot --legacy $legacy --archived-cache "$prior/front100-ruler/cache" --probe-features $features --out "$out/encoder"

$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
& $torch -m evaluation.front100_image_depth_transfer --fixture-root $fixture --snapshot $snapshot --train datasets/camera-relative/train.json --fitting-receipt experiments/image-depth-calibration/pooled-features.json --checkpoint "$calibrationRun/offset-model.json" --camera-run "$prior/camera-pilot" --archived-cache "$prior/front100-ruler/cache" --encoder-cache "$out/encoder" --pose-receipt experiments/camera-texture-ruler/pose-only.json --out "$out/scores.json"
```

The owner audit uses the exact original score receipt and source build fingerprints.

```powershell
& $torch -m evaluation.front100_depth_id_audit --transfer runs/image-depth-front100/scores.json --fixture-root $fixture --snapshot $snapshot --fitting-receipt experiments/image-depth-calibration/pooled-features.json --checkpoint runs/image-depth-calibration/offset-model.json --camera-run "$prior/camera-pilot" --archived-cache "$prior/front100-ruler/cache" --encoder-cache runs/image-depth-front100-features --pose-receipt experiments/camera-texture-ruler/pose-only.json --out "$out/id-audit.json"
```
