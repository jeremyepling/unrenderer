# Frozen scale ruler on withheld native layouts

This comparison checks the frozen chart multiplier within `visible-block-training-v1`. It uses the same wide pose search, affine depth conversion, inverse-intercept gate, chart atlas, pretrained maps, per-block winner rule and three-arm output budget as the original multiplier experiment. The comparison keeps every gate abstention and scores its exact affine replay. [Frozen source multiplier](../camera-texture-ruler/RUN.md#source-only-calibration-formula-replay)

## Results

Keep both chart corrections as experiment arms. The multiplier improved placement and photographed ownership over affine and the inverse intercept with each build's own registration. The intercept recovered the most exact photographed IDs. The affine baseline performed best overall when every build used its translation.

| Scoring and depth source | Placement / typed F1 | Correct / missing / extras | Photographed own / own + ID |
|---|---:|---:|---:|
| Ordinary · Affine | 29.13% / 4.90% | 3,459 / 4,591 / 12,239 | 489 / 122 |
| Ordinary · Inverse intercept | 30.94% / 5.57% | 3,355 / 4,695 / 10,284 | 682 / 157 |
| Ordinary · Multiplier | 33.05% / 5.82% | 3,649 / 4,401 / 10,385 | 765 / 151 |
| Equal output · Affine | 29.15% / 5.22% | 3,062 / 4,988 / 9,897 | 453 / 121 |
| Equal output · Inverse intercept | 31.03% / 5.67% | 3,260 / 4,790 / 9,699 | 676 / 157 |
| Equal output · Multiplier | 33.58% / 6.01% | 3,527 / 4,523 / 9,432 | 734 / 148 |
| Equal output, affine shift · Affine | 29.15% / 5.22% | 3,062 / 4,988 / 9,897 | 453 / 121 |
| Equal output, affine shift · Inverse intercept | 23.58% / 4.75% | 2,477 / 5,573 / 10,482 | 352 / 115 |
| Equal output, affine shift · Multiplier | 23.90% / 4.85% | 2,511 / 5,539 / 10,448 | 347 / 109 |

Across all 24 frames, the source gate accepted 13. Ten views lacked sufficient independent texture support and one had disagreeing charts. The two chart arms reproduced the affine build hashes on all 11 abstentions. The equal-output policy ranks by source support and material confidence and preserves each arm's ordinary translation, with a separate replay at the affine translation. It retains 12,959 total outputs per arm.

| Slice and depth source | Equal-output own / own + ID | Extras | Equal-output own / own + ID, affine shift | Extras |
|---|---:|---:|---:|---:|
| Near · Affine | 201 / 42 | 4,648 | 201 / 42 | 4,648 |
| Near · Inverse intercept | 388 / 56 | 4,404 | 154 / 35 | 5,012 |
| Near · Multiplier | 400 / 60 | 4,246 | 133 / 26 | 4,966 |
| Relative-far · Affine | 252 / 79 | 5,249 | 252 / 79 | 5,249 |
| Relative-far · Inverse intercept | 288 / 101 | 5,295 | 198 / 80 | 5,470 |
| Relative-far · Multiplier | 334 / 88 | 5,186 | 214 / 83 | 5,482 |

The gate accepted eight near views and five relative-far views. At equal output with each build's translation, the multiplier kept 327 photographed positions, lost 126 and gained 407 compared with affine. It kept 99 exact photographed IDs, lost 22 and gained 49. Exact IDs rose in six families and fell in one. Removing screen-wall, the largest contributor, leaves a gain of 17 exact IDs. The multiplier recovered 58 more photographed positions than the intercept while losing nine exact photographed IDs in aggregate.

Mean absolute forward-depth error across 7,553 common photographed owners was 3.167 blocks for affine, 2.520 for the inverse intercept and 2.363 for the multiplier. On accepted views, for the 3,958 owners outside the ruler witness pixels, the corresponding errors were 3.148, 2.367 and 2.076 blocks. The observed frame-level median owner depths span 15.44–19.69 blocks near and 18.00–26.74 relative-far. The relative-far slice has 115 scored owners beyond the affine far bound of 32.65 blocks. [Paired per-frame scores, gate reasons, and hashes](native-scale-scores.json)

The pinned CPU chart builder produced 144 charts in 1,030 seconds. Source staging and scoring took a further 29 seconds. Inputs retained native 1440 × 900 pixels and 55° vertical field of view.

## Panel and distance range

The complete native capture plan reports 23,040 nonsealed views across 40 template families. All 40 appear in prior camera-relative snapshots. The specific camera fit uses 24. The other 16 appeared in the earlier primary and secondary development panels. The freeze excludes every layout in the tracked camera-relative and pilot snapshots. It finds 2,496 compatible nonsealed full-block-visible noon candidates across 256 remaining layouts in the fit-disjoint families.

Distance is the projection of each authored layout bounding-box midpoint onto the native measured camera's forward axis, in blocks. The freeze draws one hash-ranked layout per distance slice in each qualifying family. The near cutoff is 18 blocks and the relative-far cutoff is 23. There are 24 distinct layouts across 12 paired families, six previously primary and six previously secondary. The frozen near distances span 16.14–17.83 blocks. Relative-far spans 23.07–25.71 blocks. These pairs compare different layouts from the same family. [Frozen native RGB, camera and frame hashes](native-scale-panel.json)

The full fit-disjoint candidate range is close to the camera training domain. No eligible midpoint reaches the frozen affine far bound of 32.65 blocks. The measured relative-far slice tests this producer's own distance spread. The two Front 100 development panels already cover all 12 of that archive's nonsealed family IDs. The independent grid curriculum has 60 nonsealed noon captures across five families, with layout midpoints spanning 10.70–14.30 blocks and a maximum forward bounding extent under 24 blocks. The archived 12-structure transfer fixture provides native photos and readbacks, and its ZIP lacks per-pixel owner maps. A broad-distance, new-family confirmation remains a separate dataset need.

## Reproduce

Use the pinned archive and existing local camera checkpoints. The source cache calls the archived builder once per RGB. Sampling the saved chart maps reproduces all 24 depth and normal pairs from the original Front 100 standalone source cache byte for byte. The native evaluator stages every source build before opening scoring labels.

```powershell
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$legacy = 'C:/code/minecraft/minecraft-image-reconstruction'
$runtime = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/runtime'
$atlas = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas'
$onnx = 'C:/Users/jerem/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$torch = "$legacy/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe"
$cameraRun = '../camera-relative/runs/camera-pilot'
$out = 'runs/native-scale-replay'
$snapshot = "$out/panel.json"

$env:PYTHONDONTWRITEBYTECODE = '1'
& $onnx -m evaluation.native_scale_panel freeze --root $root --datasets datasets --out $snapshot
& $onnx -m evaluation.native_scale_panel cache --root $root --snapshot $snapshot --legacy $legacy --runtime $runtime --atlas $atlas --out "$out/charts"

$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
& $torch -m evaluation.native_scale_score --root $root --snapshot $snapshot --cache "$out/charts" --camera-run $cameraRun --out "$out/scores.json"
```
