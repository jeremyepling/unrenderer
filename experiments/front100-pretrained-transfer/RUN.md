# Front 100 transfer of frozen depth and normal cues

This confirmation tests whether the standalone challenger from the [pretrained-depth round](../pretrained-depth-prior/RUN.md) transfers beyond the families used for its fitting and development. Freeze the cameras, weights, preprocessing, depth conversion, orientation search, voxel decoder and output ranking before scoring. All arms use the same foreground and material evidence. The only changes are which depth field and which camera orientation enter the geometry decoder.

## Prospective comparison

- Use the [24-frame panel](../../datasets/front100-transfer/full-noon.json) across 12 archived Front 100 construction families. Two full-block noon layouts per family come from the archive's train or validation partitions. None of these family IDs occurs in the previous model-fit and development manifests. The salted frame-ID rule excludes the eight nonsealed views named in the older [targeted pretrained comparison](https://github.com/jeremyepling/minecraft-image-reconstruction/blob/fdade28/benchmark/reviews/front100-pretrained-pilot/README.md). Other Front 100 views were used in historical evaluation. This is transfer beyond the current fits and development folds, with archive exposure disclosed.
- Compare frozen RGB, RGB plus MoGe orientation refinement, RGB plus Depth Anything affine depth, and RGB plus both. The camera and geometry are determined from source RGB. Labels enter to score and permit one arbitrary integer translation per complete standalone build.
- Score natural output size and a common per-image source-ranked output count, the smallest natural count among the four arms. The budget replay retains each arm's unfiltered translation. Count exact visible positions, misses, extras, photographed owners, and exact photographed IDs. Report visible vocabulary coverage and family-level preservation. Measure fresh CPU model inference separately from decoding and scoring.
- Carry the combined method forward if its advantage in exact photographed placements and IDs holds at natural size and common count, with fewer natural extras than depth alone, and survives removing the largest contributing family. A loss of exact owner recovery or an advantage confined to one family keeps the combined method experimental. No new training or capture is part of this check.

Snapshot SHA-256 `a7bc4619662c12dcf9053ac09bafaaa83edd24cec715b952ea04f8b2f38ad55a`. Archive release manifest SHA-256 `f3e416acdbd6e0fa171260997fcdf62a86bc0c42c001d3a16d13e3f0e3c01187`.

## Reproduction

Use the pinned archived checkout at `fb1c5e7`, the cached ONNX CPU environment for map inference, and the existing PyTorch environment for the frame scorer. The freeze command reads release metadata only. The map cache checks frame and RGB hashes and opens only the allowlisted screenshots. The scorer completes all four builds and their source-ranked output budgets before opening camera and ownership labels. The calibrated depth, checkpoints and model hashes are those of the previous round. No model receives a reference camera or material label at inference.

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$fixture = '../../workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3'
$runtime = '../../workspace/artifacts/reconstruction-fixtures/runtime'
$legacy = '../../minecraft-image-reconstruction'
$snapshot = 'datasets/front100-transfer/full-noon.json'
$out = 'runs/front100-transfer'
$onnxPython = 'C:/Users/jerem/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
python -m evaluation.freeze_front100_transfer --release-manifest "$fixture/frames/floating-front-100-v1/manifest.json" --out "$out/manifest-recheck.json"
& $onnxPython -m evaluation.cache_front100_vision --fixture-root $fixture --snapshot $snapshot --legacy $legacy --runtime $runtime --out "$out/cache"
python -m evaluation.front100_pretrained_transfer --fixture-root $fixture --snapshot $snapshot --cache "$out/cache" --out "$out/scores.json"
```
