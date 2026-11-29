# Front 100 transfer of frozen depth and normal cues

**Decision. Hold the combined pipeline from the standalone pilot.** The combined cue reduced false placements and improved camera orientation. It recovered zero photographed blocks at the right position with the right ID, and the result did not meet the prospective transfer gate.

This confirmation tests whether the standalone challenger from the [pretrained-depth round](../pretrained-depth-prior/RUN.md) transfers beyond the families used for its fitting and development. Freeze the cameras, weights, preprocessing, depth conversion, orientation search, voxel decoder and output ranking before scoring. All arms use the same foreground and material evidence. The only changes are which depth field and which camera orientation enter the geometry decoder.

## Prospective comparison

- Use the [24-frame panel](../../datasets/front100-transfer/full-noon.json) across 12 archived Front 100 construction families. Two full-block noon layouts per family come from the archive's train or validation partitions. None of these family IDs occurs in the previous model-fit and development manifests. The salted frame-ID rule excludes the eight nonsealed views named in the older [targeted pretrained comparison](https://github.com/jeremyepling/minecraft-image-reconstruction/blob/fdade28/benchmark/reviews/front100-pretrained-pilot/README.md). Other Front 100 views were used in historical evaluation. This is transfer beyond the current fits and development folds, with archive exposure disclosed.
- Compare frozen RGB, RGB plus MoGe orientation refinement, RGB plus Depth Anything affine depth, and RGB plus both. The camera and geometry are determined from source RGB. Labels enter to score and permit one arbitrary integer translation per complete standalone build.
- Score natural output size and a common per-image source-ranked output count, the smallest natural count among the four arms. The budget replay retains each arm's unfiltered translation. Count exact visible positions, misses, extras, photographed owners, and exact photographed IDs. Report visible vocabulary coverage and family-level preservation. Measure fresh CPU model inference separately from decoding and scoring.
- Carry the combined method forward if its advantage in exact photographed placements and IDs holds at natural size and common count, with fewer natural extras than depth alone, and survives removing the largest contributing family. A loss of exact owner recovery or an advantage confined to one family keeps the combined method experimental. No new training or capture is part of this check.

Snapshot SHA-256 `a7bc4619662c12dcf9053ac09bafaaa83edd24cec715b952ea04f8b2f38ad55a`. Archive release manifest SHA-256 `f3e416acdbd6e0fa171260997fcdf62a86bc0c42c001d3a16d13e3f0e3c01187`.

## Measured transfer

| Output size and source inputs | Coordinate hits | Photographed owners | Own position and ID | Extras | Placement F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Natural · RGB | 3,002 | 102 | 3 | 15,118 | 12.00% |
| Natural · RGB + depth | 2,412 | 81 | 0 | 12,128 | 10.39% |
| Natural · RGB + normals | 3,326 | 129 | 2 | 14,722 | 13.32% |
| Natural · RGB + both | 2,977 | 105 | 0 | 11,023 | 12.97% |
| Common count · RGB | 2,469 | 73 | 3 | 11,497 | 10.77% |
| Common count · RGB + depth | 2,350 | 76 | 0 | 11,616 | 10.25% |
| Common count · RGB + normals | 2,781 | 111 | 1 | 11,185 | 12.13% |
| Common count · RGB + both | 2,971 | 105 | 0 | 10,995 | 12.95% |

The four common-count arms each emit 13,966 positions across 24 builds. The combined natural arm outputs 14,000 and misses 28,927 of 31,904 visible reference positions. It yields 205 typed coordinate hits, while none of those hits has supporting source pixels from the same correctly named photographed owner. The frozen material vocabulary covers 19,036 of 31,904 visible targets (59.67%). Of the combined arm's 105 correctly located photographed owners, 55 are in the vocabulary. Exact-ID recovery remains zero for these 55. Missing catalog IDs cannot fully explain the failure.

At natural output size, the combined arm gains three photographed positions over RGB and loses its three exact photographed IDs. Removing gabled hall changes that owner gain from +3 to −9. At common count the owner gain over RGB is +32, and remains +18 after removing gabled hall. RGB plus normals still has six more correct photographed owners at common count and 24 more at natural size. The four archive-validation images cover two families. All four arms have zero exact photographed IDs there. Crane supplies the combined photographed-position gain over RGB on that subset. [Frame and family scores](scores.json)

MoGe lowers median camera orientation error from 23.92° to 13.33° and improves 23 of 24 views. The comparison uses the same camera search as the prior round. Twenty-three selected refinements reach an endpoint of the pitch search, leaving the constrained bank as a possible contributor. The mean absolute pitch error falls from 18.58° to 11.48°. These views carry residual camera error despite evidence from frozen normals. Widening the bank on this scored panel would be a development experiment.

At two CPU threads, source map inference averages 1.68 seconds for Depth Anything and 2.82 seconds for MoGe per image. The cache completes in 111.4 seconds, including cache handling. At one thread, cached four-arm build generation and ranking average 0.66 seconds per image, while evaluation averages 3.33 seconds. The four-arm timings do not estimate the full latency of an integrated standalone predictor. [Map and runtime receipt](cache.receipt.json)

## Reference-assisted failure diagnosis

Replay the original RGB and combined source outputs by identical build fingerprints and ordinary scores. Starting from the combined arm, supply true rotation, true camera-forward block-center depth, or both. True depth applies only at common valid foreground patches with a first-visible reference owner. Unlabeled foreground keeps the source depth. The reference labels supply pixels' owners only in this diagnostic. Keep the predicted center rays, foreground, material, confidence and voxel decoder fixed. Each build receives one ordinary score-time translation.

| Diagnostic geometry | Coordinate hits | Photographed owners | Own position and ID | Extras |
| --- | ---: | ---: | ---: | ---: |
| Source depth and normals | 2,977 | 105 | 0 | 11,023 |
| Reference rotation | 3,810 | 304 | 26 | 9,812 |
| Reference center depth | 9,229 | 1,387 | 120 | 32,617 |
| Reference rotation and center depth | 24,716 | 10,089 | 515 | 13,485 |

Supplying depth while retaining the estimated pose adds many false positions. The combined reference substitution provides substantially more correct photographed positions than either substitution alone. This is a diagnostic of the current geometry handoffs and decoder under labels. It does not imply a source model can recover those placements.

The earlier affine depth conversion constrains estimates to 11.49–32.65 blocks forward. On this panel, 25,961 of 31,904 true visible centers lie beyond 32.65 blocks, and 297 lie below the lower bound. Only 15 of 780,804 source-valid predictions hit either clamp. The conversion severely compresses this cohort into its fitting range before the clamp. Raising the clamp alone would change very few predictions.

Recognition is a separate transfer failure. A reference-grouped material diagnostic enrolls 25,746 photographed owners with at least one sufficiently sampled face. For the 14,820 in-vocabulary owners, the strongest patch supplies 2,059 correct IDs (13.89%). Sample-weighted face pooling supplies 2,103 (14.19%). Even with both geometry references, the frozen model names 515 of its 5,823 correctly placed in-vocabulary photographed owners. The limited vocabulary and weak source recognition both need to be accounted for. [Reference substitutions and material diagnostic](oracles.json)

## Recommendation

Hold the combined standalone pilot and any larger fit. Retain the frozen models as experimental evidence sources. The next highest-value test is a source-only way to establish **camera orientation and the size of a block in the image** over a wider range of camera distances. Compare the two changes separately and together on a fresh nonsealed family panel. Keep near views as controls. A measured texture ruler on a visible plane is one candidate for metric scale. The current train-range conversion, wider pitch search and any source scale cue each need a frozen comparator. Require improved photographed ownership and exact IDs at comparable extra counts before advancing. A separate material training test should begin with true-owner groups on diverse palettes so geometry cannot hide recognition failures.

The Sol Medium reviewer agreed that the combined method fails the exact-owner-and-ID transfer gate. It noted that the combined method improves common-count precision and camera angle while losing typed ownership, and documented the two-family limit of the archive validation subset. This experiment ran on CPU, and the archived dataset and product defaults are unchanged.

## Reproduction

Use the pinned archived checkout at `fb1c5e7`, the cached ONNX CPU environment for map inference, and the existing PyTorch environment for the frame scorer. The freeze command reads release metadata only. The map cache checks frame and RGB hashes and opens only the allowlisted screenshots. The scorer completes all four builds and their source-ranked output budgets before opening camera and ownership labels. The calibrated depth, checkpoints and model hashes are those of the previous round. No model receives a reference camera or material label at inference.

Use fresh output paths when rerunning the freeze, cache and source scoring commands. The diagnostic command below uses the experiment's existing private cache at `runs/front100-transfer/cache`. It checks that cache's exact receipt, including its recorded inference timings.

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
python -m evaluation.front100_transfer_oracles --fixture-root $fixture --snapshot $snapshot --cache "$out/cache" --transfer-receipt experiments/front100-pretrained-transfer/scores.json --out "$out/oracles.json"
```
