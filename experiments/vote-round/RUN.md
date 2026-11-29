# Vote grouping and coordinate learning

[Research question](https://github.com/jeremyepling/unrenderer/issues/1) · [Visual report](https://unrenderer-training-review.vercel.app/vote-round/)

## Frozen checkpoint diagnostics

Use the four training images in [tiny-train.json](../../datasets/pilot-01/tiny-train.json) and the saved epoch-200 native regression checkpoint from [the prior run](../native-ownership/RUN.md). The manifest SHA-256 is `b6c0890d7b046bba166c80f9e0e27b2583d6c867ffd619695adae217fda8aec7`. The checkpoint SHA-256 is `03b17abe82dbe2dbc6b4050cf26f5222b9913acc59e4aca64872cdbc098073f0`.

The learned grouping connected up to 482 photographed owners into a single component. Across four images, ownership alone made 132 components and discarded 31 group outputs at duplicate coordinates. The local XYZ gate made 394 components and discarded 88. With reference owner links, the same predicted foreground and votes recovered 38 photographed blocks at the right position and ID, compared with 53 from independent votes. The oracle replaces one input to the grouping decoder. Its score describes the tested decoder with that substitution.

At the training target origin, 1,309 of 1,519 photographed blocks had at least one sampled vote with the right ID. Only 346 had a vote with both the exact XYZ and ID. This reference-assisted coverage test counts available votes before position conflicts and selection.

The four-vote filter reduced extras from 3,261 to 2,244 and raised typed F1 from 24.16% to 28.02%, while missing 111 additional blocks. The apparent increase from 53 to 67 photographed matches with correct ID depended on refitting registration. At the independent decoder's translation, the filter retained 47 of those matches.

## Integer-coordinate objective

The native reader shares its RGB stem, context, material and affinity losses with the regression reader. The challenger uses cross-entropy to choose a discrete coordinate on each visible axis and decodes argmax coordinates by the same independent voting rule. Axis range comes from the training set. The coordinate head is wider, so this comparison changes its representation and capacity together.

At 200 epochs on the same four images, correct photographed block and ID matches increased from 53 to 115. Typed F1 rose from 24.16% to 34.74% while extras fell from 3,261 to 669. Coordinate hits fell from 816 to 541. Three frames improved on photographed matches and the decorated angled gable fell from 28 to 20. This result measures recovery on fitting images.

On 16 images from eight disjoint validation families, the same four-image checkpoints transferred poorly. Placement F1 rose from 20.02% to 22.50% as extras fell from 16,528 to 3,474, but own-position recovery fell from 65 to 21. The native four-image vocabulary contains zero of the block IDs for the 5,008 visible validation blocks, giving these checkpoints a typed recall ceiling of zero on this cohort. The classifier's learned coordinate range contains 4,701 of 5,008 visible blocks at the reference training origin.

## Matched development pilot

The pilot refit the native reader on [64 images from 32 families](../../datasets/pilot-01/train.json) and scored final weights on [16 images from eight different families](../../datasets/pilot-01/validation.json). The split excludes sealed data. Fits used 40 epochs, 2,560 updates, Adam at 0.003, initialization seed 17 and independent shuffle seed 17. Final checkpoints are compared without choosing thresholds or selecting epochs from validation scores. The [coverage audit](pilot-coverage.json) shows that both vocabularies can emit the IDs of 4,667 of 5,008 validation blocks. The classifier's trained coordinate range contains all 5,008 at the reference origin.

The discrete head reduced extras from 4,947 to 3,016 and increased misses from 3,755 to 4,233. Placement F1 fell from 22.36% to 17.62%. Position-plus-ID F1 fell from 0.64% to 0.34%, and recovery of the photographed block at its own position fell from 35 to 11. Both decoders recorded zero own-position and correct-ID matches. The four-image fit favored classification, while this matched pilot favored regression.

## Matched pilot commands

Use the [same frozen inputs](../../datasets/pilot-01) and the run directory names below. The two base fits ran from `c93a68c`. The neighbor-offset fit uses `acbe585` and adds a unit-weight Smooth L1 loss on horizontal and vertical visible-patch differences, with equal weight for within-owner and between-owner pairs where both exist.

```powershell
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$train = 'datasets/pilot-01/train.json'
$valid = 'datasets/pilot-01/validation.json'
$common = @('--root',$root,'--snapshot',$train,'--epochs','40','--seed','17','--shuffle-seed','17','--track','--native-ownership','--device','cuda')
python -m training.train @common --out runs/coordinate-pilot/regression.pt
python -m training.train @common --native-coordinate-classification --out runs/coordinate-pilot/classification.pt
python -m training.train @common --native-relative-loss --out runs/coordinate-pilot/relative.pt
python -m evaluation.training_report --root $root --snapshot $valid --split validation --checkpoints runs/coordinate-pilot/regression.pt runs/coordinate-pilot/classification.pt runs/coordinate-pilot/relative.pt --out runs/coordinate-pilot/matched-report
```

The same CPU script can audit reference-assisted vote coverage by calling `evaluation.vote_headroom` with `--split validation`. Giving an oracle true owners or a reference origin is useful for diagnosis. Ordinary predictions consume one screenshot.

## Held-out results and scale decision

| Reader | Correct positions | Misses | Extras | Placement F1 | Position + ID F1 | Own position | Own position + ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native regression | 1,253 | 3,755 | 4,947 | 22.36% | 0.64% | 35 | 0 |
| Integer coordinate classification | 775 | 4,233 | 3,016 | 17.62% | 0.34% | 11 | 0 |
| Native regression with neighbor-offset loss | 1,285 | 3,723 | 4,862 | 23.04% | 0.52% | 41 | 0 |

Hold larger training. With the same sample order and budget, neighbor-offset supervision added 32 correct positions, removed 85 extras and added six photographed position matches relative to regression. It also lost seven position-plus-ID matches. Placement F1 rose in five of eight families. This is one seed and the gain did not result in any correctly identified photographed blocks at their own locations.

Reference labels give a measure of what decoder changes can recover. At the reference training origin, just two photographed blocks had a patch with both exact XYZ and ID under each of regression and classification. The neighbor-offset reader had one. Pooling material scores across true owners got the right ID for 271, 326 and 184 of 5,008 blocks, respectively. This last diagnostic supplies grouping and scores material alone. Combined with the 93.19% vocabulary coverage, it shows substantial appearance and geometry errors after broader training. Keep regression as the comparison baseline.

[Regression and classification scores](coordinate-pilot/scores.json) · [Neighbor-offset scores](relative-pilot/scores.json)

## Camera-relative geometry preflight

Using reference pose, intrinsics, first-hit forward depth and surface normals, back-projection recovered the correct owning voxel on every sampled patch of the 16 validation frames. This covered 4,802 sampled owners out of 5,008 visible blocks, including 402 decorative owners. Max distance from a recovered surface point to its labeled face plane was about 0.00000153 blocks. The four fitting images also passed this check.

In a separate reference-assisted check, projecting the exact block centres and rounding reconstructed coordinates relative to one reference anchor preserved all 4,802 sampled positions at half-block depth quantization. It preserved 3,755 at one-block depth quantization. With exact depth and projected centres but yaw off by 2 degrees, it preserved 4,565 positions. With yaw off by 5 degrees, it preserved 1,840. These are independent perturbations with the other inputs exact. They establish the coordinate convention and measure sensitivity. Screenshot-only prediction of camera pose, centre, and depth remains unmeasured.

The next geometry trial should predict the projected owning-block centre and forward depth, then back-project relative to a single anchor. First isolate prediction error using known camera orientation as a diagnostic and use the same family-held-out score. Compare a separate RGB-only camera estimate before making any deployment claim. Keep material recognition as a separate diagnostic because true-owner pooling still identified fewer than 7% of validation blocks in all three fits.

```powershell
python -m evaluation.ray_geometry_preflight --root $root --tiny-train datasets/pilot-01/tiny-train.json --validation $valid --out runs/vote-round/ray-sensitivity.json
```

[Ray geometry checks and perturbations](ray-sensitivity.json)

## Reproduce

Run with the repository installed or use `PYTHONPATH=src;.` in PowerShell and a PyTorch environment. Use fresh output directories. The diagnostic receipts contain exact artifact and script hashes. The integer-coordinate implementation is pinned at `243e9cf`.

```powershell
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$tiny = 'datasets/pilot-01/tiny-train.json'
$regression = '../native-ownership/runs/native-ownership/reader.pt'
python -m evaluation.vote_headroom --root $root --snapshot $tiny --checkpoint $regression --out runs/vote-round/vote-headroom.json
python -m evaluation.grouping_diagnostic --root $root --snapshot $tiny --checkpoint $regression --out runs/vote-round/grouping-diagnostic.json
python -m evaluation.position_support --root $root --snapshot $tiny --checkpoint $regression --out runs/vote-round/position-support-fixed
python -m training.train --root $root --snapshot $tiny --epochs 200 --seed 17 --track --native-ownership --native-coordinate-classification --device cuda --out runs/native-coordinate-classification/reader.pt
python -m evaluation.training_report --root $root --snapshot $tiny --split train --checkpoints $regression runs/native-coordinate-classification/reader.epoch-100.pt runs/native-coordinate-classification/reader.pt --out runs/native-coordinate-classification/scored
```

[Grouping diagnostics](grouping-diagnostic.json) · [Position support](position-support.json) · [Available votes](vote-headroom.json) · [Four-image fit scores](coordinate-fit/scores.json)
