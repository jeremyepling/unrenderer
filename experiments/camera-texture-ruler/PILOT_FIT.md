# Four-image memorization audit

**Finding.** The models learned from the tiny training set. Even the best saved fit recovered only 7.57% of photographed blocks at the correct positions with the correct IDs. This is partial fitting on seen scenes. The run demonstrated the training and export path, but has not established that the system can memorize its own target on four images.

## Fit and training-set reconstruction

All runs used the same four screenshots from two families, 200 epochs, one optimizer update per image, 800 updates, Adam at 0.003 and seed 17. Each trained a randomly initialized reader. The four screenshots contain 1,519 visible reference owners. One score-time integer translation is allowed per standalone build. The typed F1 column credits the correct coordinate and ID. The last column additionally requires evidence from the owner the screenshot actually shows.

| Final reader | Device | Correct positions | Misses | Extras | Placement / typed F1 | Photographed owner position + ID |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original 96 × 60 | CPU | 363 | 1,156 | 1,206 | 23.51% / 15.80% | 24 (1.58%) |
| Native coordinate regression | RTX 4080 | 816 | 703 | 3,261 | 29.16% / 24.16% | 53 (3.49%) |
| Native integer-coordinate classification | CUDA | 541 | 978 | 669 | 39.65% / 34.74% | 115 (7.57%) |

For native regression, midpoint to final exact owner IDs improved from 29 to 53 and typed F1 from 16.63% to 24.16%. Its training material/background cross-entropy fell from 1.676 to 0.179 and XYZ Smooth L1 from 5.914 to 0.796. The latter was already 0.754 at epoch 150. Affinity BCE fell from 0.594 to 0.380. The final metrics do not establish convergence. The integer reader moved from 22 to 115 exact owner IDs between midpoint and final and lowered coordinate cross-entropy from 2.950 to 1.211 over the run. Its loss is in different units from regression. The same native target variants trained on 64 frames all scored zero exact owner IDs on their 16 held-out images, with native coordinate classification worse than regression on placement F1. [Native training curve](../native-ownership/curve.json) · [Original and native checkpoint scores](../native-ownership/comparison/scores.json) · [Integer checkpoint scores](../vote-round/coordinate-fit/scores.json) · [Held-out matched fits](../vote-round/RUN.md#held-out-results-and-scale-decision)

### Timing

The archived logs record epochs and losses. They contain no CUDA timing or GPU utilization measurement. In the original local run directories, final and epoch-one checkpoint writes were 7.790 seconds apart (0.130 wall-clock minutes) for regression, 8.282 seconds (0.138 minutes) for integer classification, and 11.597 seconds for the original CPU fit. Each interval brackets the remaining 796 updates and periodic checkpoint writing. It excludes startup, the first epoch and scoring. The actual GPU-active minutes and full fit wall time cannot be recovered from these timestamps. [Native GPU run command](../native-ownership/RUN.md) · [Integer GPU run command](../vote-round/RUN.md#reproduce)

## Where the fit is failing

**Before export.** Native sample centers cover 1,490 of the 1,519 reference owners (98.1%). At the reference training origin, give a diagnostic selector every patch vote from each true owner. Native regression provides at least one correct ID vote for 1,309 owners, at least one exact XYZ vote for 374 and one vote with both for 346. The corresponding integer-reader counts are 1,358, 323 and 311. Exact XYZ alone appears at just 7.45% of sampled reference foreground patches for regression and 15.75% for classification. Most owners have no exact joint candidate at that reference origin. This rules out a decoder-only explanation for the poor fit under those targets. Those candidate counts use a fixed label origin and true ownership. They are not directly subtractable from ordinary decoded scores with separately fitted translations. [Regression candidate coverage](../vote-round/vote-headroom.json) · [Integer candidate coverage](../vote-round/classification-headroom.json)

**During export.** The ordinary decoder rounds each patch and retains the strongest competing prediction at a coordinate. Patch-level Smooth L1 and material cross-entropy have no direct penalty for extra world blocks or for different patches of one face placing many voxels. Reference owner links plugged into the tested grouping decoder reduce exact owner IDs from 53 to 38, and learned links reduce them to one or zero depending on grouping rules. These are evidence that assembly and selection matter. They also show that the tested grouping repair cannot make an inaccurate candidate set substantially memorize the builds. [Frozen grouping and support diagnostics](../vote-round/RUN.md#frozen-checkpoint-diagnostics)

**What is unresolved.** Regression and integer classification differ in target representation and head size. They change fit and final output despite near-equal model sizes. That is evidence that representation matters locally and weak evidence about the best representation for transfer. The training losses do not optimize exact owner-level output. The native reader has a limited convolutional field and one local vote per patch. Training defines its canonical origin using the per-axis minimum of all visible target coordinates in the screenshot. A patch trying to place a repeated texture may need information about distant parts of the build to infer that origin, even though the product accepts any one overall translation. Either may limit global placement, especially for repeated elements. Neither architecture capacity, optimizer settings, loss weights, nor gradient conflict between heads was isolated. The fits used one learning rate and seed, one budget per matched tiny fit, and independent material, geometry and affinity losses summed at unit weights. There is no basis to assign a percentage of failure to each cause. [Native reader](../../src/unrenderer/native.py) · [Fit and objective code](../../training/train.py)

## Pretrained comparison

Depth Anything and MoGe backbones were frozen throughout the geometry control experiments. They had zero optimizer steps, zero fine-tuning epochs and no fine-tuning learning rate or final train-set overfit score on the four screenshots. MoGe normals supplied camera orientation evidence. Depth Anything supplied relative depth features with a training-only affine conversion. The archive texture/atlas comparison was also not a fine-tune.

The nearest trainable alternative was a pair of **241-parameter** depth residual heads. Each used 48 frames, 20 epochs, 960 Adam updates, learning rate 0.003 and seed 17. Both ran in about 31.74 CPU seconds combined. Owner-weighted training Smooth L1 in blocks fell from 4.034 to 3.241 for RGB and from 4.033 to 2.565 for RGB with the frozen V1 depth prior. These are depth-only scores on a different fitting set, so they are not final Minecraft build accuracy or an equivalent memorization test. The RGB-plus-prior head beat the matched trainable RGB head on several depth measures, while frozen affine depth yielded more exact photographed IDs on both folds at matched output count. [Residual optimization and measured elapsed time](../pretrained-depth-prior/depth-heads.receipt.json) · [Held-out depth and build scores](../pretrained-depth-prior/RUN.md#matched-depth-head-result)

## Smallest useful follow-up

Use the original four-image receipt and one of its fixed single-image subcases. First verify that perfect labeled owner outputs round-trip through decoding and report any candidate or consumer loss before changing weights. Then use short matched runs for a geometry-only current reader and the same head on frozen Depth Anything features. Give them the same owner samples, optimizer steps and output consumer. Record raw exact candidate recall, owner-conditioned recognition, decoded results, loss curves, synchronized fit wall time and GPU-profiler activity separately. Inspect a longer run or second learning rate only if exact owner recall is still rising at the matched cutoff. A simple lookup or overparameterized fit can be a positive control for the target and scorer on fitting images. It supplies no transfer result. Larger development fits should be earned by held-out gains in addition to this wiring and capacity check.

## A time-budgeted test of learnability

The existing native jobs took about eight seconds between checkpoint writes and stopped while end-task accuracy was still improving. Equal 800-step budgets are a fair historical comparison. They are a weak basis for declaring a ceiling. A longer run on one image is inexpensive enough to be useful once the target and decoder have a known reachable ceiling.

| Order and proposed cap | Hold fixed and measure | Decision |
| --- | --- | --- |
| 1. Up to 2 CPU minutes | Export the exact sampled owner and material labels. Include the true training origin, the ordinary standalone alignment and the frozen learned control. Supply learned XYZ or learned IDs one at a time. Check that the perfect positive control emits every sampled owner with no extras. | A failure sends us to label construction or the decoder before training. Passing gives the smallest memorization unit a known target. |
| 2. 5–10 GPU minutes | On one fixed image, run geometry-only and appearance-only small-head fits using reference owner samples. Keep preprocessing, optimizer and measured wall time comparable. Record exact owner candidates, owner-level ID accuracy with true groups, decoded hits and synchronized fit runtime. Include a geometry-plus-appearance fit if both isolated heads learn essentially perfectly. | Strong single-head fits plus weak joint fit point to objective weighting, shared capacity or gradient conflict. Weak predecode fit by only geometry points to target, context, architecture or optimization for geometry. |
| 3. Up to another 10 GPU minutes | Repeat the promising objective on all four images with actual timing and checkpoints spaced by useful elapsed time. Compare the original 0.003 setting with at most one stable control or schedule if relevant. Continue a cheap run while exact-owner accuracy is rising materially. For geometry with good raw coverage but weak decode, repeat the same frozen predictions with a simpler owner-first consumer before training again. | As an engineering target, recover at least 95% of the positive control's attainable exact owner placements and IDs in their respective isolated heads. A plateau well short under both settings warrants a representation or context ablation. A good four-image fit followed by poor held-out families points to transfer and data coverage. |
| 4. Conditional next compute block | Compare the same owner-balanced head on frozen Depth Anything features and the current RGB features. A pretrained feature probe changes the starting evidence cheaply. Unfreeze a small part of Depth Anything only if this paired test and development rank results show value, and compare to calibrated frozen depth. | A tiny fit is a capacity and wiring test. Give a pretrained or larger model further time only if repeatable held-out owner placement improves at the same prediction budget. |

These caps are proposals, with GPU time measured on the actual runs. A pure per-image lookup can certify representability of the target through the consumer even when a trained image reader fails. A lookup says nothing about how learnable the structure is from a screenshot whose family the model has never seen. A synchronized end-to-end fit timer answers how long the run costs. Device profiling answers how much of that interval the GPU spends executing work.

## Measured target-to-export round trip

The six arms were tested on the original four images and verified the archived frozen build before opening reference targets. Ordinary results below use the same standalone objective. The "source foreground" arms replace only the indicated fields at predicted foreground patches with a known reference owner. False foreground votes are otherwise preserved.

| Input to the original decoder | Correct positions | Photographed owners placed | Photographed owners placed and named | Extras |
| --- | ---: | ---: | ---: | ---: |
| Frozen RGB reader | 816 | 65 | 53 | 3,261 |
| Reference coordinates only on source foreground | 1,484 | 1,482 | 1,163 | 168 |
| Reference IDs only on source foreground | 816 | 65 | 65 | 3,261 |
| Reference coordinates and IDs on source foreground | 1,484 | 1,482 | 1,482 | 168 |
| All reference targets, preserving original false foreground | 1,490 | 1,488 | 1,488 | 168 |
| All reference targets, including foreground | 1,490 | 1,490 | 1,490 | 0 |

The full positive control also recovers all 1,490 attainable owners at the true training origin. The remaining 29 visible owners were unsampled. Under the observed fitting conditions, the first large loss is predicted exact coordinates. Source material names 1,163 of 1,482 correctly placed photographed owners after the coordinates are supplied. That leaves real recognition errors, and says nothing by itself about the substantially harder held-out palettes. Current foreground and winner selection can still emit extras and overwrite owners, but the baseline failure cannot be assigned to export alone. [Exact source replay and reference substitutions](pilot-fit-roundtrip-cuda.json)

### GPU timing and parity

The saved four-frame check also compared warm float32 inference on one CPU thread and the RTX 4080. Forward time was 0.523 seconds on CPU and 0.00381 seconds on CUDA (137×). CUDA upload, forward, vote conversion and download totaled 0.0155 seconds across the four frames. This measures the neural forward and transfers, with common preprocessing, warmups, NumPy geometry and scoring outside those figures. The entire double-device diagnostic took 8.01 seconds. All archived ordinary scores replayed. One rounded XYZ vote and 31,731 confident patch values differed between the devices. The diagnostic retained exact CPU predictions in all four frames. [Device results and parity details](pilot-fit-roundtrip-cuda.json)

## Longer GPU comparison on the same four fitting images

Both CUDA arms use the same data, initialization seed, Adam learning rate and unchanged native trainer as the historical arms. The four-image classification vocabulary and coordinate output bounds are derived only from these fitting images. These results test fitting capacity and time budget. They do not answer held-out transfer.

| Learner | Updates | Correct positions | Missing | Extras | Photographed owners placed and named | Typed coordinate F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native regression, historical | 800 | 816 | 703 | 3,261 | 53 | 24.16% |
| Native regression | 4,000 | 1,319 | 200 | 2,645 | 493 | 45.19% |
| Native regression | 8,000 | 1,250 | 269 | 3,162 | 335 | 38.34% |
| Native integer, historical | 800 | 541 | 978 | 669 | 115 | 34.74% |
| Native integer | 4,000 | 1,170 | 349 | 650 | 392 | 65.71% |
| Native integer | 8,000 | 1,441 | 78 | 498 | 711 | 81.49% |

The longer run demonstrates that 800 updates were substantially too few to judge fit. Doubling from 4,000 to 8,000 helps the integer representation and hurts the archived regression score. End-to-end selection and exact coordinates disagree even with better fitting. At 8,000 updates the integer arm offers at least one exact XYZ and ID vote for **1,359 of 1,490 sampled owners** when given the reference training origin and true groups. The corresponding regression count is 905. The integer reader decodes 711 typed photographed owners at its ordinary registration. These measures do not share a registration protocol, so their difference is diagnostic headroom rather than a literal count of discarded correct blocks. [Long decoded scores](long-scores.json) · [Integer candidate coverage](long-integer-headroom.json) · [Regression candidate coverage](long-regression-headroom.json)

### One-image geometry-only ablation

Train on the first snapshot image only. Compare joint native regression with the same initialization, data and geometry objective with the appearance and affinity losses disabled. Score both using identical reference foreground and IDs for this geometry-only diagnostic, with no learned appearance or confidence deciding winner ties. The reference target has 264 sampled owners.

| Arm | Updates | Owners with an exact XYZ candidate | Photographed owners selected correctly | Coordinate hits | Extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 200 | 111 | 29 | 131 | 510 |
| Joint | 800 | 183 | 70 | 196 | 302 |
| Joint | 2,000 | 242 | 40 | 248 | 481 |
| Geometry only | 200 | 118 | 26 | 144 | 408 |
| Geometry only | 800 | 212 | 49 | 233 | 421 |
| Geometry only | 2,000 | 234 | 75 | 248 | 319 |

At 2,000 updates both arms provide candidate XYZ for nearly 90% of the owners and produce identical coordinate counts. The geometry-only arm selects 35 more actual photographed owners with 162 fewer extras despite having eight fewer correct candidate owners. Its learned material head was not used to score the comparison. Removing auxiliary losses changes the distribution of errors and conflicts. This single-image fixed-origin control cannot establish a general advantage for separating models or losses. It establishes a reason to test candidate selection once support is high enough. The process completed in 25.4 seconds wall time, of which the recorded CUDA event intervals bracket about 9.80 seconds for joint updates and 7.36 seconds for geometry-only updates. [Matched one-image receipt](single-image-fit.json)

### Existing grouping on the improved checkpoint

With the 8,000-update integer checkpoint fixed, independent votes retain 711 correctly placed and named photographed owners. Learned affinity grouping reduces this to nine, with 30 coordinate hits and five extras. Adding its XYZ compatibility gate yields 18 correctly typed owners, 151 coordinate hits and 129 extras. Independent yields 1,441 coordinate hits and 498 extras. Fewer extras accompany a collapse in recall. The old connected grouping fails even after substantial gains in available coordinate candidates. This comparison does not rule out a different grouping or candidate selection design. [Plain affinity](long-affinity-scores.json) · [Affinity with local XYZ check](long-affinity-xyz-scores.json)

### Training budget endpoint and measured RTX use

A fresh integer replay kept Adam's step history from initialization and went to 4,000 epochs (16,000 updates). The frozen 8,000-update checkpoint remains the preferred fitting comparator.

| Integer update count | Correct positions | Missing | Extras | Typed coordinate F1 | Photographed owners placed and named | Sampled owners with an exact XYZ and ID candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,000 | 1,441 | 78 | 498 | 81.49% | 711 | 1,359 |
| 16,000 | 1,412 | 107 | 646 | 78.00% | 711 | 1,331 |

This is a repeat from the same initialization, not a restarted optimizer. The 16,000-update job omits per-epoch curve writes. It is one later checkpoint for one setting and seed, and gives a concrete stopping point for this recipe. It establishes neither a model-class ceiling nor generalization. Scores and exact candidate counts are available for both endpoints. [Longer integer score](integer-16000-scores.json) · [Longer integer candidate coverage](integer-16000-headroom.json)

Process-wall timing was **111.71 seconds** for 8,000 regression updates, **126.58 seconds** for 8,000 integer updates and **221.47 seconds** for the fresh 16,000-update integer replay. Total fit-process wall time across these three was 7.66 minutes. The separate one-image two-arm process adds 25.4 seconds. That puts the four CUDA fit processes at about **8.09 wall minutes** including startup and data preparation. Actual device-active minutes are not inferred from these wall timers. The saved 16,000-update device trace has 220 samples, with 38% median and 55% peak utilization and uses up to 6,179 MiB total device memory. The one-image trace peaks at 79% across its shorter run. The timing receipt preserves the two original wall times. The 8,000-update integer sampler overwrote the regression telemetry file, so there is no durable regression utilization trace.

For future small fits, keep repeated inputs and targets on the GPU and aggregate logging at checkpoints to reduce per-update host synchronization. Check throughput before increasing the number of independent GPU jobs. For full-image evaluation, move the forward computation where exactness is understood and parallelize independent CPU registration and chart jobs separately. The warm forward speedup does not remove the dominant CPU costs of the chart pipeline. [Fit timings and checkpoint hashes](gpu-run.receipt.json) · [Integer GPU samples](integer-16000-gpu-samples.csv) · [One-image GPU samples](single-image-gpu-samples.csv)

### Owner aggregation with frozen 8,000-update weights

Give the selector the true photographed owner for each predicted-positive patch. Exclude false foreground from the grouped policies and from a separate ungrouped control. Grouped policies still choose only model-predicted XYZ and ID. Compare choosing the most confident single patch and choosing the modal joint (XYZ, ID) vote within that known group. The ordinary and fixed-training-origin scores coincide on all four images.

| Selector | Correct positions | Missing | Extras | Photographed owners placed and named |
| --- | ---: | ---: | ---: | ---: |
| Original independent | 1,441 | 78 | 498 | 711 |
| Independent restricted to known source-positive owners | 1,441 | 78 | 487 | 713 |
| Strongest patch per true owner | 974 | 545 | 66 | 669 |
| Most frequent joint vote per true owner | 1,192 | 327 | 43 | 1,038 |

The joint vote selection helps all four images and both families. It reduces accidental coordinate matches and emits fewer blocks. Evidence from the correct photographed owner and ID increases from 711 to 1,038 even though raw coordinate hits decrease. Removing false foreground alone explains two of those recovered hits and 11 removed extras. This is a direct reference-grouped measurement of the value of coherent selection with the current candidates. It does not supply a source-only owner grouping algorithm. The strongest-patch policy loses typed owners even when its groups are correct. A next source-only grouping experiment should keep the joint vote policy fixed and reintroduce predicted groups, with a candidate or group abstention rather than filling a weakly supported cell. [Reference owner aggregation](owner-aggregation.json)

### Replay the CUDA budget checks

The commands use a fresh output directory in the experiment worktree. Score each saved checkpoint on the same tiny manifest with evaluation.training_report using --split train and --decoder independent. The eight-thousand-update integer result is the frozen input to the reference aggregation.

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$tiny = 'datasets/pilot-01/tiny-train.json'
$out = 'runs/front100-ruler/gpu-long'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$common = @('--root', $root, '--snapshot', $tiny, '--seed', '17', '--native-ownership', '--device', 'cuda')

& $torch -m training.train @common --epochs 2000 --track --out "$out/regression/reader.pt"
& $torch -m training.train @common --epochs 2000 --track --native-coordinate-classification --out "$out/integer/reader.pt"
& $torch -m training.train @common --epochs 4000 --native-coordinate-classification --out "$out/integer-4000/reader.pt"
& $torch -m evaluation.pilot_single_image_fit --root $root --snapshot $tiny --device cuda --out 'runs/front100-ruler/single-image-fit.json'
& $torch -m evaluation.pilot_fit_roundtrip --root $root --compare-cuda --out 'runs/front100-ruler/pilot-fit-roundtrip-cuda.json'
& $torch -m evaluation.pilot_fit_owner_aggregation --root $root --out "$out/owner-aggregation.json"
```

Use the exact scored checkpoints for diagnostic replay. The owner aggregation pins the recorded checkpoint and score hashes. A fresh training process on another device or software build can legitimately produce different bytes. A new readout should receive a new experiment ID.
