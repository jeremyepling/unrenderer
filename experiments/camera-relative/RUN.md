# Camera-relative pilot and frozen-depth follow-up

[Related native ownership research question](https://github.com/jeremyepling/unrenderer/issues/1)

**Decision. Hold larger training and keep these adapters experimental.** The frozen V1 depth field improves position recall on both dev cohorts and raises false placements. Source-only attachment to the sparse V1 build abstains on every primary image. The restricted atlas does not beat the learned material head on the secondary fold. A depth oracle and the small subset of accurate V1 charts indicate that metric depth deserves the next geometry experiment. Controlling false placements and generating viable geometry alternatives are the gates to a broader run.

The objective is to place each visible photographed block at its exact relative integer coordinate and identify its block ID from one screenshot. The Python runs use the private artifact directories below. The shared source data is read-only.

Each fitted reader sees native 4 × 4 RGB patches and pooled screenshot context. The baseline predicts world-coordinate offsets. The camera reader predicts a lateral offset on the owner's center-depth plane and the owner's forward center depth. A separate readout estimates upright rotation from pooled features. Each accepted patch votes for one voxel. Rounding relative to the strongest foreground sample establishes an origin, and the highest-confidence patch at each rounded coordinate provides that voxel's ID and image provenance. The fit includes an adjacent same-owner loss. The camera decoder tested here still reads the independent votes. Earlier connected-component grouping merged distinct owners in the native reader. [Prior grouping results](../vote-round/RUN.md)

```mermaid
flowchart LR
    RGB[Native screenshot] --> F[Patch and image features]
    F --> C[Foreground and ID scores]
    F --> G[Camera-relative offsets and depth]
    F --> R[Upright camera estimate]
    RGB --> V[Archived inverse depth]
    V --> K[Training-only affine calibration]
    G --> B[Backproject patch votes]
    K -. replace depth .-> B
    R --> B
    C --> Q[Round and select voxel winners]
    B --> Q
    Q --> M[Compare learned IDs with atlas at fixed winning patches]
```

The placement metric gives one truth-fitted integer translation to an emitted build and scores coordinate matches, misses and extras. A photographed-owner match additionally requires its recorded supporting image sample to show that same reference block. Exact photographed ID requires the ID to match as well. Each geometry arm has its own placement translation unless specified. Material swaps use the original geometry, original evidence and original translation. Reference substitutions consume labels only in the diagnostic scorer.

## Frozen cohorts

Withhold the fourth producer training family in each of eight archetypes. Fit on 48 images from the remaining 24 families. Evaluate on 16 views from seeds 07 and 18 across the withheld families. The previous pilot used different development families and different views. The two new fitted checkpoints have no family overlap with this holdout. Its captures remain in the producer's training split, so it is a new development fold and does not access the sealed data.

- [Fitting manifest](../../datasets/camera-relative/train.json) SHA-256 `e9a61164ddc1024ca535bfb65849b75fe7f6fe95353e6db813e5dfd693986c75`.
- [Development manifest](../../datasets/camera-relative/development.json) SHA-256 `9675952400e72361f7d10cf5732316dcf13dc6f60151903f5413aa78844cc69e`.
- [Secondary manifest](../../datasets/camera-relative/secondary.json) SHA-256 `e413583f535ea2d907784b5e52d40a354c2876486d2cfc51e8f57fc3439e459d`. This freezes 16 additional captures across eight producer validation families. Those families were absent from both pilot fits and the primary fold. Earlier experiments consulted other views from some of these families.

## Phase 1. Camera representation and external controls

The baseline predicts relative XYZ directly. The challenger predicts the photographed owner's projected center relative to the native sample ray and the center's camera-forward depth in blocks. Its separate RGB head predicts an upright continuous camera rotation. The geometry comparison holds foreground, material logits and confidence to the regression reader for all three arms. The same finished voxel candidates and registration are reused for each material comparison. Both fits used 40 epochs, 1,920 updates, Adam at 0.003, initialization seed 17 and independent shuffle seed 17. The paired training vocabulary contains 57 IDs.

The two fits changed neural-network weights. Every subsequent swap used frozen checkpoints. The depth calibration fitted a slope and an intercept on training owners. The support experiment changed the minimum patch-vote count for emission. The atlas swap changed the rule for naming a frozen voxel. The archived reader, affine calibrator and renderer assets remained pinned throughout.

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

## 20-minute OCR review and phase 2

The Astra Medium reviewer requested a depth-only swap and distinguished correct ordering of widely separated owners from adjacent-voxel accuracy. It also recommended using the final block to test complementary owners against sparse V1, with source evidence deciding a common alignment.

Fit two inverse-depth calibrations using 15,492 visible training owner observations from the 48 fitting captures. The raw depth field comes from the frozen V1 ONNX depth checkpoint. One calibration fits a global affine map of the inverse-depth field. The image-anchored variant uses the learned median inverse center depth and an affine mapping of the field centered on its foreground median. Map reciprocals to forward depths after clipping to the bounds learned from the 1st and 99th training percentiles. All arms retain the same RGB center rays, material, foreground and confidence. Score true and RGB pose separately.

| RGB orientation, learned material | Coordinate hits | Misses | Extras | Own position | Own position + ID | Placement F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned depth | 1,594 | 2,971 | 7,614 | 137 | 33 | 23.15% |
| V1 global affine depth | 2,109 | 2,456 | 9,207 | 257 | 35 | 26.56% |
| V1 image-anchored affine depth | 2,136 | 2,429 | 10,034 | 204 | 39 | 25.53% |
| Constant learned median depth | 844 | 3,721 | 3,715 | 48 | 0 | 18.50% |

Both calibrated depth arms increased own-position matches on 13 of 16 images. The global arm added 1,593 extras and improved exact photographed ID by only two. At reference orientation, the global and anchored calibrations recovered 383 and 423 own positions, with 60 and 93 exact IDs. This demonstrates useful information from a train-calibrated external depth cue while retaining a substantial geometry, pose and recognition gap. [Calibrated depth scores and fitted coefficients](calibrated-depth.json)

### Support thresholds and material replacement

Under the global depth arm, requiring eight votes per voxel with its original translation removes 3,760 extras and loses 51 photographed owners and three exact learned IDs. The restricted atlas goes from 47 to 39 exact photographed IDs. Re-optimizing the translation after filtering instead gives 244 photographed owners, 35 learned IDs, 51 atlas IDs and 5,414 extras. Score thresholds with fixed translations as well as the standard per-build translation so that alignment changes remain visible.

Among winning patches whose pixels have a labeled owner, 7.24% of learned depth predictions and 5.56% of global-depth predictions are within half a block of their true owner depth. The global arm orders 27,771 of 37,504 pairs with separations between half a block and one block correctly. The learned arm orders 12,767 of 24,077 such pairs correctly. Each statistic is conditional on the arm's own winners. The ordering improvement coexists with substantial absolute error. The global winner median absolute error is 3.375 blocks, with a median signed error of +3.026 blocks. [Vote support and winner depths](calibrated-depth-support.json)

### Secondary transfer with fixed fitted coefficients

| Geometry and material | Position hits | Misses | Extras | Own position | Own position + ID | Placement F1 | Typed F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct coordinate regression | 1,531 | 3,967 | 7,504 | 43 | 9 | 21.07% | 1.93% |
| Camera-relative with learned depth | 1,621 | 3,877 | 7,576 | 222 | 28 | 22.06% | 2.31% |
| V1 global affine depth, learned IDs | 2,161 | 3,337 | 8,454 | 264 | 52 | 26.82% | 4.32% |
| V1 anchored affine depth, learned IDs | 2,376 | 3,122 | 9,559 | 252 | 47 | 27.26% | 4.05% |
| V1 global affine depth, restricted atlas IDs | 2,161 | 3,337 | 8,454 | 264 | 17 | 26.82% | 1.76% |

The global depth gain repeated on the secondary fold with 878 additional extras. Atlas substitution gained 12 exact owner IDs and lost 47 on identical coordinates, with 237 of 264 photographed-owner matches in the atlas vocabulary. The small primary-fold atlas gain on global depth did not transfer. The restricted Java 26.3 vocabulary covers 3,761 of 4,565 primary reference blocks. The direct depth-only replay and the controls re-run alongside the atlas gave identical per-frame results. [Secondary per-frame scores](secondary-depth-atlas.json) · [Vocabulary coverage](coverage.json)

### Metric depth from sparse archived charts

Normalize the first two columns of \(K^{-1}H\) to one block per chart cell, using the camera intrinsics fixed on training data. For an exported cell, backproject its chart center and move half a block inward from the sampled face. A synthetic round trip checks this calculation and the sign convention. The evaluation labels identify which exported chart cells hit their own photographed owner under the archived placement translation.

On those 205 confirmed centers, the chart placed 203 within half a block of the true forward depth, with 0.044-block median absolute error. The calibrated raster met the same tolerance at 22 centers, with 2.694-block median error. The exact chart centers account for 4.49% of the 4,565 reference visible owners. Five near-frontal views contribute all 203 chart depth successes.

The source can identify 1,131 exported centers before seeing labels. All have a photographed owner and 367 land within half a block of the owner's depth. The full set has 28.53-block median absolute error. Four near-isotropic charts in one image have median errors over 100 blocks. Source-only grid orthogonality and equal step lengths cannot validate the scale. Reliable charts are promising metric anchors once a gate can reject gross scale errors. The measured conditional success uses label-verified placement and cannot be used as an inference gate. [Chart depth audit](v1-chart-depth.json)

## 40-minute OCR review and phase 3

The independent Astra Medium reviewer recommended completing one frozen hybrid replay and counting rejected alignments as abstentions. It favored an independent boundary or cross-face junction score as a small follow-up if the archived artifacts offer real rival charts. An edge already used to fit a homography cannot independently verify it. When candidates have the same projected footprint at different 3D sizes, the verifier needs depth or incidence with a neighboring face to distinguish them. The review deferred further atlas, camera orientation and hybrid threshold sweeps.

Jeremy recalled that face edges and corners helped grid placement. The archived experiments support a limited version of that observation. A rule fitting two counted perpendicular faces at their ground corner recovered 25 correct positions and removed 25 extras across two views of one courtyard layout. Outputs across the other 202 views were unchanged. Transporting observed shared segments after replacing a chart recovered 112 correct positions with zero additional extras on one Cloister image. The same transport gained 209 positions with 47 extras across the 69 repeated layout views. A separate frozen outline-and-adjoining-edge chooser missed all three recoverable gains on its fixed suite and regressed one Workshop view. This history supports testing cross-face agreement as evidence and reporting candidate coverage and transfer. [Counted ground-corner replay](https://github.com/jeremyepling/minecraft-image-reconstruction/blob/fb1c5e7/benchmark/reviews/courtyard-corner-01/README.md) · [Shared segment transport](https://github.com/jeremyepling/minecraft-image-reconstruction/blob/7d82973/benchmark/reviews/floating-relaxed-joining/README.md) · [Frozen corner chooser](https://github.com/jeremyepling/minecraft-image-reconstruction/blob/fb1c5e7/benchmark/reviews/placement-grid-choice-01/README.md)

### Source-aligned additions to sparse V1

Keep every archived V1 placement and ID. Use nearby observed chart centers to seek a single 90-degree yaw turn and integer translation for native candidates. Require four noncollinear inliers with a two-vote margin. Admit disjoint candidates only outside the projected V1 cells and with the frozen support threshold. Score additions under the original archived V1 registration. The companion reference arm uses the native candidate build's own truth-fitted translation and measures an opportunity conditional on that better alignment.

The eight fitting examples admitted one alignment. At a minimum of 16 votes, its added set contained 43 coordinate hits and 91 extras, with zero correct photographed owners. All 43 coordinate matches were supported by pixels attributed to different owners. The corresponding reference arm added 99 correct owners, 57 with correct IDs, with 1,721 extras. The review froze 16 votes for the development feasibility check. [Fitting calibration sample](../../datasets/camera-relative/v1-training-calibration.json) · [Fitting-only gate replay](hybrid-training.json)

The development replay abstained on all 16 views. The strongest alignment in every view had at most three agreeing cell correspondences. Across frame-best hypotheses, 22 correspondences linked the same photographed owner and six reached its correct registered coordinate. The RGB-only build retained exactly V1's 480 correct positions, 651 extras and 183 exact photographed IDs. In the independent reference-registration arm, 4,941 additions contain 150 new correct owners and 23 with correct IDs, with 3,822 extras. Even with score-time alignment, typed F1 fell from 9.41% to 8.59%. The result rejects this alignment-and-admission rule for deployment on these examples. [Frozen development replay](hybrid-development.json)

### Can a neighboring edge choose a better chart?

The 16 RGB replays retained 49 final charts and 18 selected charts, with no alternate homography for a fixed chart ID. The only lateral cross-face join was on zigzag-wall. Its 13 projected edge segments already supplied the incumbent translation. The existing texture fit also uses RGB lines and a dilated wall mask in rectification. Rescoring those fitted observations as fresh evidence would not establish independent leverage.

Replay the pinned RGB texture offer generators on six archived selected unsplit walls. Seven distinct source-supported alternatives survive resampling, with four passing the archived fitter's proof thresholds. Because the original pre-appearance packet was temporary, this replay compares against the final incumbent and does not reproduce the archived pre-fit or cross-bank selection. Reassemble each of the four eligible replacements with all other charts fixed. The three no-op controls reproduce decoded positions, IDs and selected origins. All four replacements lose placements and add extras at the incumbent's fixed translation. A scored reference chooser keeps all three incumbents, with 106 correct positions, 50 photographed-owner hits, 48 exact photographed IDs and 202 extras. On zigzag-wall near-frontal, a chart that passes the local proof loses all 48 exact photographed IDs and adds 1,500 extras. No accepted cross-face join occurred in the seven assembled candidate and control builds. The outcome rejects this bank as a useful ranking test on these walls. It leaves independently observed corners and edges untested. [Source offer census](chart-candidate-summary.json) · [Decoded alternatives](chart-alternative-replay.json)

### Textured rulers, smooth faces and lighting

A textured patch can constrain the unit and phase of a perspective grid on its own visible plane. A different plane has a different projection, even when parallel. A neighboring plane can constrain it through a shared 3D edge or other independently observed contact. Copying pixel spacing between planes would introduce systematic scale and depth errors. A shadow is evidence of illumination and can coincide with an occlusion or a different surface. Its position alone does not establish a block or plane boundary.

The census uses reference full-cube faces with at least 64 visible pixels, groups them by signed plane, and follows touching same-plane visible cells. Terracotta and concrete proxy for smooth faces. Planks, bricks, and tiles proxy for textured anchors. The fitting fold has 2,739 smooth faces, of which eight are connected to a textured proxy on the same plane in one image. The primary and secondary folds have 2,291 and 921 smooth faces respectively, with zero such connections. Neither fold can test texture-to-smooth transfer with these material proxies. The producer's terracotta and concrete palettes also use those materials for the trim and accents. Its mixed palette includes both cherry planks and green terracotta. Search the existing captured mixed layouts for qualifying visible faces before considering a recapture. The census locates 16 primary development pairs with identical reference camera, world readback and raster labels and different screenshot RGB. [Fitting census](texture-census-train.json) · [Primary census](texture-census-development.json) · [Secondary census](texture-census-secondary.json) · [Pinned palette recipe](https://github.com/jeremyepling/unrenderer-dataset-creation/blob/c8e528a/training/visible-block-recipes-v1.json)

A separate recipe-selected coverage check finds an existing start for that evaluation. Take the first mixed-palette full-cube noon frontal and left pair per producer validation family, with no label-based selection. Across 16 images and eight families, 278 of 867 smooth faces share a signed plane with a textured proxy. Of those, 53 connect through visible unit cells across four images and ten directly touch a textured proxy. This confirms that current captures include the case. Coverage is too sparse in this small selection for an accuracy claim. [Coverage snapshot](../../datasets/camera-relative/mixed-coverage.json) · [Mixed palette census](texture-census-mixed.json)

Jeremy also suggested choosing the clearest visible face to identify a block. There are at least two sufficiently visible labeled faces for 915 of 3,584 eligible full-cube owners on the primary fold and 893 of 4,175 on secondary. This gives a cohort for a future reference grouping control. Compare maximum calibrated face evidence, one equal-weight score per face, and the current winning native patch for the same block. Use reference grouping first to isolate material accuracy and predicted grouping to verify that any gain survives reconstruction. Keep all visible faces available to check geometry and directional states even when one face supplies the ID. These counts establish potential coverage and do not measure an ID gain.

Twelve of the 32 development views use one of the smooth materials under this census. The matched-lighting replay uses the 16 primary noon and afternoon pairs with unchanged labeled geometry. All afternoon controls reproduced. With fixed weights and the usual independently fitted translations, noon to afternoon placement F1 changes from 22.97% to 23.15%, own positions from 141 to 137 and own-plus-ID from 20 to 33. One view accounts for the net ID gain. Nine pairs changed their score-time translation. Predicted rotation drifts by 0.59 degrees median and absolute depth at common per-owner foreground patches by 0.065 blocks median. Changes are only 1.64 to 4.50 mean absolute RGB units on the producer metric. This checks a mild lighting change and does not establish robustness to moving shadows. [Matched lighting replay](lighting-geometry.json)

The reference grouping test assigns patches to their labeled first-visible faces and owner. Using the same RGB material logits for all policies, it compares the strongest patch, the highest scoring pooled face, equal weighting of face predictions and weighting by that face's sampled area. The scores below include out-of-vocabulary owners and require at least four native samples per enrolled face. Geometry and grouping remain supplied by labels for this diagnostic.

| Cohort, full cubes with at least two sampled faces | Owners | Strongest patch | Strongest pooled face | Equal-weight face pooling | Sample-weighted face pooling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 911 | 209 | 238 | 248 | 255 |
| Secondary | 887 | 197 | 193 | 198 | 199 |

Pooling weakly improves on choosing one winning face in both cohorts. The primary gain does not repeat at the same size. Keep face-specific scores and test pooling after RGB-only ownership improves. This result does not support changing the material model or scaling its training. [Primary recognition control](multi-face-development.json) · [Secondary recognition control](multi-face-secondary.json)

## Next experiment and scaling gate

1. **Build a small coverage panel.** Select existing nonsealed images with clearly textured and smooth material on the same visible plane, at least two independently observed connected planes, and separate lighting pairs. Use different families for fitting and comparison. Include oblique, recessed, sparse-texture, and ordinary easy controls. The current folds cover the geometry pilot and do not cover that textured-anchor transfer question. Keep daytime lighting diagnostics separate from an eventual stronger shadow perturbation.
2. **Measure source proposal recall.** Keep the current calibrated dense depth and sparse V1 exports as fixed controls. Generate at most a few camera/lattice interpretations per disputed plane or neighbor pair. A measured textured patch can constrain phase and size on one plane. A seam from a different observation can tie two planes together in 3D. Save the incumbent, candidates, all source observations used to fit them, and independently held-out seam evidence. First run a reference chooser over actual builds to measure whether it can recover new photographed owners while retaining correctly placed neighbors.
3. **Test whether evidence can choose the right option.** When the proposal bank contains useful alternatives, compare depth-only ranking with the same bank scored using independently observed cross-face agreement. Keep an abstain outcome. Measure gains in exact photographed positions and IDs, extras at a comparable prediction budget, wrong-scale accepts, and previous correct blocks lost. Report family and angle breakdowns. Reject an exporter change if its pooled gain relies on one family, a translation refit, or extra false blocks.
4. **Fit only the component that has a diagnosed gap.** An oracle that helps while source ranking fails earns a small additive scorer trial. If the oracle has little headroom, repair proposal generation and metric depth first. A first learned geometry ablation would keep the stem, material scores and assembly fixed, train with one loss per visible owner for metric forward depth and an auxiliary local between-owner depth term, and compare against the frozen depth swap at matched extras. Use paired lighting as a geometry consistency check. Keep face-based ID pooling a separate ablation under predicted ownership.

The pilots use one seed, known capture dimensions, train-fixed camera intrinsics and upright views. Development families are held out from their matching fits. The numbers do not establish transfer to screenshots with new FOVs, different resource packs, or strong shadows. Hidden blocks and exact decorative states are outside these scores. No sealed examples were accessed.

### Final independent OCR review

The 60-minute Astra Medium review agreed with holding deployment and scale. It recommended running two independent geometry checks. For the sparse path, compare a frozen RGB-only extension of a textured plane grid with the same decoder without extension. Start with the ten directly touching smooth faces and report the wider connected set and family breakdown separately. Existing labels define the evaluation slice. Use a fixed alignment and score new correct owners, extras and previous correct owners lost. This tests the plane-ruler idea before fitting a learned ranking model.

For the dense path, the reviewer recommended comparing metric depth errors at identical native source samples across the two folds. The earlier winner-depth tables condition on different sets. The dense comparison can proceed independently of finding better chart candidates. If the residuals confirm the gap, isolate owner-balanced metric depth supervision first and test a neighbor term as a separate ablation. The lead adopts that ordering to distinguish the effect of the two objectives. The sparse chart failures do not delay the dense comparison. The multi-face and lighting replays do not change the material training decision. Scale after the source-only gain in exact photographed positions and IDs repeats across families at a comparable extras budget.

## Reproduction

Use an active PyTorch environment for native fits and scoring, the pinned local ONNX runtime for archived Appearance Grid and depth inference, and fresh private output directories.

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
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
python -m evaluation.calibrated_depth_pilot --root $root --train $train --development $dev --baseline runs/camera-pilot/baseline.pt --challenger runs/camera-pilot/camera.pt --train-cache runs/camera-pilot/source-depth-train --development-cache runs/camera-pilot/v1-full --out runs/camera-pilot/calibrated-depth.json
python -m evaluation.calibrated_depth_support --root $root --development $dev --baseline runs/camera-pilot/baseline.pt --challenger runs/camera-pilot/camera.pt --calibration runs/camera-pilot/calibrated-depth.json --development-cache runs/camera-pilot/v1-full --atlas $atlas --out runs/camera-pilot/calibrated-depth-support.json
$secondary = 'datasets/camera-relative/secondary.json'
& $scorePython -m evaluation.cache_source_depth --root $root --snapshot $secondary --legacy ../../minecraft-image-reconstruction --runtime "$shared/runtime" --out runs/camera-pilot/source-depth-secondary
python -m evaluation.secondary_depth_check --root $root --train $train --primary $dev --secondary $secondary --baseline runs/camera-pilot/baseline.pt --challenger runs/camera-pilot/camera.pt --calibration runs/camera-pilot/calibrated-depth.json --cache runs/camera-pilot/source-depth-secondary --atlas $atlas --out runs/camera-pilot/secondary-depth-atlas.json
python -m evaluation.v1_chart_depth_audit --root $root --development $dev --legacy ../../minecraft-image-reconstruction --replay runs/camera-pilot/v1-full --checkpoint runs/camera-pilot/camera.pt --calibration runs/camera-pilot/calibrated-depth.json --ownership runs/camera-pilot/v1-ownership.json --out runs/camera-pilot/v1-chart-depth.json
$calibration = 'datasets/camera-relative/v1-training-calibration.json'
& $scorePython -m evaluation.v1_control --root $root --train $train --development $calibration --legacy ../../minecraft-image-reconstruction --runtime "$shared/runtime" --atlas $atlas --calibration --out runs/camera-pilot/v1-train-calibration
$hybrid = @('--root',$root,'--train',$train,'--baseline','runs/camera-pilot/baseline.pt','--challenger','runs/camera-pilot/camera.pt','--legacy','../../minecraft-image-reconstruction','--runtime',"$shared/runtime",'--calibration','runs/camera-pilot/calibrated-depth.json','--depth-arm','v1_global_affine')
python -m evaluation.v1_hybrid_pilot @hybrid --development $calibration --cohort training --minimum-votes 4 8 16 --replay runs/camera-pilot/v1-train-calibration --out runs/camera-pilot/hybrid-training.json
python -m evaluation.v1_hybrid_pilot @hybrid --development $dev --minimum-votes 16 --replay runs/camera-pilot/v1-full --out runs/camera-pilot/hybrid-development.json
foreach ($cohort in 'train','development','secondary') {
    python -m evaluation.texture_anchor_census --root $root --snapshot "datasets/camera-relative/$cohort.json" --out "runs/camera-pilot/texture-census-$cohort.json"
}
python -m evaluation.freeze_mixed_texture_coverage --root $root --producer ../../unrenderer-dataset-creation --out runs/camera-pilot/mixed-coverage.json
python -m evaluation.texture_anchor_census --root $root --snapshot runs/camera-pilot/mixed-coverage.json --out runs/camera-pilot/texture-census-mixed.json
python -m evaluation.lighting_pair_geometry_audit --root $root --development $dev --baseline runs/camera-pilot/baseline.pt --challenger runs/camera-pilot/camera.pt --census experiments/camera-relative/texture-census-development.json --prior runs/camera-pilot/calibrated-depth.json --out runs/camera-pilot/lighting-geometry.json
foreach ($cohort in 'development','secondary') {
    python -m evaluation.multi_face_material --root $root --snapshot "datasets/camera-relative/$cohort.json" --checkpoint runs/camera-pilot/baseline.pt --out "runs/camera-pilot/multi-face-$cohort.json"
}
& $scorePython -m evaluation.v1_chart_alternatives --atlas $atlas --legacy ../../minecraft-image-reconstruction --runtime "$shared/runtime" --replay runs/camera-pilot/v1-full --out runs/camera-pilot/chart-candidates.json
python -m evaluation.v1_chart_alternative_replay --root $root --snapshot $dev --atlas $atlas --legacy ../../minecraft-image-reconstruction --runtime "$shared/runtime" --replay runs/camera-pilot/v1-full --candidates runs/camera-pilot/chart-candidates.json --work runs/camera-pilot/chart-replays --out runs/camera-pilot/chart-alternative-replay.json
```
