# Wider camera search and a source texture ruler

**Round outcome.** The hour ended at the scheduled cutoff. The geometry comparisons establish useful screenshot-only camera and scale evidence. The strongest typed scale gain is concentrated in one family, and the wide-distance gate misses most owners. The CUDA checks show that the initial 800-update fitting budget was too short. They also identify owner-consistent vote selection as the clearest next test. The experiment branch leaves the product predictor and training entry point unchanged. [Four-image fitting and GPU audit](PILOT_FIT.md) · [Five-hour strategy and promotion gates](STRATEGY.md)

The preceding [Front 100 transfer](../front100-pretrained-transfer/RUN.md) improved camera orientation with MoGe, but 23 of 24 refinements hit a pitch limit. More than 81% of true visible block centers were beyond the learned depth calibration's far end. Supplying both true rotation and true center depth raised correctly placed photographed owners from 105 to 10,089. This hour tests two screenshot-only changes to those measured bottlenecks.

## Frozen comparison

- Use [24 new archived layouts](../../datasets/front100-ruler/full-noon.json), two per family among 12 nonsealed Front 100 train and validation families. Select the lowest salted frame-ID hashes after excluding all layouts in the previous Front 100 panel and the eight earlier targeted nonsealed cases. These are new layouts within repeated archive families. They are outside the original reader fitting families and do not constitute new-family confirmation relative to the last Front 100 round.
- The baseline uses the same frozen MoGe orientation search, depth model and affine conversion as the prior experiment. The wider bank keeps every old orientation, adds yaw offsets from −30° to +30° and absolute pitch from −12° to +44°, and retains the original score, profiles and minimum evidence margin. The ruler tests projected one-block texture geometry as a metric depth anchor in camera coordinates. A ruler abstention keeps the exact incumbent depth field.
- Run baseline, wider pose alone, ruler alone and both. Pose selection and the ruler depth field are computed independently from source evidence. All four arms share the V2 foreground, confidence and material logits and V4 camera-space center rays. The decoder and registration policy are unchanged. The score permits an arbitrary whole-build translation and also compares a common source-ranked output count with each arm's unfiltered translation fixed.
- First measure actual photographed blocks placed and named at their own coordinates. Report ordinary and common-count results, misses, extras, camera error, depth error and gains or losses by family. Count every geometry abstention in its arm. Record acceptance and error on the accepted subset separately. Keep source-only results distinct from all reference diagnostics.

Snapshot SHA-256 `83b91b130c77d0d22c34562108e367ef18fcf807d81ad8442a9836235251149a`.

The hour uses archived RGB, saved model checkpoints and local CPU inference. It does not access sealed examples or open Minecraft.

Older ruler trials show why the gate matters. A whole-sprite atlas could strongly match a grid at twice the correct pitch with zero exact face IDs, and a forced ruler recovered scored coordinates without recovering the corresponding photographed owners. The present test measures absolute metric error, acceptance, and decoded photographic ownership separately. [Archived boundary and harmonic measurements](https://github.com/jeremyepling/minecraft-image-reconstruction/blob/experiment/floating-boundary-atlas-rulers/benchmark/reviews/floating-boundary-atlas-rulers/README.md)

## Checkpoint 1: widen the pose search

Measured on the 24 new layouts with the original affine depth. The wider bank supplied the selected pose in 23 images, and 23 images had lower rotation error. Median geodesic error fell from **14.70° to 3.48°** and mean error from 15.41° to 3.84°. Mean absolute yaw error fell from 9.32° to 2.86° and pitch error from 10.13° to 2.01°. These are comparisons with archived reference poses after screenshot-only selection.

| Scoring | Pose | Visible coordinate hits | Missing coordinates | Extras | Photographed owners placed | Photographed owners placed with the right ID |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Legacy | 3,383 | 39,634 | 11,233 | 145 | 10 |
| Ordinary | Wide | 4,179 | 38,838 | 9,772 | 206 | 15 |
| Equal outputs per image | Legacy | 3,300 | 39,717 | 10,596 | 144 | 10 |
| Equal outputs per image | Wide | 4,175 | 38,842 | 9,721 | 206 | 15 |

There are 43,017 visible reference coordinates. Ordinary position F1 rose from 11.74% to 14.67%. Ordinary coordinate intersections kept 1,860 previous hits, lost 1,523 and gained 2,319. Photographic ownership requires the source pixels that actually depict an owner to place that same block. By that criterion, the wide arm kept 42 previously placed owners, lost 103 and gained 164. It kept two of ten photographed correctly typed owners, lost eight and gained thirteen. Every family emitted fewer ordinary extras, but only six families gained photographed owner placements, five lost them, and one was even. Removing skybridge changes the pooled correctly typed gain from +5 to −1. The two validation families jointly moved from seven to six correctly placed owners and from three to two correctly typed owners.

The legacy depth field covered 40,498 photographed owners. Mean absolute center-depth error was **41.72 blocks**, signed error was −41.49 blocks and 124 owners were within half a block. Improving orientation made the geometry control more useful for testing depth and did not establish an improvement in exact typed reconstruction across families. [Per-frame scores](pose-only.json) · [unchanged source-cache provenance](cache.receipt.json)

The independent Astra Medium checkpoint favored a narrow two-scalar reference replay while source charts finished. It asked whether a scalar restores nearby ordering and reduces far-range error, whether the same owner improvements survive a common prediction budget, and whether benefits hold across families. It also favored checking whether reference targets can round-trip on the four fitting images before concluding that weak fitting was a capacity or optimizer problem. [Pilot fit audit](PILOT_FIT.md) · [Strategic assessment](STRATEGY.md)

## Checkpoint 2: reference-only metric depth

Two fits each receive one number per image from the real photographed owners. One adjusts the frozen inverse-depth intercept. The other multiplies the original depths by the median true-to-predicted owner depth ratio. Both use the same 40,498 sampled owners, wide source pose, predicted rays, source foreground and IDs, and voxel winner rule. The multiplier ranges from 0.526 to 3.917 with median 1.750. Neither method can deploy with its reference-fitted value.

| Depth input with wide source pose | Mean absolute depth error | Owners within half a block | Ordinary photographed owners / exact IDs | Ordinary extras | Common-count photographed owners / exact IDs | Common-count extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen affine | 41.72 | 124 | 206 / 15 | 9,772 | 196 / 14 | 8,064 |
| Reference inverse intercept | 14.75 | 2,058 | 872 / 60 | 67,500 | 649 / 53 | 9,303 |
| Reference multiplier | 2.37 | 10,961 | 2,996 / 149 | 46,184 | 1,089 / 68 | 7,657 |

The multiplier reduces depth error from 38.06 to 1.40 blocks in the 33–64 range and from 54.67 to 4.02 in the 64–96 range. It preserves the existing 70.32% correct ordering for 3.82 million owner pairs whose true depths differ by half to one block. No foreground patch hits the new distance clip in that arm. The inverse-intercept arm requires a positivity bound on nine images, clips 6,625 patches at the far end, and ties 25,744 nearby-depth pairs compared with 1,011 for the control and multiplier.

At common count, the multiplier adds 984 correctly placed photographed owners and loses 91. For exact named owners it adds 63 and loses nine. Ten families improve in owner placements, one is even and skybridge regresses from 34 to 26. The pooled owner gain remains +512 without gabled hall, the highest owner-gain family. The pooled typed-owner gain remains +32 without arcade, the highest typed-owner-gain family. The multiplier raises overall placement F1 from 14.67% to 16.15% at that budget and leaves overall typed coordinate F1 at about 1.15%. The output budget helps distinguish a real ownership gain from the unconstrained arm's large expansion.

**Measured implication.** Better global scale can preserve useful local ordering and recover some exact placements with this decoder. Mean depth alone would miss the extra-block explosion. Even with scale supplied, 68 of 43,017 visible blocks are both placed and named from their own pixels at the common budget. Evidence for predicting the scale from RGB and the remaining gaps in local geometry, placement selection and recognition are separate questions. This oracle compares two scalar mappings and grants truth. [Per-family, range and constraint diagnostics](scale-oracle.json)

## Texture-ruler factorial

The screenshot-only ruler used frozen archived texture charts, projected full-cell sizes and independent source confidence checks to adjust the inverse-depth intercept before assembly. It accepted eight of 24 images. Ten abstained on the predeclared absolute intercept change bound, five lacked sufficient independent support, and one had disagreeing chart estimates. The 16 abstentions replayed the exact affine builds.

| Pose and depth | Ordinary coordinate hits | Ordinary photographed owners / exact IDs | Ordinary extras | Common-count coordinate hits | Common-count photographed owners / exact IDs | Common-count extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy + affine | 3,383 | 145 / 10 | 11,233 | 3,246 | 142 / 10 | 9,896 |
| Wide + affine | 4,179 | 206 / 15 | 9,772 | 4,124 | 204 / 15 | 9,018 |
| Legacy + source ruler | 3,714 | 407 / 26 | 13,926 | 3,077 | 294 / 15 | 10,065 |
| Wide + source ruler | 4,853 | 628 / 35 | 12,228 | 4,134 | 466 / 24 | 9,008 |

The analysis uses a common count across all four arms and therefore has a different cap from the pose-only or scalar comparisons. For wide pose at that budget, the ruler gained 293 photographed owner placements and lost 31. It kept 13 correctly named owners, gained 11 and lost two. The exact owner-ID increase of nine falls to five when leaving out either arcade or bell tower, the largest contributing families at +4 each. Correct typed coordinates, which can include a wrong source owner, fell by 19. On the four archive validation views, the wide-pose comparison increases photographed owners from six to 29, with two exact named owners on either side.

The eight accepted images cover 3,500 of 40,498 depth-scored photographed owners. Depth MAE is 10.06 → 1.65 blocks there, and half-block accuracy improves from 124 to 774 owners. The 16 abstained images account for 36,998 owners with 44.71-block MAE. Overall MAE moves 41.72 → 40.99. The combined source arm adds 2,456 extras over wide pose at its natural threshold. This supports the usefulness of some source metric anchors and a capped wide-pose/ruler challenger. The gains are too small in typed accuracy and too limited in depth and family coverage for promotion. The tested source correction adjusts an inverse-depth intercept. The stronger reference multiplier is a distinct hypothesis.

The source chart producer took 1,549 CPU wall seconds for 81 charts on 24 images. The cached factorial took 139 seconds, including about 18 seconds of source replay and 121 seconds of scoring. Charts use the pinned archived runtime. [Source chart provenance](charts.receipt.json) · [Compact factorial receipt](factorial.json)

### Reference-only validation of emitted charts

The chart audit assesses the same visible ray on a full-cube reference face after requiring signed-normal agreement. It uses the dominant physical plane and measures owner-weighted metric depth. Of 81 emitted charts, 70 were evaluable on textured support and 41 passed the frozen metric measurement rule. Among 36 source-eligible charts, 32 passed. Some charts exhibited double- or triple-pitch signatures. No reference chart was used to change prediction.

A chart that provides good evidence on one plane can fail the frame-level rule. Rejected frames contain 18 good textured charts, and nine of the ten frames that exceeded the inverse-intercept shift bound have at least one. In the first arcade frame, 1,421 signed-face owners were within half a block and median center-depth error was 0.049 blocks. The rule still abstained because the implied intercept change was too large. The evidence supports testing whether a rank-preserving multiplier can use those anchors on a fresh panel. It does not authorize loosening the intercept threshold on this panel. The audit sees emitted charts only. [Reference chart audit](chart-validation.json)

### Source-only calibration formula replay

On the already-scored panel, keep the eight original acceptances, chart representatives, witness pixels, wide pose and decoder fixed. For each accepted chart, take the median ratio of its metric block-center depth to the affine depth at the same source witness. Take the median of those chart ratios and multiply the affine map once. The 16 abstentions reproduced exactly. This is an exploratory choice of formula after the reference result, with the source gate unchanged.

| Depth with wide pose | Ordinary photographed owners / exact IDs | Ordinary extras | Common-count photographed owners / exact IDs | Common-count extras |
| --- | ---: | ---: | ---: | ---: |
| Affine | 206 / 15 | 9,772 | 204 / 15 | 9,072 |
| Source inverse intercept | 628 / 35 | 12,228 | 468 / 24 | 9,060 |
| Source multiplier | 611 / 42 | 10,984 | 523 / 40 | 8,895 |

Among the eight accepted images, the multiplier reduces MAE over the 2,210 photographed owners not sampled at any witness center from 1.92 to 1.64 blocks versus the intercept. It improves half-block recovery for those owners from 437 to 655. At equal count it adds 252 photographed placements, loses 197, adds 22 correctly named owners and loses six. Arcade contributes all 16 net additional correctly named owners versus the intercept. It contributes 20 of the net 25 versus affine. At natural size the multiplier emits fewer extras than the intercept and still emits 1,212 more than affine.

**Decision.** Carry a source multiplier as a challenger, alongside the affine and original intercept controls. Keep all three experimental. Test broad-distance calibration and an independent guard on new families before claiming transfer. The result gives a concrete alternative to loosening the old inverse-intercept guard. Source support and independent verification remain necessary because fitted scale can be wrong and exact typed gains are concentrated. [Matched multiplier receipt](multiplier.json)

## Reproduction

Replay from this branch in an installed checkout with the pinned archive and local weights listed in the receipts. All outputs below use worktree-private paths. The chart producer uses the cached ONNX/OpenCV runtime. The scorer and diagnostics use the saved PyTorch environment.

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$archive = '../../minecraft-image-reconstruction'
$fixtures = '../../workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3'
$runtime = '../../workspace/artifacts/reconstruction-fixtures/runtime'
$snapshot = 'datasets/front100-ruler/full-noon.json'
$out = 'runs/front100-ruler'
$torch = "$archive/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe"
$onnx = 'C:/Users/jerem/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'

& $onnx -m evaluation.cache_front100_vision --fixture-root $fixtures --snapshot $snapshot --legacy $archive --runtime $runtime --out "$out/cache"
& $onnx -m evaluation.texture_metric_scale --fixture-root $fixtures --snapshot $snapshot --legacy $archive --runtime $runtime --atlas "$fixtures/atlas" --out "$out/charts"
& $torch -m evaluation.front100_camera_ruler --fixture-root $fixtures --snapshot $snapshot --cache "$out/cache" --pose-only --out "$out/pose-only.json"
& $torch -m evaluation.front100_camera_ruler --fixture-root $fixtures --snapshot $snapshot --cache "$out/cache" --charts "$out/charts" --out "$out/factorial.json"
& $torch -m evaluation.front100_ruler_scale_oracle --fixture-root $fixtures --snapshot $snapshot --cache "$out/cache" --pose-receipt "$out/pose-only.json" --out "$out/scale-oracle.json"
& $torch -m evaluation.front100_ruler_chart_validation --fixture-root $fixtures --snapshot $snapshot --cache "$out/cache" --charts "$out/charts" --ruler-scores "$out/factorial.json" --out "$out/chart-validation.json"
& $torch -m evaluation.front100_ruler_multiplier --fixture-root $fixtures --snapshot $snapshot --cache "$out/cache" --charts "$out/charts" --factorial-receipt "$out/factorial.json" --out "$out/multiplier.json"
```

The reference scalar command pins the delivered pose-only receipt, including its elapsed time. Use the archived copy of that receipt as its input when replaying. The source caches and labels consumed by the comparison are fingerprinted in the receipts. The Front 100 comparisons use frozen checkpoints. The separate CUDA budget experiments on the original tiny dataset are documented in [the fitting audit](PILOT_FIT.md).

### Score from existing caches

Use the saved `cache` and `charts` directories directly when only the scorer or worker count changes. Run from the scorer checkout with the same `$torch`, `$fixtures`, `$snapshot` and environment settings above. The example uses the previous experiment's private artifacts and writes a fresh result in the current checkout.

```powershell
$previous = '../camera-relative/runs'
& $torch -m evaluation.front100_camera_ruler --fixture-root $fixtures --snapshot $snapshot --cache "$previous/front100-ruler/cache" --charts "$previous/front100-ruler/charts" --camera-run "$previous/camera-pilot" --workers 4 --out 'runs/ruler-throughput/factorial.json'
```

The scorer checks that both receipts cover the frozen snapshot and validates the RGB, fields and chart hashes per frame. Each CPU worker uses one PyTorch thread. Results follow frozen snapshot order, with the worker count and timings recorded in the new receipt. Use `--workers 1` for a sequential replay.


Several diagnostic replays pin the byte hashes of the original cache and score receipts, including recorded timings. Use the original worktree-private products in `runs/front100-ruler` for exact replay. A new end-to-end timing capture gets new receipt hashes. The saved snapshot and exact score receipts use Windows CRLF bytes. The pinned source ruler code hash is for LF source. Checkout conversion can alter the raw digest without changing JSON values or code behavior.

## Final independent review and disposition

The Astra Medium OCR reviewer prioritized testing the grouped vote rule with both source groups and the same reference groups. The two groupings must use the same reducer. It added a simpler control that keeps independent voxel candidates and pools categorical ID support within each voxel. This measures how much improvement actually requires segmenting owners. Track false merges between same-material owners, splits, abstentions, and preservation of previously correct photographed blocks. Earlier learned affinity scores use another reducer and do not estimate how the new reducer will perform.

The reviewer supported a prespecified, family-held-out training-budget check using unchanged data and model settings, several saved checkpoints and a second seed where affordable. The tiny integer curve shows a useful change in budget through 8,000 steps and no selected-owner gain at 16,000. Four fitting images cannot establish a population learning curve. Keep source scale formulas and gate fixed until a new-family test. The reviewer agreed that the measured source-only quality and owner preservation should determine promotion. Device utilization helps set a compute plan.

The final recommendation incorporates the simpler voxel-voting control before adding a new owner model. Require a prospective source-only lift at comparable extras on independent families. The archive chart generator supplied a frozen comparator and is not a production dependency. Existing source camera, normal, depth and material baselines remain comparison arms. No production changes or sealed evaluation were made.
