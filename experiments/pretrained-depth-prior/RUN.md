# Pretrained depth evidence for visible block placement

**Decision. Carry frozen depth plus MoGe camera refinement as a standalone-build challenger.** It wins the four-cell development comparison. The test does not support an in-place replacement, the small fitted depth residual, or a larger training run. The current product branch has no deployment change.

The question is whether a small Minecraft-specific geometry head can turn a frozen Depth Anything V2 map into more exact visible placements. This follows the [camera-relative pilot](../camera-relative/RUN.md), where directly substituting the archived model's relative-depth field improved position F1 while increasing false placements. The runtime comparison remains experimental.

An older V1 result reinforces the need to measure the consumer. Depth Anything 3 improved a reference-assisted same-facing wall order probe from 90.82% to 97.73% against Depth Anything V2. Replacing the entire V1 map still lost 1,004 net correct output coordinates and lowered placement F1 on both reported follow-up splits. This round uses the pinned local V2 field, the simpler competitor already measured on these screenshots. [Archived Front 100 pretrained cue pilot](https://github.com/jeremyepling/minecraft-image-reconstruction/blob/fdade28/benchmark/reviews/front100-pretrained-pilot/README.md)

## Matched design and decision criteria

Train two small residual depth heads with the same initialization, frozen RGB features, owner-balanced supervision, fitting images and update order. One head can also see a frozen Depth Anything V2 depth map. The control receives zero in the added channel. Both arms keep the existing camera pose estimate, ray, foreground, material evidence and voxel decoder fixed. Retain unmodified camera depth and the previous training-only affine conversion of the archived map as separate baselines.

- Fit on the 48 frames from 24 families in the [training manifest](../../datasets/camera-relative/train.json). Compare on the [primary fold](../../datasets/camera-relative/development.json) and [secondary fold](../../datasets/camera-relative/secondary.json), with 16 frames and eight disjoint families each. No sealed examples enter the loop.
- Measure metric error on identical supported photographed-owner samples. Track half-block accuracy, median absolute error, signed bias, and ordering on owner pairs separated by 0.5 to 1 block.
- Score decoded positions, exact position and ID, photographed owners, misses and extras. Track the full outputs and a common prediction-count comparison on the same frames. Hold the unfiltered arm's translation fixed when comparing its filtered outputs. Same-budget scores compare counts of predictions, so extras still depend on how many predictions are correct.
- A better depth loss is insufficient to scale. Look for consistent gains in exact photographed owners and IDs at a comparable extras budget across both folds and more than one family. A gain only under independently refit translations or an oracle stays diagnostic. An improvement in depth without a placement improvement warrants locating the decoder failure before further fitting.
- When a depth-input gain survives decoding, test whether source normals add independent evidence. For normals, judge geometry such as a change of facing or a step between parallel planes before adding more model heads.

```mermaid
flowchart LR
    A[One screenshot] --> B[Frozen RGB reader]
    A --> C[Frozen Depth Anything V2]
    A --> D[Frozen MoGe-2]
    B --> E[Foreground, material, center rays and pose]
    C --> F[Relative depth converted to blocks]
    B --> G[Small fitted residual comparison]
    F -. Prior arm .-> G
    F --> H[One-pass local depth comparison]
    D --> H
    B --> P[RGB or normal-refined camera]
    D -. Pose challenger .-> P
    E --> I[Round, combine votes and assign IDs]
    F --> I
    G --> I
    H --> I
    P --> I
```

The two depth trials offer alternative fields to the same voxel consumer. The frozen affine-only arm bypasses both. Minecraft labels train the small heads and grade the decoded output after source choices are fixed.

## Frozen normal-map preflight

The archived Appearance Grid maps already exist for the primary cohort. Compare the angular jump in MoGe-2 normals and the magnitude of the Depth Anything V2 inverse-depth jump at the same adjacent native sample locations. Visible face labels supply geometric classes for grading only. No model was fitted for this check.

| Candidate boundary against same-plane pairs | Positive pairs | MoGe normal jump AUC | Depth Anything jump AUC |
| --- | ---: | ---: | ---: |
| First-hit facing changes | 42,444 | 0.908 | 0.679 |
| First-hit changes between parallel planes | 6,575 | 0.820 | 0.889 |

The same-plane comparison has 804,109 pairs. Across 431,510 visible samples, signed normal error is 6.32° median and 36.54° at the 90th percentile. These pixel pairs are correlated within 16 views. The result supports MoGe-2 as a complementary cue for facing changes. It does not establish that a boundary belongs to one block, that the neighboring planes join at one lattice point, or that the normals improve a decoded build. [Fixed normal and depth field audit](normal-audit.json)

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
python -m evaluation.pretrained_normal_audit --root 'D:/MinecraftDatasets/visible-block-training-v1' --snapshot datasets/camera-relative/development.json --replay runs/camera-pilot/v1-full --out runs/pretrained-cues/normal-audit.json
```

## Matched depth-head result

Both 241-parameter pointwise heads use frozen camera outputs, native patch RGB summaries and foreground confidence. They predict a metric adjustment to the camera reader's forward depth and start at exactly zero adjustment. A training-only affine conversion supplies the extra channel in the prior arm. Supervise with Smooth L1 in blocks, equally weighted by photographed owner over baseline-foreground patches. Use seed 17, shuffle seed 17, 20 epochs and 960 Adam updates per arm. Both arms used one CPU thread. Owner-weighted fitting loss ended at 3.241 for RGB control and 2.565 for RGB plus the depth prior. [Training receipt](depth-heads.receipt.json)

| Fold and depth source | Common-sample median error, blocks | Near-pair order | All placement F1 | All own pos / own pos + ID | All extras | Same output count own pos / own pos + ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary · frozen RGB depth | 3.45 | 53.4% | 23.15% | 137 / 33 | 7,614 | 135 / 33 |
| Primary · frozen V1 affine | 2.71 | 73.3% | 26.56% | 257 / 35 | 9,207 | 230 / 32 |
| Primary · fitted RGB control | 3.88 | 53.6% | 20.63% | 77 / 21 | 11,299 | 57 / 16 |
| Primary · fitted RGB + depth | 3.20 | 64.2% | 23.59% | 166 / 23 | 12,426 | 106 / 13 |
| Secondary · frozen RGB depth | 4.87 | 54.6% | 22.06% | 222 / 28 | 7,576 | 222 / 28 |
| Secondary · frozen V1 affine | 3.56 | 70.1% | 26.82% | 264 / 52 | 8,454 | 234 / 47 |
| Secondary · fitted RGB control | 3.50 | 55.6% | 20.26% | 140 / 7 | 10,871 | 100 / 3 |
| Secondary · fitted RGB + depth | 3.20 | 64.2% | 25.39% | 279 / 49 | 12,046 | 201 / 41 |

The prior helps the fitted head beat its matched RGB control on common-sample depth error and unfiltered placements in both folds. It also beats the control on secondary exact photographed IDs under equal output count. On primary this equality control yields three fewer exact photographed IDs. At equal output count, the prior trails the simpler frozen V1 affine in both folds on photographed positions and IDs. The secondary prior head reduces median metric error relative to the affine but falls behind on near-pair ordering and exact typed reconstruction. This is the main reason to investigate vote fragmentation and test normal maps for a distinct geometry task. [Paired per-family depth and decoded metrics](depth-scores.json)

At equal output count, the prior head improves the exact photographed ID count against its RGB control in three of eight primary families and seven of eight secondary families. Against frozen affine it improves one primary and two secondary families. This is a test of one small pointwise correction with the RGB backbone and placement consumer fixed. It does not measure the ceiling of learned geometry or the benefit of end-to-end fine-tuning.

The common-depth diagnostic enrolls the identical 4,305 and 5,218 photographed owners across the corresponding fold's arms. Near ordering uses a true forward-depth gap of 0.5 to 1 block. Every frozen RGB and frozen affine frame reproduced its previous metrics. All filtered scores retain their arm's original unfiltered translation. The equal-extras rows in the receipt use reference labels to choose a prefix of a source-ranked list. They provide a diagnostic only. The frozen affine also beats the learned prior there on exact photographed IDs in both folds.

### Where the depth gain goes

Trace every valid photographed patch through the original decoder's rounding anchor and fixed output translation. The learned depth-prior head increases the median within-owner depth MAD from 0.160 to 0.218 blocks on primary and from 0.132 to 0.203 on secondary, relative to frozen affine. The typical owner goes from five to six distinct XYZ votes on primary and from four to five on secondary. The residual offers at least one correct coordinate vote for 386 of the 4,305 primary owners, down from 662 under affine. Secondary moves from 664 to 737 of 5,218. A fitted metric correction changes both local consistency and the available candidate positions.

As a labeled diagnostic, preserve every unlabeled foreground vote and collapse each real photographed owner's known votes to a median 3D center. Select its strongest original material patch and run the same voxel conflict policy at fixed alignment. For the prior, extras drop from 12,426 to 3,684 on primary and from 12,046 to 3,908 on secondary. Own positions drop from 166 to 74 and from 279 to 184, respectively. Exact photographed IDs move from 23 to 9 and from 49 to 54. The median often discards a correct mode. This tests one aggregation rule with true groups supplied and cannot bound stronger screenshot-derived grouping methods. [Common-owner vote audit and reference grouping](vote-spread.json)

### Reproduce the paired fit and score

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$data = 'D:/MinecraftDatasets/visible-block-training-v1'
$snapshots = 'datasets/camera-relative'
$prior = 'runs/camera-pilot'
$out = 'runs/pretrained-cues'
$common = @('--root',$data,'--baseline',"$prior/baseline.pt",'--challenger',"$prior/camera.pt",'--calibration',"$prior/calibrated-depth.json")
python -m training.depth_prior_pilot @common --snapshot "$snapshots/train.json" --train-cache "$prior/source-depth-train" --epochs 20 --seed 17 --shuffle-seed 17 --out "$out/depth-heads.pt"
python -m evaluation.depth_prior_pilot @common --train "$snapshots/train.json" --primary "$snapshots/development.json" --secondary "$snapshots/secondary.json" --primary-cache "$prior/v1-full" --secondary-cache "$prior/source-depth-secondary" --secondary-control "$prior/secondary-depth.json" --head-checkpoint "$out/depth-heads.pt" --out "$out/depth-scores.json"
python -m evaluation.depth_prior_vote_spread --root $data --camera-run $prior --scores "$out/depth-scores.json" --heads "$out/depth-heads.pt" --out "$out/vote-spread.json"
```

## Complementary pretrained cues at visible plane boundaries

The useful role for MoGe here is selecting where local depth evidence can be shared. Fit four matched three-class linear scorers on the same 89,222 sampled adjacent pairs from 48 fitting images. The input measures color changes, normalized depth-map jumps and angular normal changes. Each scorer gets identical capacity and uses zeros for unavailable features. Supervision separates first-visible samples on the same signed plane, a change of facing, and a step between parallel planes. Held-out analysis uses the true visible foreground only as the grading population. The source scorer itself only consumes RGB and the optional maps.

| Fold and input | Same-plane pairs accepted | Facing-change AUC | Parallel-plane-change AUC | False accepts across facing / parallel changes |
| --- | ---: | ---: | ---: | ---: |
| Primary · RGB | 60.5% | 0.875 | 0.905 | 7.4% / 5.3% |
| Primary · RGB + depth | 62.0% | 0.870 | 0.943 | 9.5% / 3.7% |
| Primary · RGB + normals | 66.0% | 0.920 | 0.903 | 6.6% / 7.5% |
| Primary · RGB + both | 69.8% | 0.909 | 0.940 | 10.0% / 4.5% |
| Secondary · RGB | 48.4% | 0.813 | 0.867 | 9.2% / 5.6% |
| Secondary · RGB + depth | 51.8% | 0.830 | 0.926 | 10.4% / 4.3% |
| Secondary · RGB + normals | 58.2% | 0.890 | 0.866 | 7.8% / 9.1% |
| Secondary · RGB + both | 62.9% | 0.887 | 0.921 | 10.4% / 6.6% |

Thresholds target a 5% false-join rate among fitting boundaries and stay fixed on evaluation. The combined head accepts more useful same-plane links and also admits more false links under several comparisons. AUC describes ranking, and the threshold still needs to earn its place at the placement consumer. The cue roles differ consistently by boundary type. The next decoder check lets the scores share local depth evidence only across immediate foreground neighbors, with a bounded correction. It will test whether better boundary evidence actually protects or improves exact placements.

More than 91% of the held-out same-plane neighbor pairs are inside one photographed owner. Across different materials on the same plane, RGB plus both maps retained 825 of 4,120 links on primary and 956 of 4,652 on secondary, compared with 572 and 455 for RGB. For same-material links between different owners, the RGB-plus-normals arm was best on both folds, at 56.2% and 43.9% retention. No direct smooth-to-textured links qualifying for the material proxies occurred in these folds. The aggregate gain neither measures ruler transfer over a smooth face nor guarantees that links between separate blocks improve. [Continuity model and held-out strata](plane-continuity.json)

Use the pinned cached runtime with Python 3.12 to infer MoGe fields and the PyTorch environment for the small classifier. Existing primary normal maps come from the archived replay. The fresh private caches add 48 training and 16 secondary maps, with one ONNX inference per screenshot and all raster/model hashes in the receipts. The split-guard check changed between the two cache runs. Numerical preprocessing is identical. [Training normals](normal-cache-train.receipt.json) · [Secondary normals](normal-cache-secondary.receipt.json)

```powershell
$legacy = '../../minecraft-image-reconstruction'
$runtime = '../../workspace/artifacts/reconstruction-fixtures/runtime'
foreach ($fold in 'train','secondary') {
    & $scorePython -m evaluation.cache_pretrained_normals --root $data --snapshot "$snapshots/$fold.json" --legacy $legacy --runtime $runtime --threads 2 --out "$out/normal-cache-$fold"
}
python -m evaluation.pretrained_plane_continuity --root $data --train "$snapshots/train.json" --primary "$snapshots/development.json" --secondary "$snapshots/secondary.json" --train-depth "$prior/source-depth-train" --secondary-depth "$prior/source-depth-secondary" --train-normals "$out/normal-cache-train" --secondary-normals "$out/normal-cache-secondary" --primary-replay "$prior/v1-full" --out "$out/plane-continuity.json"
```

## 20-minute independent OCR review

The Astra Medium reviewer recommended a decoder intervention before training another metric head. The next test keeps the frozen V1 affine field, foreground, material, RGB pose, center rays, strongest-patch anchor and original registration. Both comparison arms use the same frozen MoGe normals for plane projection. Only one also uses normals to decide which immediate neighbors probably share a plane. Project a neighbor's block-center depth onto the recipient ray, aggregate the proposals once, and cap the movement at half a block. No connected-component merge or downstream iteration is involved. A separately labeled reference-plane gate uses the same projection rule to diagnose this one update.

The reviewer flagged that a visible face and its block center are separated by half a block for unit cubes. Decorative faces can have different offsets even when their visible planes coincide. Score cube and decorative owner-candidate changes separately. If the reference gate offers little benefit, compare a source-estimated lattice rounding phase with the current single-patch anchor. If accurate neighbor links rescue placements and learned links lose them, inspect the links that actually change a rounded candidate. Keep the direct affine baseline. Distillation remains a separate future question with a matched RGB-only student and full build scoring.

### One-pass depth sharing between nearby patches

All 32 frozen affine no-ops reproduced. Every arm uses the same fixed original affine translation. Both source arms use MoGe for the plane projection. Their difference isolates the additional input to the continuity gate.

| Fold and gate | Position hits | Own pos / own pos + ID | Extras | Own pos + ID with ≥8 votes | Extras with ≥8 votes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary · unchanged | 2,109 | 257 / 35 | 9,207 | 32 | 5,447 |
| Primary · RGB + depth | 2,090 | 257 / 31 | 9,097 | 28 | 5,427 |
| Primary · RGB + depth + normal | 2,083 | 258 / 33 | 9,078 | 29 | 5,432 |
| Primary · reference plane | 2,067 | 253 / 32 | 8,897 | 31 | 5,413 |
| Secondary · unchanged | 2,161 | 264 / 52 | 8,454 | 43 | 4,774 |
| Secondary · RGB + depth | 2,151 | 260 / 52 | 8,364 | 45 | 4,747 |
| Secondary · RGB + depth + normal | 2,151 | 259 / 50 | 8,330 | 43 | 4,742 |
| Secondary · reference plane | 2,119 | 260 / 51 | 8,102 | 43 | 4,727 |

The combined source gate changes 9,373 primary and 8,278 secondary rounded patch votes. Full cubes gain and lose their only exact position candidate in 4 and 16 owners on primary and 1 and 18 on secondary. Decorative owners gain zero and lose one across both folds. Of accepted links with two known owners, 94.6% on primary and 95.0% on secondary remain within one owner. The combined gate produces fewer extras and loses two exact photographed IDs on each fold. Even the reference-plane gate removes false positions while losing exact IDs. Accurate plane membership alone cannot turn this particular projection and median update into a placement gain. Keep it as a diagnostic and test lattice phase before changing the weights again. [Decoded placement and vote transition trace](plane-smoothing.json)

```powershell
python -m evaluation.pretrained_plane_smoothing --root $data --continuity "$out/plane-continuity.json" --secondary-normals "$out/normal-cache-secondary" --out "$out/plane-smoothing.json"
```

### Fractional lattice phase from source votes

Keep the same frozen affine metric depth, predicted center rays, RGB rotation and strongest-patch world anchor. Estimate the typical fractional coordinate for each axis by a confidence-weighted circular mean of source centers. Use the nearest equivalent phase within half a block of the existing phase. A resultant below 0.10 keeps the incumbent axis. Keep the same rounding winner and conflict rules, and evaluate all options at the archived affine translation.

The source estimator changes five of 48 axes across three primary frames and six of 48 axes across six secondary frames. On primary, photographed owners go from 257 to 251, exact photographed IDs from 35 to 34 and extras from 9,207 to 9,204. On secondary the counts are 264 to 247, 52 to 50 and 8,454 to 8,406. No frame gains an exact photographed ID. Weak phase agreement leaves most axes unchanged. This rejects the tested consensus estimator. A finite reference chooser is needed to separate limited candidate headroom from weak source selection. [Phase coverage and preserved positions](lattice-phase.json)

```powershell
python -m evaluation.pretrained_lattice_phase @common --train "$snapshots/train.json" --primary "$snapshots/development.json" --secondary "$snapshots/secondary.json" --primary-cache "$prior/v1-full" --secondary-cache "$prior/source-depth-secondary" --secondary-control "$prior/secondary-depth.json" --out "$out/lattice-phase.json"
```

### How much can rounding phase recover?

Evaluate 27 fixed fractional phases, taking each axis from −⅓, 0, or +⅓ block. The zero build reproduces the original phase and fixed translation on all 32 views. An evaluator-only chooser maximizes exact photographed IDs, then photographed positions, typed coordinate hits, and coordinate hits. It prefers fewer extras and retains the incumbent on a full tie.

The reference chooser raises exact photographed IDs from 35 to 76 on primary, and from 52 to 101 on secondary. It improves that count on 10 primary and nine secondary images across seven families in each fold. Total coordinate hits fall by 36 and 33. Each fold loses eight existing exact photographed IDs and gains 49 and 57 respectively. The positive effect is conditional on choosing from truth. It also exposes the cost of replacing a whole phase at once.

Using the same saved options, apply a stricter reference policy that rejects any candidate whose total coordinates, typed coordinates, photographed owners, or exact photographed IDs fall or whose extras increase. The policy still gains 20 and 31 exact photographed IDs over baseline, reduces extras by 69 and 159, and gains exact IDs on five images per fold. Those are count constraints. They do not certify preservation of particular neighboring blocks. This is enough candidate headroom for a small source-only verifier experiment. It does not support shipping phase changes or scaling a learned ranker without a reliable image cue. [Finite reference phase replay](lattice-headroom.json) · [Count-constrained reference chooser](lattice-count-constraints.json)

```powershell
python -m evaluation.pretrained_lattice_headroom --root $data --phase-receipt "$out/lattice-phase.json" --out "$out/lattice-headroom.json"
python -m evaluation.lattice_count_constraints --phase-receipt "$out/lattice-headroom.json" --out "$out/lattice-count-constraints.json"
```

### Rank-preserving metric depth calibration

Fit one scalar forward-depth adjustment per image from the difference between the frozen RGB and affine depth medians on identical valid foreground patches. A constrained two-coefficient regression over the 48 fitting images gives slope 0.5924 and intercept 0.3472 blocks. Bound the adjustment by the training residual's 5th–95th percentile interval and positive depth. Every valid patch in an image receives the same scalar. All held-out orderings and ties remain identical.

Primary common-sample median error moves from 2.71 to 2.64 blocks and secondary from 3.56 to 3.62. Half-block counts fall from 347 to 297 and from 598 to 501. At ordinary per-arm translation, exact photographed IDs fall from 35 to 31 and from 52 to 32. At the unmodified affine translation, they fall to 34 and 37. The fitted median cue is too weak to choose a useful correction.

Providing the true bounded median residual as a reference-only diagnostic reduces median depth error to 1.02 and 1.50 blocks. With translations refit it gives 90 and 71 exact photographed IDs and fewer false placements than the frozen baseline. At fixed affine translation it gives 14 and 11, respectively. The diagnostic supports recovering metric camera-to-structure scale and offset as a goal. It gives little guidance on choosing the offset from the tested RGB feature and illustrates how much a global geometry change can depend on registration. Do not sum this opportunity with the phase or pose opportunity. [Calibration, paired metrics, and both registration policies](depth-global-shift.json)

```powershell
python -m evaluation.pretrained_depth_global_shift @common --train "$snapshots/train.json" --primary "$snapshots/development.json" --secondary "$snapshots/secondary.json" --train-cache "$prior/source-depth-train" --primary-cache "$prior/v1-full" --secondary-cache "$prior/source-depth-secondary" --secondary-control "$prior/secondary-depth.json" --out "$out/depth-global-shift.json"
```

## 40-minute independent OCR review

The reviewer prioritized a source-only phase selector because the finite bank has count-constrained headroom on both development folds. It approved a second, independent MoGe normal-based orientation search to test a different downstream use. The two methods retain their separate frozen affine controls. Compare each at fixed and ordinary registration. Do not combine diagnoses or add reference improvements across them.

The reviewer called out that a patch ray can intersect the same unit cube that the patch generated. An intersection checks projection plausibility and cannot establish correct ownership or first-hit visibility. Unit cubes overstate some decorative shapes. Measure which true photographed owners survive and whether the source score ranks beneficial candidates when they exist. Dominant surface normals can also leave the camera orientation underdetermined. An improved normal score warrants a separate angle and build check.

### Ray support selects a lattice phase

In each of the 27 phases, test whether each valid native source patch's camera ray intersects the unit cube it votes for. Pick the confidence-weighted fraction with highest support, requiring an improvement of 0.002 over the incumbent. The same 32 baseline outputs replay exactly. The rule switches on 14 of 16 images in each fold.

At fixed alignment, primary gains 12 exact photographed IDs and loses nine, with 67 additional extras and 122 fewer coordinate hits. Secondary gains eight exact photographed IDs and loses 30, with 34 additional extras and 152 fewer coordinate hits. All exact ID changes concern full cubes. These arms had no exact photographed decorative IDs at the tested alignment. With ordinary per-arm translations, exact photographed IDs fall from 35 to 27 and from 52 to 41.

Against the saved outcome for each nonzero alternative, within-image discrimination of any exact ID gain averages AUC 0.480 and 0.457 on the 10 and nine images where the comparison exists. The source selector never chooses a count-preserving exact ID gain. This support function has not earned a learned ranker. It measures a ray against its own generating candidate and does not check claims by other pixels or independently predicted visible surfaces. [Ray-supported outcomes](phase-ray-support.json) · [Grounded candidate ranking diagnostic](phase-ray-discrimination.json)

### MoGe normals refine camera orientation

Keep the frozen affine field, V2 materials and foreground, V4 center rays, and the decoder. Start with the RGB estimate of upright camera orientation. Score 25 fixed nearby yaw and pitch offsets on a deterministic subset of source foreground normals, using nearest-axis agreement. Keep the RGB result for weak evidence. No weights or camera labels enter choice. The separately scored reference pose is diagnostic only.

| Fold and source pose | Mean angle error | Ordinary coordinate hits | Ordinary own pos / own pos + ID | Ordinary extras | Fixed old translation own pos / own pos + ID |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary · RGB | 10.66° | 2,109 | 257 / 35 | 9,207 | 257 / 35 |
| Primary · RGB refined by MoGe | 5.73° | 2,310 | 422 / 55 | 8,804 | 184 / 16 |
| Secondary · RGB | 8.31° | 2,161 | 264 / 52 | 8,454 | 264 / 52 |
| Secondary · RGB refined by MoGe | 3.77° | 2,299 | 390 / 70 | 8,111 | 229 / 13 |

The no-fit source adapter changes 13 primary and 14 secondary poses, improving the measured angle on 11 and 14 views. Exact photographed IDs increase in five primary and three secondary families and regress in two families on each fold under ordinary registration. The result is the clearest improvement this round for a fresh visible build with an arbitrary world translation. The old translation control shows that corrected geometry cannot simply replace part of a registered build. True orientation reaches 60 and 65 exact photographed IDs with ordinary registration. Other geometry errors and the scorer's registered translation affect that count, so compare the angle measurement separately. [MoGe camera and matched builds](normal-pose.json)

This remains development evidence. Removing the largest contributing family leaves +10 exact IDs on primary and zero net ID gain on secondary. Secondary corner-pavilion gains 18 and open-belfry loses 13. Ordinary registration changes on 10 primary and 12 secondary images, by at most three blocks on any axis. A scene may earn more correct coordinates under a new whole-build translation and still lose previously correct photographed owners. Report both effects before considering a registered replacement.

```powershell
python -m evaluation.pretrained_phase_ray_support --root $data --phase-receipt experiments/pretrained-depth-prior/lattice-phase.json --out "$out/phase-ray-support.json"
python -m evaluation.phase_source_score_diagnostic --source "$out/phase-ray-support.json" --reference "$out/lattice-headroom.json" --out "$out/phase-ray-discrimination.json"
python -m evaluation.pretrained_normal_pose --root $data --continuity "$out/plane-continuity.json" --secondary-normals "$out/normal-cache-secondary" --out "$out/normal-pose.json"
```

### Can the refined build keep an existing registration?

The alignment probe replays the exact two pose outputs. Same RGB patch evidence votes for one integer translation from the refined build back to the baseline. The shift must account for at least 8% of the source confidence mass and have a lead of at least 2 percentage points. Otherwise retain the old origin. The benchmark reports this source alignment alongside the fixed incumbent and ordinary independent registrations.

The rule applies a nonzero shift on four primary and six secondary views. It matches the ordinary reference-fitted translation on six and five of 16 views. It improves exact photographed IDs over the fixed refined result from 16 to 20 on primary and from 13 to 25 on secondary. The original unrefined outputs still score 35 and 52. At ordinary registration, the new build gains 41 and 54 exact photographed IDs and loses 21 and 36 previously correct ones, respectively. The positive standalone result does not authorize an in-place replacement or attachment. [Pose reconciliation and exact owner preservation](pose-source-alignment.json)

```powershell
python -m evaluation.pretrained_pose_source_alignment --root $data --pose-receipt "$out/normal-pose.json" --secondary-normals "$out/normal-cache-secondary" --out "$out/pose-source-alignment.json"
```

### Check spatial support for the pose choice

Replaying the full selected angles over both development folds matches every saved decision and angle metric. Reuse the same camera estimate and whole-image normal field, then run the frozen pose search once on the left foreground half and once on the right. All halves pass the minimum sample count. The two half estimates differ by at most 6° on 15 of 16 primary views and all 16 secondary views. They agree within that bound on every view where both halves change orientation. Screen-wall near-frontal is the sole larger disagreement at 7.21°. The check shows pose support is spatially distributed in these images. Both halves come from the same pretrained normal field, so it does not measure independent model agreement or guarantee transfer to different kinds of photographs. [Spatial pose audit](pose-spatial-check.json)

```powershell
python -m evaluation.pretrained_pose_spatial_check --root $data --out "$out/pose-spatial-check.json"
```

### Remove each external model in turn

Complete the two-by-two comparison by using MoGe refinement with the original RGB metric-depth field. Replay all raw RGB controls and exact MoGe choices. Reuse the frozen affine and affine-plus-MoGe scores from the verified orientation receipt. Score the stand-alone builds with their ordinary whole-build translations.

| Fold and external input | Position F1 | Typed F1 | Own pos / own pos + ID | Extras |
| --- | ---: | ---: | ---: | ---: |
| Primary · RGB only | 23.15% | 2.80% | 137 / 33 | 7,614 |
| Primary · MoGe only | 22.85% | 2.77% | 174 / 39 | 7,630 |
| Primary · Depth Anything only | 26.56% | 3.87% | 257 / 35 | 9,207 |
| Primary · both | 29.47% | 4.07% | 422 / 55 | 8,804 |
| Secondary · RGB only | 22.06% | 2.31% | 222 / 28 | 7,576 |
| Secondary · MoGe only | 22.51% | 2.47% | 226 / 25 | 7,510 |
| Secondary · Depth Anything only | 26.82% | 4.32% | 264 / 52 | 8,454 |
| Secondary · both | 28.90% | 4.56% | 390 / 70 | 8,111 |

Adding the MoGe camera correction to the Depth Anything arm improves exact photographed IDs and reduces extras in both folds. Removing Depth Anything while keeping MoGe loses both placement and typing gains, although it also emits fewer extras. The two maps contribute different evidence. This comparison does not establish that the combined arm holds its lead at the RGB-only extras budget or across a fresh cohort. [Four-cell matched ablation](pose-depth-ablation.json)

```powershell
python -m evaluation.pretrained_pose_depth_ablation --root $data --pose-receipt experiments/pretrained-depth-prior/normal-pose.json --secondary-normals "$out/normal-cache-secondary" --out "$out/pose-depth-ablation.json"
```

## Next planned test

Freeze the four external-input combinations on a prospective selection of 24–32 nonsealed Front 100 clean noon views, spread across construction families. The archived fixture contains 72 full-noon training layouts across ten families and 14 validation layouts across two more, all outside the current checkpoint's family IDs. A read-only check of one archived training frame verified the native image dimensions, compatible intrinsics, camera convention, first-hit IDs and exact visible block coordinates. The new scorer needs a small read-only adapter. It should allowlist nonsealed frame IDs, verify capture hashes, use the frozen model intrinsics during inference, and load camera and visible-reference labels after source prediction. Score material vocabulary coverage before interpreting exact IDs. Existing screenshots suffice for this test. [Archived fixture contract](https://github.com/jeremyepling/minecraft-image-reconstruction/blob/fb1c5e7/benchmark/FLOATING_SHARED_DATASETS.md)

Use the same foreground, material and voxel consumer for all four arms. Score ordinary relative builds and report exact retained and lost owners. Compare at a common output budget in addition to ordinary outputs and measure normal inference latency. An independent family confirmation should show that removal of either external map loses visible exact placements and IDs at comparable extras. If the test confirms only the conditional normal gain, keep the simpler deployment decision open. A phase ranker would need a better image cue than the generating ray's own cube hit. A larger training run should follow a small matched fit that improves final reconstruction and a learning curve that transfers across families. Distillation is relevant if the external models first demonstrate sufficient value and their runtime cost warrants a student.

The source pipelines use known capture dimensions, fixed intrinsics and an upright scene assumption. Both existing development folds have been reused in earlier iterations. The secondary ID gain depends on one influential family, and the fixed and aligned controls lose previously correct owners. Use the next benchmark to estimate transfer and preserve arbitrary-translation reconstruction as a distinct product case from editing a registered build. All work in this round used existing development data and CPU jobs. No sealed examples or Minecraft launches were involved.

### Final independent OCR review

The 60-minute Astra Medium reviewer endorsed the standalone challenger and the decision to hold larger training and registered replacement. One score-time integer translation is appropriate for a freestanding build whose origin is arbitrary. The source pose, identities, and positions are fixed before the evaluator aligns the result. Loss of specific correct owners even under ordinary registration shows that rotation changes affect reconstructed geometry as well as the origin.

The reviewer emphasized family transfer at comparable output size as the remaining uncertainty. The two archive validation families are too few on their own. Include prospectively selected nonsealed archived families verified outside task-specific fitting and tuning. Report independent families and image counts separately and document prior archive exposure. Track the normal model's latency and the result with the highest-gain family removed. The lead adopts these criteria. There was no substantive disagreement about the standalone challenger or the scale decision.
