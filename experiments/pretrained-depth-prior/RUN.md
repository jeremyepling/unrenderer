# Pretrained depth evidence for visible block placement

The question is whether a small Minecraft-specific geometry head can turn a frozen Depth Anything V2 map into more exact visible placements. This follows the [camera-relative pilot](../camera-relative/RUN.md), where directly substituting the archived model's relative-depth field improved position F1 while increasing false placements. The runtime comparison remains experimental.

## Matched design and decision criteria

Train two small residual depth heads with the same initialization, frozen RGB features, owner-balanced supervision, fitting images and update order. One head can also see a frozen Depth Anything V2 depth map. The control receives zero in the added channel. Both arms keep the existing camera pose estimate, ray, foreground, material evidence and voxel decoder fixed. Retain unmodified camera depth and the previous training-only affine conversion of the archived map as separate baselines.

- Fit on the 48 frames from 24 families in the [training manifest](../../datasets/camera-relative/train.json). Compare on the [primary fold](../../datasets/camera-relative/development.json) and [secondary fold](../../datasets/camera-relative/secondary.json), with 16 frames and eight disjoint families each. No sealed examples enter the loop.
- Measure metric error on identical supported photographed-owner samples. Track half-block accuracy, median absolute error, signed bias, and ordering on owner pairs separated by 0.5 to 1 block.
- Score decoded positions, exact position and ID, photographed owners, misses and extras. Track the full outputs and a common prediction-count comparison on the same frames. Hold the unfiltered arm's translation fixed when comparing its filtered outputs. Same-budget scores compare counts of predictions, so extras still depend on how many predictions are correct.
- A better depth loss is insufficient to scale. Look for consistent gains in exact photographed owners and IDs at a comparable extras budget across both folds and more than one family. A gain only under independently refit translations or an oracle stays diagnostic. An improvement in depth without a placement improvement warrants locating the decoder failure before further fitting.
- When a depth-input gain survives decoding, test whether source normals add independent evidence. For normals, judge geometry such as a change of facing or a step between parallel planes before adding more model heads.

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
