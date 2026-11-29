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
