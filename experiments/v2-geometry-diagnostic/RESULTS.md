# Recorded geometry results

Giving the historical hybrid the recorded camera and first-hit depth recovered 14,660 photographed placements after filtering, up from 58. Giving it the exact owner center raised that count to 52,171. The existing decoder preserves most of the exact center votes, while the fixed output filter removes correct blocks even when the candidate set contains zero extras.

## All 108 validation images

A total of 59,868 visible reference blocks across six held-out families. This table uses the same frozen learned material head in every row. The historical texture scores are reproduced separately on the fixed six-image panel below.

| Arm | Output | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical source | 129,276 | 14,706 | 676 | 58 | 4 | 114,570 |
| Recorded camera | 129,637 | 21,856 | 2,113 | 2,699 | 292 | 107,781 |
| First-hit depth | 98,796 | 21,080 | 1,277 | 76 | 18 | 77,716 |
| Camera + first-hit depth | 98,852 | 46,840 | 3,836 | 14,660 | 1,323 | 52,012 |
| Owner-center depth | 112,187 | 22,804 | 1,185 | 104 | 26 | 89,383 |
| Camera + owner-center depth | 110,026 | 49,209 | 4,248 | 22,249 | 1,667 | 60,817 |
| Camera + exact owner center | 87,358 | 52,225 | 4,781 | 52,171 | 4,780 | 35,133 |
| Exact owner center + foreground | 46,908 | 46,908 | 3,813 | 46,908 | 3,813 | 0 |

Recorded camera alone recovered 2,699 photographed positions. First-hit z alone recovered 76 and removed 36,854 extras. Their combination recovered 14,660 photographed positions and removed 62,558 extras. Adding owner-center z to the recorded camera instead recovered 22,249. Replacing the center ray as well recovered 52,171. The last change supplies the true block correspondence and represents stronger evidence than the recorded surface depth.

The camera-only result includes compass alignment. On the six fixed images, allowing upright quarter-turns as well as translation raised source photographed positions from 5 to 167, compared with 186 for the recorded camera under the same rule. Across all 108 images, source rose from 58 to 2,329 and recorded camera scored 2,692 under the same heading rule. First-hit depth alone with upright alignment reached 9,663. Camera plus first-hit depth still recovered 14,660, and camera plus exact owner center still recovered 52,171. Both stronger interventions selected zero rotation for every image. [Full yaw sensitivity](YAW_FULL.md) · [Fixed six-image check](YAW_SENSITIVITY.md)

When each completed method aligns its own emitted roster, the historical hybrid with extra faces beats V2 native on photographed positions (2,553 versus 397) and photographed position-plus-ID (625 versus 142). V2 native leads on total exact positions, exact position-plus-ID, placement and typed F1, and fewer extras. The product-relative comparison shows both trade-offs. [Complete pipeline alignment](YAW_PIPELINE.md)

The native patch lattice sampled 58,586 of 59,868 visible targets (97.9%). The source foreground reached 57,355 (95.8%). With recorded owner-center geometry on that overlap, the parent placed 57,301 photographed owners and the filter retained 52,171 (91.0%). False source foreground still produced 35,133 extras after filtering.

With recorded owner-center geometry and visible-only foreground, all 58,586 sampled owners survived the parent decoder with zero extras. The 80% filter removed 11,678 valid blocks, leaving 46,908 and zero extras. The two exact-center arms also reproduced their summary scores at the translation implied by the recorded eye and the winning quantization anchor. The larger fixed-budget overlap arm retains more observed blocks because its source-only votes enlarge the budget.

## Detail tiers

### Full-cube construction

36 images, 19,098 visible targets from six families.

| Arm | Output | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical source | 41,601 | 4,716 | 242 | 13 | 2 | 36,885 |
| Camera + first-hit depth | 32,538 | 15,062 | 1,408 | 4,797 | 535 | 17,476 |
| Camera + exact owner center | 28,487 | 16,704 | 1,725 | 16,693 | 1,724 | 11,783 |
| Exact owner center + foreground | 14,972 | 14,972 | 1,366 | 14,972 | 1,366 | 0 |

### Structural detail

36 images, 20,272 visible targets from six families.

| Arm | Output | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical source | 43,259 | 4,944 | 202 | 20 | 1 | 38,315 |
| Camera + first-hit depth | 32,695 | 15,847 | 1,252 | 4,925 | 395 | 16,848 |
| Camera + exact owner center | 29,225 | 17,645 | 1,583 | 17,617 | 1,583 | 11,580 |
| Exact owner center + foreground | 15,876 | 15,876 | 1,274 | 15,876 | 1,274 | 0 |

### Decorative detail

36 images, 20,498 visible targets from six families.

| Arm | Output | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical source | 44,416 | 5,046 | 232 | 25 | 1 | 39,370 |
| Camera + first-hit depth | 33,619 | 15,931 | 1,176 | 4,938 | 393 | 17,688 |
| Camera + exact owner center | 29,646 | 17,876 | 1,473 | 17,861 | 1,473 | 11,770 |
| Exact owner center + foreground | 16,060 | 16,060 | 1,173 | 16,060 | 1,173 | 0 |

## Actual visible block shapes

Scene tiers include multiple shapes. Each cell shows photographed positions in the filtered build. The frozen learned head assigned every photographed exact ID in this table to a full-cube target. The compact receipt retains exact ID, misses and extras by shape for every arm and tier.

| Reference shape | Visible targets | Historical source | Camera + first-hit | Camera + exact owner center | Exact center + foreground |
| --- | ---: | ---: | ---: | ---: | ---: |
| full cubes | 55,932 | 47 | 13,447 | 48,731 | 43,849 |
| slabs | 2,720 | 3 | 787 | 2,284 | 1,996 |
| stairs | 196 | 0 | 74 | 183 | 168 |
| doors and trapdoors | 100 | 1 | 7 | 96 | 91 |
| fences and gates | 652 | 7 | 291 | 638 | 620 |
| panes and thin blocks | 0 | 0 | 0 | 0 | 0 |
| other partial shapes | 268 | 0 | 54 | 239 | 184 |

## Fixed six images with the complete texture policy

3,311 visible targets. The historical pattern and chroma matcher, chart checks, alternate-face admission and patch fallback all run on the altered geometry. These are two fixed images from each tier. The complete 108-image texture pass remains unmeasured in this diagnostic.

| Arm | Output | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical source | 6,195 | 829 | 33 | 5 | 0 | 5,366 |
| Camera + first-hit depth | 4,975 | 2,632 | 379 | 935 | 131 | 2,343 |
| Camera + exact owner center | 4,417 | 2,902 | 432 | 2,901 | 432 | 1,515 |
| Exact owner center + foreground | 2,626 | 2,626 | 366 | 2,626 | 366 | 0 |

Adding the historical texture policy to the exact-center result raised photographed position-and-ID matches from 297 to 432 on the fixed six images. The decoder placed 2,901 blocks with their correct photographic evidence, so naming remained a separate bottleneck. This comparison keeps the historical 57-ID texture catalog.

## Verification and decision

The 108-image replay reproduced the archived source parents, filtered coordinates and winning pixel witnesses exactly on the archived prediction device. The six-image CPU replay also reproduced the saved texture IDs and winning witnesses. The first full CPU attempt exposed a single-witness difference at the 70th image. See the recorded failed attempt and the successful replay settings in the runbook.

Maximum camera reprojection error was 4.55 × 10⁻¹³ pixels. The maximum back-projected raster-to-face-plane residual was 1.25 × 10⁻⁶ blocks. The maximum recorded owner-center round-trip error was 2.47 × 10⁻⁷ blocks. All sampled visible owner centers were in front of the camera.

Retain the substitutions as diagnostic controls. Most of the camera-only difference across all 108 images comes from compass orientation under translation-only scoring. The larger remaining gaps involve depth and the association between an observed patch and its block center. The current adjacency budget is consequential once valid candidates are available. The recorded-geometry arms require references available only to scoring.

[Runbook](README.md) · [Compact evidence](results.json)
