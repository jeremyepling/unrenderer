# Where exact photographed candidates are lost

The source bank rarely offers the right XYZ from a patch that photographs the target block. On the two frozen development folds, the affine geometry has eligible patches for 4,305 of 4,565 and 5,218 of 5,498 photographed owners. The true block ID is in at least one of that owner’s top-three lists for 1,680 and 2,139 owners. Only 662 and 664 have their own exact affine XYZ before collision. Of those, 202 and 235 have the exact XYZ and ID together on one eligible patch. The output retains the correct owner and top-1 ID for 35 and 52.

The CPU replay took 40.7 seconds for 16 primary and 16 secondary views. The two folds and the 48-view fitting set are disjoint by build family. The run opened no sealed fixtures. The RGB readers, affine coefficients, Depth Anything V2 maps and MoGe normals were frozen. The evaluator reproduced the archived affine and depth-plus-normal build fingerprints and the archived affine and RGB-camera scores. [Fixed-frame ownership panels](candidate-owner-panels.png)

## Owner stages

Top-1 and top-three IDs come from the same frozen native RGB logits in every geometry arm. Background-ranked patches are ineligible. The score reads first-visible owner labels at the native sample points after all source candidates and winners exist. A separate list can use two patches photographing the same block. A joint offer requires one such patch to provide both exact XYZ and ID. The final count uses the ordinary high-confidence voxel winner and its top-1 ID.

| Fold and unfiltered affine stage | Primary | Secondary |
| --- | ---: | ---: |
| Photographed owners | 4,565 | 5,498 |
| Sampled owners | 4,458 | 5,228 |
| Sampled and eligible owners | 4,305 | 5,218 |
| True ID in frozen reader vocabulary | 3,761 | 4,588 |
| Candidate voxel at exact XYZ, any supporting patch | 2,109 | 2,161 |
| Exact XYZ from the photographed owner’s patch | 662 | 664 |
| Top-1 ID available on an eligible own patch anywhere | 1,081 | 1,128 |
| Top-three ID available on an eligible own patch anywhere | 1,680 | 2,139 |
| Own exact XYZ and ID in separate lists, top 1 / top 3 | 168 / 260 | 190 / 264 |
| Own exact XYZ and ID on the same patch, top 1 / top 3 | 124 / 202 | 161 / 235 |
| Exact XYZ survives with the photographed owner | 257 | 264 |
| Correct ID is top 1 / top 3 on that surviving patch | 35 / 56 | 52 / 80 |

## Sensitivity to one whole-build translation

Ordinary registration uses one whole-build position-only shift per arm. For the common sensitivity, all geometry uses the same source-selected foreground anchor patch. The native XYZ arm is rebased by its existing rounded coordinate at that patch. Every arm then uses a single score-time shift selected for the frozen affine build. Neither registration scores by ID or owner attribution.

| Geometry | Ordinary exact own XYZ | Common exact own XYZ | Ordinary final own and ID | Common final own and ID |
| --- | ---: | ---: | ---: | ---: |
| Native RGB XYZ | 164 / 157 | 87 / 50 | 14 / 9 | 6 / 3 |
| RGB camera geometry | 380 / 475 | 121 / 216 | 33 / 28 | 6 / 2 |
| Affine frozen depth | 662 / 664 | 662 / 664 | 35 / 52 | 35 / 52 |
| Image-anchored frozen depth | 452 / 687 | 506 / 584 | 39 / 47 | 28 / 43 |
| RGB camera geometry with MoGe rotation | 476 / 536 | 109 / 266 | 39 / 25 | 6 / 7 |
| Affine frozen depth with MoGe rotation | 1,009 / 914 | 482 / 556 | 55 / 70 | 16 / 13 |

With ordinary shifts, affine plus MoGe yields 2,310 / 2,299 correct positions, 8,804 / 8,111 extras and 4.07% / 4.56% position-and-ID F1. Affine yields 2,109 / 2,161 correct positions, 9,207 / 8,454 extras and 3.87% / 4.32% position-and-ID F1. The gain reverses under the single affine shift. That makes affine plus MoGe a distinct standalone build and an alternate proposal, with no evidence here for replacing an affine build in place.

## Reference-only selection and material availability

At the common origin, the six-arm bank has exact own XYZ on 1,152 / 1,244 owners. It offers joint top-1 XYZ and ID for 191 / 259 and joint top-three XYZ and ID for 333 / 430. The two RGB geometry arms alone offer 31 / 36 top-1 and 56 / 66 top-three joint owners at that origin. The specialists add joint top-three options in all 16 compared families. Restricting the six-arm bank to currently occupied affine voxels leaves at most 159 / 212 top-1 and 265 / 346 top-three exact owners. The remaining 32 / 47 top-1 and 68 / 84 top-three owners have options at a different voxel from the affine footprint.

A reference chooser can retain the 333 / 430 joint top-three owners at the exact affine output budgets of 11,316 / 10,615. It leaves 9,139 / 8,370 extras and reaches 6.52% / 7.32% position-and-ID F1. It uses the correct registered owner and ID to choose and scores untouched donor positions normally. These counts measure opportunity within the frozen bank.

The independent material audit matched all 21,931 affine winner voxel and evidence-patch pairs. Using its original screenshot crop, the learned / closed-atlas / equal-three fused ID lists contain the right ID for 56 / 122 / 115 primary and 80 / 48 / 80 secondary owners among the 257 / 264 exact own affine winners. Adding only the atlas lists from those winners to the full geometry bank raises reference-only joint top-three availability to 418 / 468. Adding the fused lists raises it to 390 / 441. The six-option raw source union and the equal-three fused list are separate comparisons. Atlas ranks for discarded geometry patches have no measurement in this join.

The measured headroom warrants a small, controlled source selector over actual proposals. It gives priority to correct geometric ownership and admission before fitting a broad material head or a new depth model. A fit should earn further compute through candidate selection that repeats across families and preserves exact owners and IDs at a matched placement budget. The score-time chooser alone cannot establish that.

## Replay

Use the Windows PyTorch environment with the frozen checkpoints, model fields and fixture receipts. The source-candidate NPZs contain geometry and ID candidates generated before label access. The owner JSONL and the colored panels are private reference-assisted outputs.

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$data = 'D:/MinecraftDatasets/visible-block-training-v1'
$camera = '../camera-relative/runs/camera-pilot'
$normals = '../camera-relative/runs/pretrained-cues/normal-cache-secondary'
& $torch -m evaluation.specialist_candidate_audit --self-test
& $torch -m evaluation.specialist_candidate_audit --root $data --camera-run $camera --secondary-normals $normals --save-candidates --out runs/candidate-audit-replay
& $torch -m evaluation.specialist_candidate_panel --root $data --audit runs/candidate-audit-replay --out runs/candidate-audit-replay/panels.png
& $torch -m evaluation.specialist_candidate_material_join --audit runs/candidate-audit-replay --material-winners runs/material-shortlist/source-winners.jsonl.gz --out runs/candidate-audit-replay/material-join.json
```

The saved execution outputs are `runs/candidate-audit-01/summary.json`, `runs/candidate-audit-01/owners.jsonl`, `runs/candidate-audit-01/candidates/`, and `runs/candidate-audit-01/material-join.json`. The summary records exact manifest, checkpoint, cache, code and per-frame source hashes. No reconstruction code or default changed.
