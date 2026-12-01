# Ranking additions around an exact face

With exact reference anchor corners supplied, RGB-derived depth and normals recovered **77 qualifying crops from 144 additions**, including **59 face owners without any archived witness**. Ranking the same offsets by RGB seams recovered 51 qualifying crops and 35 owners without a witness. The 36 previously studied development frames span 26 families. The experiment measures conditional crop recovery at reference-selected anchor sites.

## Equal-budget results

All 1,323 valid missing offsets met the source eligibility rule. All 36 frames filled both budgets. Of the 367 preserved observed quads within three cells, 324 qualified. Of the 1,323 eligible additions, 131 qualified, each for a distinct owner absent from the qualifying preserved quads. Of those owners, 100 had no archived evidence-point witness anywhere in the screenshot.

| Ranker | Additions per frame | Emitted | Qualified | Distinct owners added to qualifying preserved crops | Distinct owners with no archived witness | False |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB-derived depth and normals | 1 | 36 | 26 | 26 | 20 | 10 |
| RGB seam | 1 | 36 | 18 | 18 | 13 | 18 |
| Grid distance | 1 | 36 | 13 | 13 | 10 | 23 |
| RGB-derived depth and normals | 4 | 144 | 77 | 77 | 59 | 67 |
| RGB seam | 4 | 144 | 51 | 51 | 35 | 93 |
| Grid distance | 4 | 144 | 35 | 35 | 28 | 109 |

| Ranker | Additions per frame | Background | Parallel at another depth | Other orientation | Same-plane unit face below qualification |
| --- | ---: | ---: | ---: | ---: | ---: |
| All valid missing offsets | All | 419 | 411 | 342 | 20 |
| RGB-derived depth and normals | 1 | 2 | 5 | 1 | 2 |
| RGB seam | 1 | 13 | 3 | 2 | 0 |
| Grid distance | 1 | 6 | 8 | 7 | 2 |
| RGB-derived depth and normals | 4 | 12 | 35 | 6 | 14 |
| RGB seam | 4 | 57 | 21 | 11 | 4 |
| Grid distance | 4 | 32 | 31 | 37 | 9 |

For each frame, comparing the sets of qualified owners selected by depth and normals and by seams gives the paired gains and losses below. The new-owner columns apply the additional requirement of no archived witness anywhere.

| Additions per frame | Qualified owner gains | Qualified owner losses | New owner gains | New owner losses | Frames with more / fewer / same qualified owners |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 23 | 15 | 17 | 10 | 10 / 2 / 24 |
| 4 | 45 | 19 | 36 | 12 | 16 / 4 / 16 |

Full-list mean average precision for qualifying crops was 0.913 for depth and normals, 0.613 for seams and 0.411 for distance across the 28 frames with a qualifying addition. Restricting the positive class to owners with no archived witness gave 0.814, 0.530 and 0.395 across 26 frames. Mean average precision measures ranking without a threshold.

At four additions, depth and normals cut background hits from 57 with seams to 12 and raised parallel-depth errors from 21 to 35. This ranker identifies promising exact-lattice crops, with 67 false proposals even after receiving oracle geometry. Its ranking score has no calibrated acceptance threshold. A production comparison needs source-derived anchor corners and photographed exact-position and exact-ID evaluation.

## Frozen ranking

The candidate search covers valid exact-lattice quads within three cells of the anchor. The archived chart's observed UV offsets remain preserved, and only offsets absent from the archived roster can compete for an addition. An archived UV offset can land on a different screenshot region after pitch or phase changes. Native first-hit grading establishes ownership in the screenshot.

The cache contains Depth Anything V2 Small relative inverse depth and MoGe-2 ViT-S camera normals, both computed from verified RGB and sampled every four native pixels. The verifier bilinearly samples each quad's interior at the nine combinations of 0.25, 0.50 and 0.75 in local UV. It uses the componentwise median unit normal in the anchor, renormalized to unit length. Inverse depth on a projective plane is affine in the reciprocal homography denominator evaluated at the image pixel. The depth fit passes through the pair of median anchor values. Same-chart archived offsets contribute secants based on their medians when their median signed normal cosine agrees with the anchor within 30 degrees. The slope is the nonnegative median of those secants, with a zero slope if none qualify. There were usable secants in 34 frames.

The lower-is-better score adds median signed cosine loss to median absolute inverse-depth residual divided by the frame's inverse-depth 90th–10th percentile span. An anchor and candidate each need at least five usable interior samples. Only eligible candidates enter each arm's ranking. The comparisons rank by descending RGB seam score or by ascending Chebyshev distance, Manhattan distance and UV offset. Each arm may add one or four candidates per frame at the same emitted count. Score choices were fixed before running the grade pass.

First-hit grading requires a photographed full-cube neighbor with at least 16 visible pixels, coverage and ownership of at least 80%, and normalized corner RMS of at most 0.20. Distinct additions are counted within each frame. The two independent novelty columns use owners absent from the preserved *qualifying* observed crops and owners with zero archived evidence-point witnesses across all charts, respectively. False proposals are grouped by their center's native first-hit class.

## Reproduction

Run both phases from the experiment checkout using a fresh output directory.

```powershell
$env:PYTHONPATH = '.'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$base = 'C:/code/minecraft/unrenderer/runs'
$oracle = "$base/face-anchor-neighbors/oracle-final"
$out = "$base/face-anchor-neighbors/verifier-01"
$script = 'experiments/face-anchor-neighbors/verify_neighbors.py'
& $py $script source --oracle $oracle --out $out --dataset D:/MinecraftDatasets/visible-block-training-v1 --panel "$base/product-camera-texture-36/panel.json" --material "$base/product-pattern-and-openings-36/material"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $py $script grade --oracle $oracle --out $out
```

The source phase reads the saved pre-grading oracle geometry and verified RGB fields. The grade phase verifies the frozen score artifacts, matches them to the pinned oracle grades and adds first-hit outcome counts. Both phases ran on CPU. [Verifier script](verify_neighbors.py) · [Public run receipt](VERIFIER.json)

| Receipt input or output | SHA-256 |
| --- | --- |
| Development panel | `b4215818351ba4409f8f440ef33215f5a040a6156d3f43a022108f125a45f82e` |
| RGB field cache receipt | `5000cca5489fc603881a89536403105fc8bbefde37f26cf569a722bc7db57bb4` |
| Archived material source receipt | `053424cc307db3b86f6d1291c4317c0c8254df8fd102097e90efe82f96ba4e5e` |
| Verifier code | `f184bac48ddc7b10d50cfbf37cd07877438403adb8b97b12d175d0e3764bab6c` |
| Frozen verifier source receipt | `0dd8db5f5db710ba792f7632e868e4476607b14b906cbf8cc796fc87d63782f0` |
| Oracle first-hit grades | `2109ab449c76480864e0d0e28aea0b9d6a9705fc6c57269218c3a9026aed27e7` |
| Verifier summary | `7a8de9ef154367b029739212fa11212f5abe1610ab0e80c394fb19cbaade96ec` |
