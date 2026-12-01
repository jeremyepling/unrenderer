# Check openings with source-image depth

At the same 18,311 output blocks, soft depth filtering gained 14 exact positions, four exact position-and-ID matches and one exact photographed-owner-and-ID match over patch votes with adjacency. It cleared two more blocks from Split Doorway’s left opening and kept every audited pillar block the baseline kept. The other audited openings had the same count of front-plane blockers. Keep this method experimental. The transfers confirmed a small positional gain and the reference-assisted replay showed enough headroom for a larger opening-specific improvement.

## Exact 36-frame comparison

All selectors kept the ceiling of 80% of the original camera-and-texture output per frame. The 36 images contain 10,087 visible reference blocks. Each selector retained the parent translation, block IDs and winning image patches. The source replay reproduced the 36 parent builds and both controls byte for byte. The final replay also matched all 144 staged selector files from the initial run. A Python file-open audit blocked access to label arrays, label geometry, world readbacks and score files during that source replay. [Frozen settings](opening_protocol.json) · [Compact scores](opening-summary.json)

| Method | Emitted | Exact position | Position and ID | Own photographed block | Own photographed block and ID | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent camera and texture build | 22,868 | 6,234 | 1,399 | 1,498 | 409 | 16,634 |
| Patch vote count | 18,311 | 5,820 | 1,331 | 1,396 | 392 | 12,491 |
| Patch votes and 3D adjacency | 18,311 | 5,847 | 1,337 | 1,408 | 395 | 12,464 |
| Soft depth penalty | 18,311 | 5,861 | 1,341 | 1,412 | 396 | 12,450 |
| Depth priority | 18,311 | 5,863 | 1,340 | 1,412 | 396 | 12,448 |
| Reference-assisted exact-position bound | 18,311 | 6,234 | 1,399 | 1,498 | 409 | 12,077 |

The source rule projects each unit cube using the model’s predicted camera, known intrinsics and rounding anchor. A source patch can contradict that cube when the patch votes for a different block and its estimated visible surface lies more than half a block behind the cube’s exit depth. The rule requires at least four intersecting rays and contradiction from at least 75% of those rays. Rays with missing evidence count towards the denominator. The soft arm subtracts from the adjacency score. The priority arm moves all qualifying candidates below the others. The source rule uses estimated sightlines, with ground-truth air and verified ray obstruction reserved for evaluation.

## Verified pillars and openings

The soft penalty retained all 39 of 46 exact pillar cells retained by adjacency. Across 126 audited front-plane air cells, fillers fell from 35 to 33. Across the six source-image windows, blocked ray samples fell from 3,230 to 3,146. All changes for the soft arm occurred in Split Doorway’s left opening.

- **Split Doorway.** Left front-plane fillers fell from four to two, and blocked sampled rays fell from 190 to 106. The center pillar remained eight of eight. The right opening remained at eight front-plane fillers and 1,316 blocked rays. [Before and after](opening-split-doorway.jpg)
- **Repeated Arcade.** The center support remained three of three. Both doorway windows and all nine front-plane fillers stayed at the adjacency result. [Before and after](opening-repeated-arcade.jpg)
- **Paired Colonnades.** Four complete audited post stacks survived and the center post was missing from the parent. The soft penalty left both narrow-gap windows unchanged. The priority arm increased right-gap obstruction from 133 to 205 sampled rays, despite clearing more rays in Split Doorway. [Before and after](opening-paired-colonnades.jpg)

The exact-position bound in the table keeps every previously correct parent coordinate at the same budget. A second diagnostic used the three fixed landmark masks, verified world-air cells and capture camera sightlines to prioritize removing the actual landmark blockers. It cleared all 38, 64 and 49 offending parent candidates in Repeated Arcade, Split Doorway and Paired Colonnades, respectively, with zero obstructed audit rays, zero audited air cells filled and no loss of exact parent positions. This result gives the available headroom for selecting among the existing candidates.

## Transfers and projection checks

- On the 11 views from families absent from the checkpoint fit, the fixed soft rule gained five exact positions and one position-and-ID match. Own position-and-ID stayed at 88.
- On eight paired angles from fit-disjoint families, the fixed soft rule changed exact positions from 1,262 to 1,265, exact position-and-ID from 451 to 453 and extras from 2,483 to 2,480. Own position-and-ID stayed at 59. Both outputs contained 3,745 blocks against 2,419 visible references.
- On eight paired lighting views from the same fit-disjoint families, it changed exact positions from 1,296 to 1,297 and extras from 2,781 to 2,780. Exact position-and-ID stayed at 280 and own position-and-ID at 81. Both outputs contained 4,077 blocks against 2,418 visible references.
- Adding strictly recognized clear-sky pixels reached 5,869 exact positions across 36 views, eight more than soft depth alone. It cleared no additional landmark rays, gained zero further exact positions on the fit-disjoint frontal subset and gained one on the paired angles. The narrower candidate rule required matching foreground on both sides of each sky run and made no meaningful difference. [Sky settings](opening_sky_protocol.json)
- Chart-cell projection fitting passed on four frontals and zero paired angles. Restricting the fit to independently corroborated face-normal offsets passed on two frontals and zero paired angles. On Colonnades five charts supported a 5.31-block normal offset, but its median candidate-center displacement against the capture projection rose from 161 to 179 pixels and the left window stayed at 522 of 522 rays blocked. The chart-depth witness produced the same pooled exact scores as the corresponding chart-shift-only arm. [Chart settings](opening_chart_protocol.json) · [Face-normal settings](opening_axis_protocol.json)
- In a label-side audit of Colonnades, the same source RGB sky mask qualified one of the 49 verified blockers using the original model projection and eight using the capture projection. Other candidate blocks still took the fixed output slots. Accurate projection would help localize sky evidence, and the whole-cube sky rule itself covers only a small share of the verified obstructions.

## Replay

Use the existing CPU Torch environment and set `PYTHONPATH` to `.;src` from this checkout. Each source command takes a fresh output directory. Score only after the corresponding source receipt is complete.

1. Run `opening_filter.py --out <frontal-run>` then `opening_score.py --out <frontal-run>` using the scripts under `experiments/product-pattern-and-openings`. The scoring command accepts an optional `--atlas` directory for the comparison sheets.
2. Run `opening_transfer.py stage` then `opening_transfer.py score` with the same `--transfer <prepared-cohort>` and `--out <fresh-run>` for paired angles or lighting.
3. Run `opening_oracle.py --out <frontal-run>` for the landmark-only reference diagnostic. Run `opening_projection_audit.py --out <frontal-run> --axis <chart-normal-frontal-run>` for the projection comparison.
4. `opening_sky.py` stages the exploratory sky tests against the saved depth and adjacency controls. `opening_chart.py` uses the saved sky control, with `--normal-axis` selecting the follow-up. The same frontal and transfer scorers read their staged receipts. The compact score file lists the private artifact root and receipt hashes.
