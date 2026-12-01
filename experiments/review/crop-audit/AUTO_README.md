# Automatic crop screen

An automatic pass found 48 of 288 saved source chart cells on 23 of the 36 development frames that crossed at least one diagnostic threshold. It found 11 cells that covered less than half of a face despite at least 99% exact-face sample purity and four visible reference corners. For example, Recessed Loggia 03, chart `mask-2` cell `[16,2]`, covered 165 of 3,393 visible face pixels (4.86%). Every retained sample landed on that face. None of the 288 cells repeats any of the three cells in the [initial audit](README.md).

| Descriptive flag | Selected cells |
| --- | ---: |
| Less than half the visible face within the source quad | 36 |
| Source area less than half the nominal face area | 21 |
| Source area greater than twice the nominal face area | 2 |
| Corner RMS greater than a quarter of the mean projected side length | 47 |
| Less than 75% of retained samples on the exact face | 29 |

Flags overlap. Of the 29 low-purity cells, five kept samples with zero hits on the anchored face. All 288 cells had an anchored face and all four requested measurements. Twenty anchored faces had fewer than four visibly marked reference corners, including eight flagged cells. The screen uses the pixels actually visible for coverage, so hidden corners alone do not reduce that measure.

## Procedure

1. Use the 36 frames from the archived material run, with 30 train and six validation frames from the development data. Before opening labels, deduplicate source rows by frame, chart ID and cell UV, keeping the first archived row for each key. Select the eight smallest SHA-256 hashes of the compact JSON encoding of `[frame, chart ID, [u,v]]` per frame. The archive offered 3,127 distinct cells. No material ranking result or review response enters the selection.
2. Use the original winner anchor's reference face at the saved evidence resolution. Measure projected area ratio, the share of visible first-hit pixels within the quad, corner error and exact-face sample purity in the native image. The [initial audit](README.md#definitions) defines the coordinate conventions. Unit coordinates of the quad help tell a small crop from a shifted crop. Corner error captures scale and placement together and can also indicate a crop on a different face. It does not isolate atlas texture phase or diagnose the cause.
3. Record every selected cell. Background and invalid anchors make face-based measurements unavailable. Invalid projections and absent retained samples leave the affected metrics missing with reasons. If a cell has retained samples and none belongs to the anchored face, its measured sample purity is zero. Thresholds are descriptive screening rules. They have no calibrated interpretation as product confidence.

This is an evaluation of crops for which the archived source already produced a chart. The equal-per-frame sample cannot estimate error prevalence across the whole dataset, account for placements with no charts, or demonstrate performance on an untouched test set. The source supplied the chart and anchor. Reference data only graded the stored evidence. No new inference, fitting, or crop repair ran.

## Next check

Use automatic checks across matched, independent development frames to compare a crop change against the current crop producer. Freeze positions, ranker and catalog first. Report newly usable faces, visible coverage, exact-face purity, invalid cases and final position-plus-ID changes. Human review is useful for a few cases where the cue is genuinely ambiguous, such as choosing the true tile period over an internal motif or judging depth order when a disconnected face has no measurable setback. No new human review is needed for the current findings.

## Reproduce

Run from the repository root with NumPy and Pillow. The script checks the archived input hashes and prints [AUTO_RESULTS.json](AUTO_RESULTS.json). Its optional `--builds` argument points to the frozen adjacency builds if they have moved.

```powershell
$env:PYTHONPATH = '.'
python experiments/review/crop-audit/automatic_scan.py --dataset <dataset-root> --run <material-run> --panel <geometry-panel-json>
```
