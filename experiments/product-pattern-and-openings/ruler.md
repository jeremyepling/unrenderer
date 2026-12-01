# Block pitch, phase and depth calibration

Keep the existing chart pitch and phase. Carry a bounded fallback for the camera and texture multiplier as an experimental challenger. A verified chart recovered useful **whole-build** scale on four previously abstained frontal screenshots, while applying the same scale only inside the chart added extra blocks. All four affected families appeared in the frozen camera fit, and the fixed eight-angle family-disjoint panel contained zero cases where the fallback could activate.

## Whole-sprite pattern and phase

The incumbent uses cached texture charts as metric depth witnesses and takes an equal-weight median across independent charts. The challenger checks an existing chart's sprite hypothesis by comparing grayscale and unsigned edges after per-cell contrast normalization. It offers 14 fixed pitches relative to the chart, including half-size and double-size, eight sprite orientations and translation around the full sprite. It fits on one checkerboard of chart cells, then requires the same pitch and phase to beat distinct alternatives on the other checkerboard. The source threshold and the original depth gate set when it can replace the incumbent. A second arm uses atlas verification to select charts and keeps their original homographies. A synthetic calcite control recovered all three tested scales (0.5×, 1×, 2×) and both imposed offsets under uneven lighting.

The evaluator compares charts on identical photographed owners on the dominant signed face plane. Good metric pitch requires at least six owners, a concentrated unit pitch signature and median absolute center-depth error within half a block. Good pitch and phase additionally requires at least six visible face centers and a median maximum-axis wrapped phase error within 0.15 block. A reference chooser measures the ceiling over the actual emitted options. Its labels are used only for scoring.

| Development panel | Emitted charts | Atlas-verified charts | Incumbent good pitch / pitch and phase | Atlas effective good pitch / pitch and phase | Reference choice over offered pitches / phases | Frames with good chart available / used by incumbent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 36 frontal | 196 | 79 | 91 / 89 | 91 / 89 | 95 / 91 | 34 / 27 |
| 8 angles from fit-disjoint families | 53 | 17 | 22 / 21 | 22 / 21 | 22 / 21 | 8 / 6 |

All 96 verified atlas results use 1× chart pitch. On the 79 frontal charts it could verify, median phase error stayed at 0.008 block, with two improving and three worsening. The reference measured 94 unit signatures on the frontal set and one concentrated 3× depth signature, corresponding to a chart pitch near one third of a block. The latter was an unused chart on Hip Roof that fell short of atlas verification. The remaining 101 frontal charts had no concentrated harmonic signature under the fixed supporting-owner rule. Atlas verification also lacked a sprite shared by both spatial folds on 107 frontal charts, and rejected eight for ambiguous phase and two for ambiguous pitch. The original gate used 43 frontal charts, all with good metric pitch and phase. The atlas-tested options therefore leave little room for pitch or phase reranking at this handoff.

## Natural output on the 36 frontal views

Each method receives one whole-build integer translation chosen by coordinate overlap. A photographed match requires that the build's winning image patch depicts the exact registered block. The panel contains 10,087 visible blocks. Every saved affine, inverse-intercept and incumbent multiplier score, build fingerprint, source gate and wide pose decision replayed exactly.

| Method | Photographed coordinate and ID | Photographed coordinate | Correct coordinate and ID | Correct coordinate | Extras | Placement F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Affine depth | 318 | 1,141 | 1,352 | 6,048 | 20,190 | 33.30% |
| Inverse-intercept ruler | 371 | 1,317 | 1,321 | 5,859 | 16,126 | 36.54% |
| Incumbent multiplier | 409 | 1,498 | 1,399 | 6,234 | 16,634 | 37.83% |
| Atlas-verified pitch and phase | 408 | 1,492 | 1,400 | 6,233 | 16,626 | 37.84% |
| Atlas-verified original chart selection | 408 | 1,492 | 1,399 | 6,233 | 16,625 | 37.84% |
| Bounded fallback, chart only | 409 | 1,501 | 1,398 | 6,234 | 16,893 | 37.54% |
| Bounded fallback, whole build | 432 | 1,658 | 1,430 | 6,295 | 15,034 | 40.08% |

The atlas variants exactly reproduce the incumbent build on each of the eight fit-disjoint angled screenshots. The multiplier yields 61 photographed coordinate-and-ID hits, 216 photographed coordinate hits and 3,287 extras in 2,419 visible target blocks on that panel.

## Why the fallback helps

Seven of nine frontal abstentions still had a good chart. Five reached the original per-chart geometry and texture checks and then failed the frame-wide inverse-intercept bound. Offset Span and Paired Colonnades had insufficient spanning or trusted chart support. The fallback tests only shift-bound abstentions. It requires the held-out atlas check and at least 12 original geometric anchors, ranks charts by anchor count then median absolute inverse-depth deviation, and bounds the multiplier at 0.5× to 2×. It also requires at least 64 foreground patches inside witnessed cells, away from cell borders, with DA2 inverse-depth residuals near the original chart fit. The two arms use identical depth values on those patches. The chart-only arm keeps incumbent depth elsewhere, and the whole-build arm applies the scale to all foreground depth.

| Activated frontal view | Fallback scale | Photographed coordinate and ID, incumbent → whole build | Extras, incumbent → whole build |
| --- | ---: | ---: | ---: |
| Deck Bridge 01 | 0.697× | 1 → 7 | 419 → 183 |
| Parallel Sheds 00 | 0.543× | 0 → 5 | 951 → 314 |
| Recessed Bays 01 | 0.698× | 7 → 19 | 472 → 152 |
| Stacked Balconies 01 | 0.678× | 0 → 0 | 578 → 171 |

Each of the five shift-bound frames had a single original eligible chart with 19–58 anchors. All five passed the atlas check and anchor minimum. Projecting Oriel 01 abstained because its 0.455× scale fell outside the fixed bound. The other four each had 3,854–10,650 patches supporting the correction. In this frontal cohort, the atlas check confirms the already eligible charts and the scale guard determines which four fallbacks activate.

The reference chooser selects the whole-build arm on all four active views. Mean absolute camera-depth error over 605 photographed owners falls from 6.89 blocks to 5.92 with chart-only scaling and to 1.25 with whole-build scaling. The 440 owners outside the mask also benefit from whole-build scaling, with error falling from 7.23 to 1.62 blocks. Pooled over all 36, the fallback increases photographed coordinate-and-ID matches from 399 to 429 at 19,812 outputs per arm. Its separately registered gain depends on placement freedom. Reusing the affine shift reduces natural photographed coordinate-and-ID matches from 232 to 224 and correct coordinate matches from 5,170 to 4,946.

The two bounded fallback arms reproduce the incumbent on all eight family-disjoint angles because none reaches the global shift bound. A separate conditional test took one left and one right noon screenshot of each of the four layouts that activated from the frontal view. The layouts and captures were absent from the frozen camera fit, while all four families appeared in it. The chosen layouts were shared with the discovery panel. The source thresholds stayed fixed.

The fallback activates on three of the eight conditional screenshots. It selects 0.594× on Parallel Sheds left, 0.619× on Recessed Bays left and 0.628× on Stacked Balconies right. The other five replay the incumbent. The original gate accepted one, abstained for lack of spanning support on two and reported disagreement between charts on two. Across the three active screenshots, the whole-build arm wins the reference chooser each time, and mean absolute depth error over 616 photographed owners falls from 6.83 blocks to 1.98. The chart-only arm reaches 6.12 blocks. For the 514 owners outside the chart mask, the whole-build error falls from 6.70 to 2.29 blocks.

| Natural output on the 8 conditional angles | Photographed coordinate and ID | Photographed coordinate | Correct coordinate and ID | Correct coordinate | Extras | Placement F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Incumbent multiplier | 9 | 17 | 210 | 781 | 4,802 | 22.18% |
| Bounded fallback, chart only | 9 | 33 | 201 | 807 | 4,920 | 22.46% |
| Bounded fallback, whole build | 19 | 138 | 151 | 816 | 3,374 | 28.89% |

At 4,157 outputs per arm, the whole-build correction moves photographed coordinate-and-ID matches from 7 to 19. It reduces ordinary correctly placed IDs when the photographed-patch requirement is omitted. At the fixed affine shift, photographed coordinate-and-ID matches fall from four to zero, and correct coordinates from 720 to 492. Carry the fallback for freestanding output only. The next evaluation needs independently selected families with adequate shift-bound cases to observe activation.

The prior 24-screenshot native-scale panel gives a separate coverage check. It spans 12 fit-disjoint families and excludes all four triggering layouts. Its exact RGB frames are disjoint from the product panels, though it shares two other layouts through different captures. The original ruler accepted 13, had insufficient support on 10 and reported chart disagreement on one. The bounded fallback therefore activates on zero of the 24 and reproduces the saved build on all 24. Those outputs retain 151 photographed coordinate-and-ID matches, 765 photographed coordinate matches and 10,385 extras. The two fit-disjoint panels together have 32 screenshots and zero activated fallbacks. [Native-scale panel and frozen comparator](../specialist-evidence/NATIVE_SCALE.md)

## Replay

Run from the `product-pattern-and-openings` worktree. The frozen panel and chart receipts come from `product-camera-texture-36` and the existing eight-angle transfer. The runner verifies saved source, checkpoint and scorer fingerprints. It writes every source decision and build before accessing first-hit labels for scoring. The final receipt records input, code and output digests and durations. No optimization steps or sealed examples were used. [Compact scores and receipts](ruler-results.json)

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD"
$env:OPENBLAS_NUM_THREADS = '1'
$python = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$run = 'C:/code/minecraft/unrenderer/runs/product-pattern-and-openings-36'
$runner = 'experiments/product-pattern-and-openings/ruler_experiment.py'
$native = 'C:/code/minecraft/unrenderer-worktrees/specialist-evidence/runs/native-scale-panel'
& $python $runner --out "$run/ruler"
& $python $runner --local-abstentions --out "$run/ruler/local"
& $python $runner --prior "$run/transfer" --expect-frames 8 --local-abstentions --out "$run/ruler/local-transfer"
& $python $runner --prior "$run/transfer-triggers" --expect-frames 8 --local-abstentions --out "$run/ruler/conditional"
& $python $runner --prior $native --expect-frames 24 --local-abstentions --out "$run/ruler/native24"
& $python experiments/product-pattern-and-openings/ruler_tiles.py "$run/ruler/local"
& $python experiments/product-pattern-and-openings/ruler_tiles.py "$run/ruler/conditional" --panel "$run/transfer-triggers/panel.json" --examples recessed-bays-01-v1-p0-left-noon
& $python experiments/product-pattern-and-openings/ruler_receipt.py "$run/ruler" experiments/product-pattern-and-openings/ruler-results.json --conditional --native24
```
