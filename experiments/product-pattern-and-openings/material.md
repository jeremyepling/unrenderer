# Match material after straightening a visible unit face

The full-tile grayscale and edge matcher followed by chroma recovered 474 of 601 photographed, exactly positioned blocks whose winning patch had usable chart coverage. Spatial RGB recovered 421 on the same samples and learned vocabulary. The pattern-and-color result gained 57 IDs and lost 4. The chart producer's existing ID readout scored 488. A trained chooser reached 152/162 on disjoint families with 6 photographed gains and zero losses against the existing chart readout, with gains on both transfer panels. The main unresolved material handoff is obtaining usable unit-face crops at the other photographed positions.

The 36 frontal-noon adjacency outputs include 18,311 placements, 5,847 exact visible coordinates, 1,408 exact coordinates supported by their winning first-hit patch, 4,240 misses and 12,464 extras. The reference has 10,087 visible blocks. Placement F1 is 41.18%. The 11-frame subset comes from families absent from the 48-frame fit. It has 3,393 visible blocks, 5,354 outputs, 1,841 exact positions and 487 photographed exact positions. Charts covered 6,935 outputs, including 2,059 exact positions and 601 photographed exact positions. All inputs came from development captures.

The chart crop comes from a fixed output's source patch, the recorded screenshot-derived homography, the source surface mask, and the predicted normal. A crop needs a recorded chart cell, 0.65 normal agreement, both projected sides at least 12 pixels, and 75% of the sample points inside source support in both the 12 × 12 whole tile and the central 6 × 6 subwindow. The archive constructed charts partly with atlas matches, so the results measure a material-stage alternative on chart-conditioned images. At prediction time the replay reads RGB, chart and field inputs, the frozen learned head, and the vanilla atlas. Each chart-supported output supplies both scale-matched crops from the same RGB coordinates and the same sprite region per variant. The legacy local crop is a separate 16-native-pixel patch around the winning evidence coordinate, resized to the same 12 × 12 raster.

The RGB comparator is the original exposure-penalized spatial RGB loss. The pattern matcher compares contrast-normalized grayscale and local edge magnitudes, with a small contrast term. Spatial chroma compares two normalized opponent-color channels with weak mean-exposure and global-chroma terms. The combined arm shortlists up to 12 sprites from grayscale and edge costs, then reranks the same orientations with spatial chroma. It uses chroma alone below measured luma standard deviation 0.035. The closed catalog restricts atlas IDs to the frozen learned vocabulary. The open atlas retains all face aliases and evaluates a common candidate beam so the compared losses share the same candidate sprites. The same sampled pixels separately support pooled learned ranks.

## Matched photographic crop recognition

| Crop and slice | Photographed exact positions | Learned winner | Learned on same crop | Spatial RGB | Pattern and edges | Spatial chroma | Pattern then chroma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full tile, all 36 | 601 | 203 | 106 | 421 | 465 | 357 | 474 |
| Full tile, at least 80% actual attributed samples | 554 | 200 | 101 | 409 | 449 | 343 | 457 |
| Full tile, family-disjoint 11 | 162 | 36 | 23 | 135 | 132 | 77 | 149 |
| Full tile, measured textured | 513 | 186 | 96 | 379 | 408 | 317 | 434 |
| Full tile, measured flat | 88 | 17 | 10 | 42 | 57 | 40 | 40 |
| Central quarter of same rectified tile, all 36 | 601 | 203 | 107 | 360 | 434 | 297 | 440 |
| Full tile, family-disjoint angle transfer | 40 | 6 | 8 | 22 | 37 | 28 | 38 |
| Full tile, family-disjoint lighting transfer | 87 | 20 | 13 | 50 | 53 | 27 | 62 |

On the full frontal crop, spatial RGB had 510/601 correct top-five candidates. Pattern plus chroma had 564/601. With the unrestricted face-ID catalog and common candidate beam, spatial RGB had 170 exact top-one names and pattern plus chroma had 216. On the same crop, some visually identical sprites describe multiple models and block IDs, and many non-cube materials could compete. Every observed reference ID in the 36 was already in the learned vocabulary. No released real frames here contained glazed terracotta. The synthetic glaze control exercises those sprites explicitly.

Using the archived Java 26.3 opaque full-cube placement index expanded the pattern-and-color catalog to 384 placeable IDs across 448 sprites. It recovered 440 exact names on the same 601 crops, up from 216 with the broad face-model catalog. The winning sprites include the correct ID among their aliases on 497 crops. Canonical sprite basename breaks equal scores ahead of lexical order. Restricting the lookup to horizontal faces, upward faces or downward faces from the source normal changed only three chroma-only IDs in this photographed subset. The whole-tile combined result on the 162 fit-disjoint photographed crops was 137 exact with the full-cube catalog, 95 with the broad atlas and 149 with the learned-vocabulary catalog. The broader catalog does not depend on learned block names. The real cohort contains only names already in that vocabulary.

## Fixed sparse build scores

| Frozen material policy | All 36 exact coordinate IDs | All 36 photographed IDs | Typed F1 | Fit-disjoint exact coordinate IDs | Fit-disjoint photographed IDs | Fit-disjoint typed F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved learned winner | 1,337 | 395 | 9.42% | 358 | 88 | 8.19% |
| Legacy local spatial RGB | 1,618 | 375 | 11.40% | 736 | 198 | 16.83% |
| Chart spatial RGB, else learned | 1,949 | 613 | 13.73% | 591 | 187 | 13.51% |
| Chart pattern and edges, else learned | 2,104 | 657 | 14.82% | 569 | 184 | 13.01% |
| Chart spatial chroma, else learned | 1,793 | 549 | 12.63% | 461 | 129 | 10.54% |
| Chart pattern then chroma, else learned | 2,137 | 666 | 15.05% | 616 | 201 | 14.08% |
| Chart spatial RGB, else legacy spatial RGB | 2,576 | 714 | 18.14% | 928 | 278 | 21.22% |
| Chart pattern then chroma, else legacy spatial RGB | 2,764 | 767 | 19.47% | 953 | 292 | 21.79% |

Against legacy-only RGB, the final row gains 1,193 exact coordinate names and loses 47. It gains 395 photograph-supported names and loses 3. The material-only export writes the same XYZ coordinates and the same source winning pixels. All five exported arms matched their expected exact-ID counts on decoded readback, across 180 build files. For angle transfer, the chart pattern-and-color arm does better leaving unsupported outputs learned, 564 coordinate IDs and 91 photographed, versus replacing them with legacy RGB, 546 and 86. For lighting transfer, the legacy fallback scores 555 and 147, versus 442 and 123 when retaining learned. The fallback choice is sensitive to viewing conditions.

## Choose between the existing chart ID and the crop matcher

The archived chart's own ID is a stronger control than exposure-penalized RGB on these source-selected cells. It scored 488 of 601 photographed matches overall and 146 of 162 on the 11 fit-disjoint views. Pattern plus chroma scored 474 and 149, with 76 gained and 90 lost overall and 7 gained and 4 lost on fit-disjoint views. Keeping the legacy fallback outside the chart, the archived readout scored 2,695 exact coordinate IDs and 781 photographed IDs, versus 2,764 and 767 with pattern then chroma. On the fit-disjoint 11 the corresponding figures are 938 and 289 for archive, 953 and 292 for pattern then chroma.

The two-choice reference ceiling is 564/601. The fitted chooser saw 155 decisive photographed examples from fitting-family views, with 69 won by the crop matcher and 86 by archive. The same 25 views had 256 agreements on the correct answer and 28 examples where both answers were wrong. The fit uses equal weight per contributing family, a fixed L2 penalty of 0.25, and observable chart method, confidence, patch/crop cues, rank, cost margin and agreement features. The learned features with the largest weights are whether the archived name remains in the crop shortlist, how clearly the combined rank leads its runner-up, and whether standalone grayscale pattern agrees with the crop winner. Leave-one-family-out fit validation scored 128/155 among decisive examples, versus 86 for keeping archive and 47 for the simpler per-method switching rule. The method-only policy selected connected source atlas charts in the full fit.

| Unchanged held-out settings | Photographed chart crops | Archive ID | Pattern then chroma | Method gate | Fitted chooser | Two-choice reference ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 near-frontal noon | 162 | 146 | 149 | 147 | 152 | 153 |
| 8 matched angle replays | 40 | 28 | 38 | 28 | 38 | 38 |
| 8 matched alternate-light replays | 87 | 59 | 62 | 61 | 62 | 64 |

Against archive the fitted chooser gained 6, 10 and 3 photographed IDs respectively, with zero losses on these three evaluations. With the legacy fallback in the 11 fit-disjoint views, the chooser named 949 exact coordinates and 295 photographed IDs. Archive reported 938 and 289, and the crop matcher reported 953 and 292. On the angle transfer the learned fallback gives 571 and 91 with the chooser, 546 and 81 with archive, and 564 and 91 for the crop matcher. On alternate light the legacy fallback gives 543 and 147 with the chooser, 529 and 144 with archive, and 555 and 147 for the crop matcher. The 557/601 chooser total across all 36 includes the fitting views. Carry the chooser as a challenger on frozen real captures. Keep the cropped spatial RGB and existing chart ID controls.

## Fresh-layout material transfer

The separate locked panel uses 16 near-frontal noon frames, one per family absent from the original fit. Selection excluded every layout found in the earlier product, native-scale and camera-relative benchmark manifests. It contains 4,340 visible blocks, 9,476 fixed adjacency outputs, 2,522 exact coordinates, and 816 exact coordinates photographed at their winning patch. The original chart gate accepts 2,742 outputs and 283 of those photographed positions. Both the matcher and chooser ran unchanged with the original saved weights.

| Same 283 photographed crops | Exact IDs |
| --- | ---: |
| Saved learned winner | 62 |
| Archived chart ID | 167 |
| Full-tile spatial RGB | 189 |
| Full-tile grayscale and edges | 208 |
| Full-tile spatial chroma | 137 |
| Full-tile pattern then chroma | 168 |
| Frozen chooser | 259 |
| Two-choice exact-ID reference ceiling | 260 |

Raw exact-ID comparison gives the chooser 93 gains and one loss against the archive. Zigzag Wall accounts for 84 gains through equal-sprite copper IDs. The pinned atlas assigns identical sprite sets to `copper_block` and `waxed_copper_block`, and to `exposed_cut_copper` and `waxed_exposed_cut_copper`. Scoring those verified wax pairs as visually equivalent raises the archived readout to 256 and the chooser to 260, with five gains and one loss. The five visually distinct gains are terracotta recovery in Recessed Loggia, where the archived chart called it podzol. The loss is a true oak log in Log Cabin Stoop. The chooser replaces its correct archived ID with deepslate tiles. The raw exact-ID score remains useful for reproduction, while the alias check measures the gain supported by the image.

The fixed full-tile pattern alone gains 24 names and loses 5 against spatial RGB. The combined policy gains 17 and loses zero on 194 high-contrast crops, 147 against 130. Its frozen chroma fallback names 21 of 89 low-contrast crops, compared with 59 for RGB and 65 for grayscale and edges. Report the total combined regression alongside the textured gain. The same source crops with a central 6 × 6 window give 196 grayscale matches, 171 spatial RGB and 163 combined. On the full sparse builds, the chooser with legacy fallback gives 726 exact coordinate IDs and 303 photographed exact IDs, 10.51% typed F1. With the same outside fallback, archived chart IDs give 576 and 211, 8.34% typed F1. Keeping learned on unsupported outputs instead gives 657 coordinate IDs and 316 photographed IDs with the chooser.

There are 20 visible IDs in the fresh panel. Oak log is the only one outside the learned and closed catalogs, with 166 visible blocks. The unrestricted atlas and opaque full-cube index both include it. The fixed geometry locates 82 logs, of which 30 have exact photographic ownership and 14 also have usable source charts. The archived chart names 8 of those 14, the chooser keeps 7, and both open pattern-and-color matchers independently name 2. The full-cube bank improves open exact IDs on all 283 charted photographs to 100 versus 59 for the broad face atlas. The correct ID is compatible with the winning full-cube sprite on 189 crops. The fresh captures contain no glazed terracotta.

On the 282 cases where the source crop and exact-reference crop can both be measured, the source grayscale matcher names 208, and the exact-reference version names 216. Grayscale and edges with exact corners names 308 of 439 usable photographed faces outside original chart coverage. These tests reinforce work on obtaining more crops with the correct owner and phase. The chooser offers a measured way to preserve strong existing chart IDs while accepting some real material corrections. An exact-ID score that combines wax aliases with visible texture changes should always be paired with the same-sprite check.

## Crop availability and reference diagnostics

The exact-corner diagnostic replaces only the source crop with the recorded projected face quad and first-hit pixel mask at the very same photographed coordinate. Out of 1,408 photographed winners, 1,221 have at least 75% owned samples in the exact full crop. On the 582 with both usable source chart and exact crop, source RGB, pattern, and combination give 417, 458 and 464 correct names. The same matchers using the exact crop give 427, 491 and 475. On the 639 usable exact crops without any original chart, the exact combination gives 473 correct names. Legacy RGB gives 250 and the learned winner 158 on those exact positions. The source chart RMS corresponds to less than 0.15 true tile size on 530 of the 550 paired placements with sufficiently clear source ownership. On that subset the source pattern-and-color arm already has 451 exact names versus 455 with reference corners.

A source-only extension by one four-connected cell draws from a chart with at least four supported recorded witnesses and applies only where the original chart gate abstained. It reached 443 additional outputs and 36 photographed exact positions. Pattern plus color named 19 of those 36, compared with 20 for spatial RGB and 14 for the saved learned winner. Adding this extension to the legacy-fallback policy helped the overall 36 by 34 coordinate IDs and 8 photographed IDs but lost 5 and 6 respectively on the 11 fit-disjoint views. Keep the original crop gate as the next comparison baseline.

Real UV phase search used the same chart samples and the same closed sprites with up to two 12-grid texels of cyclic shift in either direction. Per-crop search changed phase on 36 RGB and 50 pattern-and-color photographed winners. It scored 422 and 473, versus fixed-phase 421 and 474. Cross-fitting a phase from a hash-disjoint half of each chart changed phase on 23 RGB and 29 pattern-and-color winners. It scored 421 and 474. On the 162 fit-disjoint photographed crops, per-crop search fell from 149 to 146 pattern-and-color matches and chart cross-fitting stayed at 149. The fixed arm replayed every measured crop's original ranks. Keep phase search out of the real chart policy unless a new lower-quality crop source has demonstrable phase errors.

## Reproduction

Run from the experiment checkout with `$env:PYTHONPATH='.;src'`, `$env:OPENBLAS_NUM_THREADS='1'`, and `$env:OMP_NUM_THREADS='1'`. The recorded Python is `C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe`. The main private output is `C:/code/minecraft/unrenderer/runs/product-pattern-and-openings-36/material`.

1. Run `material_track.py` to write complete per-output source rankings, exact sampled XY arrays, and chart quads. The gate matches the 36 frozen `product-neighbor-filter-36/adjacency` builds and `product-camera-texture-36/charts` packets by hash. This step reads no labels.
2. Run `material_grade.py` to open nonsealed development labels after the source receipt is complete and score one saved position/ownership policy. It verifies the original placement, ID and owner scores by frame.
3. Run `material_reference.py` for the exact-corner and exact-ownership crop diagnostic. Run `material_panels.py` for 19 examples linking the original RGB crop, chart quadrilateral and selected sprite orientations. Run `material_expand.py`, then `material_grade.py --run <material-expanded>` to replay one-ring extension.
4. Run `material_export.py` to produce source-only typed build alternatives and `material_verify_exports.py` to verify their decoded coordinates, evidence and types against the scored ranking policy.
5. For each of the frozen `transfer` and `transfer-lighting` eight-view panels, run `material_transfer_inputs.py <panel-run> <fresh-selector-json>`, then `material_track.py --panel <panel-run>/panel.json --selector <fresh-selector-json> --charts <panel-run>/charts --builds <panel-run>/builds/adjacency --out <fresh-material-run>`. Score with `material_grade.py --run <fresh-material-run> --reference <panel-run>/scores.json`.
6. Run `material_archive_control.py source`, then `material_archive_control.py grade` to score the old chart IDs. Run `material_catalog.py source` and `material_catalog.py grade` for the opaque full-cube catalog. Run `material_phase_real.py source` and `material_phase_real.py grade` to replay bounded phase and held-chart-cell fitting on the same crops.
7. Run `material_choose.py fit`, `material_choose.py predict`, and `material_choose.py grade`. Both transfer predictions use the same serialized model and `--run <material-transfer-run> --out <fresh-chooser-transfer-run>`, followed by `grade` with the same paths. The model receipt records feature order, normalization, weights, fixed fit view IDs, and family-grouped validation counts.
8. Repeat the transfer recipe on the frozen `fresh-ruler` 16-view geometry panel and score with its fixed adjacency registrations. Use the existing `material-chooser-model.json` weights without refitting. Run `material_vocabulary_audit.py --run <fresh-material> --full-cube-catalog <fresh-cube>/source-receipt.json --chooser <fresh-chooser>` to record genuine vocabulary misses and verified same-sprite wax pairs. Run `material_chooser_panels.py` for the fresh alias, gain and loss examples.

The source and score receipts record the assets, versioned atlas digest, native checkpoint, input RGBs, fixed build and sample-coordinate hashes, code, and alignment artifact. The source branch base is `24b30ba050fc16e625d7ad338077670763c6093e`.
