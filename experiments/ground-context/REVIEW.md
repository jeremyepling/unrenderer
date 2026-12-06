# Independent review of floating and grounded pruning

Neither screenshot-only rule reduces extras while preserving every correct coordinate on both required development panels. The clear-sky rule removes six extras without a loss on grounded exteriors. It removes 47 extras and two correct coordinates on floating builds. The isolated-cell rule removes four extras without a loss on grounded exteriors. It removes ten extras and one correct coordinate on floating builds. Both rules preserve all correct coordinate-plus-ID matches and all photographed placements in this replay.

| Panel | Images / families | Visible | Correct coordinates | Position + ID | Photographed positions | Photographed position + ID | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Floating | 36 / 26 | 10,087 | 5,847 | 2,876 | 1,408 | 800 | 12,464 |
| Grounded exterior | 72 / 4 | 52,524 | 12,123 | 849 | 39 | 5 | 72,624 |
| Interior | 36 / 2 | 7,344 | 2,583 | 173 | 19 | 0 | 41,946 |

| Panel | Keep-only rule | Extras removed | Correct coordinates lost | Position + ID lost |
| --- | --- | ---: | ---: | ---: |
| Floating | Clear-sky winning patch | 47 | 2 | 0 |
| Floating | Isolated candidate | 10 | 1 | 0 |
| Floating | Recorded target-owner mask | 408 | 21 | 2 |
| Grounded exterior | Clear-sky winning patch | 6 | 0 | 0 |
| Grounded exterior | Isolated candidate | 4 | 0 | 0 |
| Grounded exterior | Recorded target-owner mask | 37,175 | 425 | 0 |
| Interior | Clear-sky winning patch | 0 | 0 | 0 |
| Interior | Isolated candidate | 0 | 0 | 0 |
| Interior | Recorded target-owner mask | 442 | 9 | 0 |

All paired changes are measured against the archived build after adjacency selection and material assignment. The replay freezes the unfiltered parent's overlap-maximizing integer translation, applies zero rotation and retains the saved ID and winning sample for each surviving block. I checked the replay code and reconciled per-frame losses with the difference in each reported count on all 144 frames. The clear-sky rule found qualifying pixels in all 72 exterior and 36 floating images, yet removed extras in only five and eight frames respectively. No interior image contained qualifying pixels. The floating coordinate losses were full cubes in Hip Roof and Offset Span. The exterior oracle removed 424 correct full-cube positions and one fence or gate position. Its removed extras included 37,110 whose predicted shape is unresolved. Shape denominators and remaining counts are in the receipt. [Replay protocol](README.md) · [Scores by panel and shape](scores.json)

The target-owner mask keeps only winners with a positive recorded first-hit target owner. Every coordinate supported by its own photographed block necessarily passes that test, so the oracle's zero photographed losses follow from its definition. It removes about 51% of the exterior extras while losing 425 coordinate hits whose winning patch lacks a first-hit target owner. It also leaves extras supported by a patch depicting a different target block. The result measures how many emitted cells this specific label-guided rule can remove. The mask gives no independent validation of screenshot segmentation.

The exterior labels include authored terrain, paths and foundations. The interior labels include authored floors. Ambient terrain beyond the authored capture can be visible while having no recorded target owner. The saved label roster merges authored scenery with the structure, so neither a material filter nor a common-height cutoff defines a structure-only target. Both datasets use the same archived hybrid checkpoint and calibration fingerprints. Their families, materials, geometry, views, lighting and fit exposure vary together. Twenty-five of the 36 floating views are from families seen by the historical camera fit. The V2 exterior and interior panels also use different pitch ranges. The observed gap therefore describes these panels. Causal evidence about ground would require the same builds and camera views in controlled ground and floating conditions. [V2 label audit](../realistic-v2-pilot/DATA_REVIEW.md) · [Historical floating fit receipt](https://github.com/jeremyepling/unrenderer/blob/9309a7c/experiments/product-camera-texture/receipt.json)

## Camera evidence

The separate archived geometry replay supplies recorded values and scores each intervention with its own unfiltered parent's translation-only fit. With the same frozen material head on the V2 exteriors, photographed placements rise from 39 to 2,616 with recorded rotation, to 63 with recorded first-hit depth alone, and to 13,816 when both are supplied. The interior counts are 19, 83, 13 and 844. Giving the decoder the exact photographed block center further raises the results to 45,786 and 6,385. These interventions support camera orientation, metric depth and patch-to-block center association as separate targets for diagnosis. Their effects interact. The exact-center intervention has access to which block owns the patch, so its gain gives no estimate of what a learned estimator would achieve. [Archived geometry diagnostics](../v2-geometry-diagnostic/RESULTS.md) · [Context-specific geometry scores](scores.json)

The replay tests clear sky as a background cue. An RGB-derived horizon, ground plane or ground mask remains untested. A horizontal plane can constrain the direction of gravity, while rotating around that direction leaves the plane unchanged. Absolute heading still requires evidence that distinguishes the world-axis directions. A controlled ground-cue experiment would score a frozen screenshot-only cue with and without the same authored ground context, compare to an otherwise identical camera estimator, and let the cue abstain where evidence is missing. Score oriented geometry and paired correct-cell losses using the common visible targets when a change in scenery causes occlusion.

**Decision.** Retain the archived build as the comparator. Reject both tested filters as defaults under the zero-lost-coordinate criterion. Retain the target-owner mask and recorded camera and depth substitutions as diagnostic controls. Test an optional ground cue with matched captures before treating ground as a source of camera or pruning gains. This was a replay of saved outputs with no fitted weights or production change.
