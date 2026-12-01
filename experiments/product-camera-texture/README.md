# Camera and texture scale on 36 player-selected screenshots

Use the camera and texture multiplier as the leading experimental method for freestanding builds. It recovers more coherent structures across families. Excess blocks, incorrect materials and sensitivity to whole-build alignment still limit practical use.

## What the builds look like

Each sheet shows the original screenshot, the photographed reference blocks, the saved Native RGB build and the camera-plus-multiplier build. Both rows use orthographic views and preserve every emitted block. The lower view exposes depth. Material colors approximate the average atlas sprite. The reference contains visible blocks only.

- **Repeated Arcade.** The RGB model filled most of the openings. Camera and texture recover a long base, two openings and a central support. The upper band still has incorrect pink blocks. Exact placements supported by the correct photographed block and material increased from zero to 56. Extras fell from 405 to 180. [Front and oblique views](views/repeated-arcade-01-v1-p0-near-frontal-noon.jpg)
- **Split Doorway.** This family was absent from fitting. Two openings and a central pillar are legible in the challenger, with a straighter base. The oblique view reveals a bulky rear wall, and much of the pink pillar is assigned a pale material. Photographed positions went from 5 to 95, including 3 to 13 with the correct ID. Extras fell from 413 to 272. [Front and oblique views](views/split-doorway-03-v1-p0-near-frontal-noon.jpg)
- **Paired Colonnades.** Both models struggle. The challenger opens gaps between some posts, but spreads the structure too wide and adds scattered blocks above and behind it. Its silhouette overlap falls from 52.6% to 36.2%, extras go from 659 to 912, and neither method correctly places and names a block from its own pixels. The texture gate abstained here. [Front and oblique views](views/paired-colonnades-01-v1-p0-near-frontal-noon.jpg)
- **Offset Span.** The RGB build collapses the platform and legs into a loop. The challenger recovers a recognizable platform on legs, yet overshoots the span and produces a trail of stray blocks. It has zero exact same-block placements. The texture gate abstained, so the improvement in appearance comes from camera and depth. [Front and oblique views](views/offset-span-03-v1-p0-near-frontal-noon.jpg)

Additional sheets cover [Recessed Bays](views/recessed-bays-03-v1-p0-near-frontal-noon.jpg), [Offset Keep](views/offset-keep-02-v1-p0-near-frontal-noon.jpg) and [Screen Wall](views/screen-wall-03-v1-p0-near-frontal-noon.jpg). Examples illustrate gains and failures selected after scoring. The aggregate measures below cover the complete panel.

## Matched results

The primary comparison was the frozen texture multiplier versus saved RGB. Each natural-count build receives one integer translation chosen by coordinate overlap with the visible reference. A photographed match additionally requires its winning image patch to depict that same block.

| Natural output | Visible positions matched | Position and ID | Photographed positions matched | Photographed position and ID | Extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saved Native RGB | 3,154 | 548 | 122 | 40 | 16,465 |
| Camera and affine depth | 6,048 | 1,352 | 1,141 | 318 | 20,190 |
| Camera and texture intercept | 5,859 | 1,321 | 1,317 | 371 | 16,126 |
| Camera and texture multiplier | 6,234 | 1,399 | 1,498 | 409 | 16,634 |

All 36 screenshots were absent from the fit and cover 10,087 visible blocks. The original receipt matched on all saved RGB build hashes. Coordinate hits increased on all 36. On the 11 screenshots from eight families absent from the 48-image camera fit, exact coordinate plus material rose from 72 to 372 out of 3,393, photographed exact matches rose from 3 to 89 and extras fell from 4,856 to 4,713. These are previously studied development families. All views are near-frontal noon captures with full-cube visible blocks. [Frame-level counts and shifts](rows.json) · [Aggregate metrics and hashes](receipt.json)

After registration, the rendered silhouette overlaps the screenshot foreground by 56.2% for RGB and 67.4% for the challenger (pooled intersection over union). The challenger improves 30/36 views. A ray-box check at every fourth native pixel reproduced the reference mask exactly on all 36. Exact matching face-adjacent pairs of block coordinates increased from 4,131 to 8,886 of 15,073 reference pairs. Adjacency F1 rose from 15.0% to 32.3% and improved on all 36. Neither shape measure requires the correct material. [Silhouette counts](silhouettes.json) · [Adjacency counts](views/adjacency.json)

## Where texture helps

Camera and depth account for most of the gain over RGB. The texture gate accepted 27 views and reproduced the affine build on the other nine. At 21,351 total outputs for each camera arm, affine to multiplier increases photographed exact matches from 307 to 406 and reduces extras from 15,893 to 15,264. The equal-count diagnostic preserves each arm’s ordinary whole-build translation. Applying the affine translation to both arms instead reduces the multiplier's photographed exact matches to 229. A freestanding build can move as a whole. Attaching a wall at a prescribed origin is a harder test.

Keep the affine control alongside the multiplier. The next experiment should test whether requiring agreement among neighboring blocks can remove unsupported placements while preserving openings and the gains on fit-disjoint families. Use the same frozen panel, retain all abstentions, and verify on angled views before treating the result as general.

## Execution record

- Code and evaluator base `8aec809` on `experiment/specialist-evidence`. The existing source staging and scoring functions in `evaluation/native_scale_score.py` were reused. The previous study documents the checkpoint sources, chart model files and commands. [Frozen scale protocol](../specialist-evidence/NATIVE_SCALE.md)
- The exact [36-frame cohort](cohort.json) has 30 producer-train and six producer-validation frames. Source inputs were RGB and fixed native intrinsics. The scorer used the recorded camera for diagnostics and rendering. No optimization steps were taken.
- The pinned CPU builder generated 196 charts in 494 seconds on six processes. A previously captured canary reproduced its chart and sampled depth and normal fields exactly. Camera source staging took 36 seconds, followed by 43 seconds of scoring. [Cache verification](chart-verification.json)
- Local run scripts, cache, every build and full receipt are under `C:/code/minecraft/unrenderer/runs/product-camera-texture-36`. The full scores SHA-256 is `fa2b702aaf7132b637623d26d557227a785d987189a936652bdf3f8bff90f8d0`. The local replay uses `prepare_charts.py` then `score_camera_texture.py` in that directory. The lightweight report scripts in this folder accept explicit inputs via `--help`. [Related ownership experiment](https://github.com/jeremyepling/unrenderer/issues/1)
