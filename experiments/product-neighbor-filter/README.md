# Remove unsupported blocks from the camera and texture builds

Filtering at a fixed output count removed 4,169 of 16,634 extras (25.1%) while preserving 395 of 409 correctly placed and named blocks supported by their own pixels (96.6%). Patch vote support with 3D adjacency matched the more elaborate face-and-edge rule across this panel. Use support and adjacency as the simpler cleanup control in the next experiment.

## Before and after

Each sheet shows the same reference, scale and translation. The upper view follows the screenshot direction. The lower view shows depth. All emitted blocks are included. Colors approximate the average atlas sprite for each actual predicted block ID.

- **Split Doorway.** The center pillar kept all eight exact cells in its audited vertical stack. The filter removed five blockers from the 24-cell left front opening and three from the 30-cell right front opening. The back remains too thick and much of the pillar is the wrong material. [Before and after](views/split-doorway-03-v1-p0-near-frontal-noon.jpg)
- **Repeated Arcade.** The center support kept all three cells. Several stray blocks around the facade and base disappear. The two front openings retain the same nine obstructing blocks at the audited wall depth. In the source view, some of the right doorway becomes clearer as extra blocks at nearby depths are removed. [Before and after](views/repeated-arcade-01-v1-p0-near-frontal-noon.jpg)
- **Paired Colonnades.** Four complete post stacks survive. The missing center post remains missing, and the left narrow gap remains blocked in the source view. Stray blocks around the top and sides decrease visibly. [Before and after](views/paired-colonnades-01-v1-p0-near-frontal-noon.jpg)

Across these three cases the face-and-edge rule retained all 39 previously correct post cells out of 46 true post cells. The plain confidence rule retained 37. False fillers in the 126 verified front-plane air cells fell from 42 to 33. Vote count and confidence alone removed more of these blockers (30 and 32 left). This feature audit uses fixed conservative cells and screenshot windows. The world readback verifies the air cells and is read only during scoring. Window rays count a blocking voxel if its front is at least half a block nearer than the recorded visible surface or hits a sky pixel. The photographed reference blocks yield zero obstructions on these rays. [Locked feature masks](landmarks.json) · [Pillar, opening and depth-window counts](views/landmark-scores.json)

More sheets show [Offset Span](views/offset-span-03-v1-p0-near-frontal-noon.jpg), [Recessed Bays](views/recessed-bays-03-v1-p0-near-frontal-noon.jpg) and [Screen Wall](views/screen-wall-03-v1-p0-near-frontal-noon.jpg).

## Fixed-alignment comparison

All 36 frames and 10,087 photographed blocks are the same as in the earlier camera comparison. All methods use the unfiltered camera and texture build's saved integer translation. Each filter keeps the ceiling of 80% of its frame's original output. Uniform thinning shows the mathematical expectation at that budget. It draws no random samples.

| Method | Emitted | Correct position | Position and ID | Same photographed block, position | Same photographed block, position and ID | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Camera and texture before filtering | 22,868 | 6,234 | 1,399 | 1,498 | 409 | 16,634 |
| Uniform thinning, expected | 18,311 | 4,992 | 1,120 | 1,200 | 328 | 13,319 |
| Winner confidence | 18,311 | 5,113 | 1,158 | 1,241 | 351 | 13,198 |
| Patch vote count | 18,311 | 5,820 | 1,331 | 1,396 | 392 | 12,491 |
| Patch votes + 3D adjacency | 18,311 | 5,847 | 1,337 | 1,408 | 395 | 12,464 |
| Patch votes + image face and edge agreement | 18,311 | 5,846 | 1,337 | 1,407 | 395 | 12,465 |

The face-and-edge rule correctly retains 854 more positions than uniform thinning would be expected to retain at the same count. It preserves 8,342 of 8,886 already correct face-adjacent pairs of blocks. The pooled source-view silhouette overlap moves from 67.4% to 68.3% and improves on 31 frames. On 11 frames from eight families excluded from the checkpoint fit, the rule cuts 1,204 extras while keeping 1,845 of 1,975 correct positions, 362 of 372 correctly named positions and 87 of 89 own-pixel matches with the correct ID. The 11 are part of the previously studied development families. All screenshots are near-frontal noon views. [Per-image counts](rows.json) · [Run receipt](receipt.json) · [Silhouette counts](silhouettes.json)

The face-and-edge method adds a small preference for a voxel with one strong same-face or corner witness among adjacent screenshot patches. Strong color transitions weaken a planar link. The 3D adjacency control counts face-sharing neighboring candidate voxels and adds a small weight to patch support. Both methods favor real geometry over chance, yet 68.1% of the retained face-and-edge output is still extra. The tested face and edge evidence is useful as a ranking signal. Its added computation made no convincing gain beyond the simpler adjacency rule. Future tests can explicitly check whether a voxel sticks into an apparent aperture or lies in front of a visible rear surface.

## Reading the colors

The thumbnails are source screenshots. Large cubes are drawn with approximate solid swatches. In Split Doorway the eight audited center-pillar blocks should all be cherry planks. The prediction assigns two cherry planks, three calcite and three cut sandstone before and after filtering. The mismatch is in the saved block IDs as well as the render. The material head is a separate source of error.

The previous atlas experiment compared spatially aligned RGB texels with bounded exposure correction. Atlas top-one performance varied across development folds, while a combined shortlist sometimes retrieved more true materials. A grayscale structure score and separate color score would let us test pattern-first matching directly on frozen placements. Glazed terracotta is a useful patterned slice if available. Smooth palette variants need color to discriminate. [Previous material shortlist experiment](../specialist-evidence/MATERIAL_SHORTLIST.md)

## Replay

The [previous camera run](../product-camera-texture/README.md) supplies all 36 pinned RGB inputs and verified chart caches. The selector reproduced all 36 parent build files byte for byte. It reads source RGB, existing source charts, pretrained fields and the frozen checkpoints. The evaluator opens labels after all builds are staged. No weights were updated. CPU source replay took 19 seconds, of which about two seconds were filtering. Label scoring took about nine seconds on the verification replay.

From this branch checkout on the dataset PC, set `PYTHONPATH` to `.;src` and use the Python environment for the preceding camera run. Run `experiments/product-neighbor-filter/neighbor_filter.py --out <fresh-run>`, then `experiments/product-neighbor-filter/score_filter.py --out <fresh-run>` with the same run path. `review_builds.py --help` lists inputs for reproducing the feature audit and before-and-after sheets. The build JSON files, full scores and source receipt are under `C:/code/minecraft/unrenderer/runs/product-neighbor-filter-36`.
