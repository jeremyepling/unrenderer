# Background and ground context on saved builds

The experiment replays the archived V1 hybrid with its calibrated multiplier, 80% adjacency selection, and pattern and chroma matcher with additional photographed faces. It uses the same historical camera, material and calibration fingerprints on both datasets. The V2 build files already contain the emitted block IDs. On V1, the replay uses the saved adjacency roster and the extra-face IDs from the archived material rankings. It checks the original unfiltered parent and emitted build's scores on every frame before interpreting any filter results.

## Development panels

| Panel | Images | Families | Detail |
| --- | ---: | ---: | --- |
| V2 grounded exterior | 72 | 4 | Three construction tiers, three views and two lights per scene |
| V2 interiors | 36 | 2 | Three construction tiers, three views and two lights per scene |
| V1 floating | 36 | 26 | Historical product views of void-floor captures, including 30 train-source and six validation-source frames |

The source dataset and scene setups vary together across the panels. Within each panel the comparisons use identical screenshots, parent votes, material decisions and reference rosters. V2 includes photographed authored scenic terrain, paths and floors. Its labels do not give a reliable structure-versus-terrain role. Zero first-hit target ownership can include visible sky, ambient terrain or other context outside the captured target roster. The replay never classifies terrain by block ID, height or image color. A repeated view or lighting version remains another observation of its family's build.

## Keep-only comparisons

- **Historical hybrid.** Use the frozen build after 80% adjacency selection and material assignment. Keep the unfiltered multiplier parent as the registration and support reference.
- **Clear-sky winning patch.** Remove an emitted block when all 16 pixels around its winning 4 × 4 source patch agree with the clear-blue color on both side borders at their respective rows. This uses the [archived sky color thresholds](https://github.com/jeremyepling/unrenderer/blob/b5fd9f1/experiments/product-pattern-and-openings/opening_sky_protocol.json). The experiment applies a hard winning-patch filter. The archived sky experiment applied a soft penalty across rays through a candidate. The selector uses source RGB and frozen winning pixels.
- **Isolated candidate.** Remove an emitted block when it lacks a face-sharing neighbor in the full multiplier parent. The selector sees only the frozen source-predicted coordinates. A face-sharing neighbor can itself be an extra, and a correct part can appear isolated after reconstruction error.
- **Target-owner oracle.** Remove an emitted block whose winning patch lacks a positive first-hit target owner under the established nearest-neighbor sampling rule. A surviving patch can belong to a different target block. The oracle can remove a correct coordinate when an incorrect winning patch happened to land there. It necessarily preserves every placement already supported by its own winning photograph patch. It measures one kind of label-guided pruning, with limited claims about separating ambient ground from a build.

The unfiltered baseline parent determines a single global integer translation per image by maximum coordinate overlap, using the established lexicographic tie rule. The alignment stays fixed for every filter. Rotation is zero. Exact coordinate, coordinate plus exact ID, and winning-patch ownership are separate outcomes. An extra is any predicted position outside the visible target roster after registration, even if the original world contains an unseen block there. Keep-only candidates preserve the full dictionary of the retained blocks, including their IDs and pixel witnesses. Paired counts identify exactly which baseline hits or extras each rule removes. Reference shape totals use the evaluated labels where available. The extras estimate shape from each panel's label catalog and places ambiguous IDs, including slabs with unknown state, under unresolved.

## Results

| Panel | Visible | Hybrid output | Hybrid exact position | Hybrid exact position and ID | Hybrid photographed position | Hybrid photographed position and ID | Hybrid extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 grounded exterior | 52,524 | 84,747 | 12,123 | 849 | 39 | 5 | 72,624 |
| V2 interior | 7,344 | 44,529 | 2,583 | 173 | 19 | 0 | 41,946 |
| V1 floating | 10,087 | 18,311 | 5,847 | 2,876 | 1,408 | 800 | 12,464 |

| Panel | Rule | Extras removed | Correct positions removed | Correct position and ID removed | Photographed positions removed | Photographed position and ID removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exterior | Clear sky | 6 | 0 | 0 | 0 | 0 |
| Exterior | Isolated candidate | 4 | 0 | 0 | 0 | 0 |
| Exterior | Target-owner oracle | 37,175 | 425 | 0 | 0 | 0 |
| Interior | Clear sky | 0 | 0 | 0 | 0 | 0 |
| Interior | Isolated candidate | 0 | 0 | 0 | 0 | 0 |
| Interior | Target-owner oracle | 442 | 9 | 0 | 0 | 0 |
| Floating | Clear sky | 47 | 2 | 0 | 0 | 0 |
| Floating | Isolated candidate | 10 | 1 | 0 | 0 | 0 |
| Floating | Target-owner oracle | 408 | 21 | 2 | 0 | 0 |

The perfect first-hit support filter removed 51.2% of exterior extras, 1.1% of interior extras and 3.3% of floating extras. Every remaining extra under that oracle started with its winning patch on a different photographed target block. All 36 floating images and 72 exteriors contained at least one patch that matched the clear-sky rule, while the 36 interiors contained none. The candidate's very small effect on exterior output therefore does not measure the full oracle opportunity. The exterior oracle's 425 correct-coordinate losses included 424 full cubes and one fence or gate. The nine interior losses and 21 floating losses were full cubes. Unresolved predicted shapes account for 37,110 of 37,175 exterior extras removed by the oracle. The archived material head emits an ID without an evaluated block state, and many of these predicted IDs lack an unambiguous shape under the reference catalog.

| Panel and slice | Frames | Visible | Hybrid photographed positions | Hybrid photographed positions and ID | Oracle extras removed | Oracle correct positions removed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exterior full blocks | 24 | 16,896 | 8 | 1 | 12,411 | 135 |
| Exterior structural details | 24 | 17,712 | 14 | 1 | 12,288 | 147 |
| Exterior decorative details | 24 | 17,916 | 17 | 3 | 12,476 | 143 |
| Interior full blocks | 12 | 2,202 | 5 | 0 | 143 | 9 |
| Interior structural details | 12 | 2,560 | 6 | 0 | 123 | 0 |
| Interior decorative details | 12 | 2,582 | 8 | 0 | 176 | 0 |
| Floating train-source | 30 | 8,160 | 1,108 | 621 | 371 | 19 |
| Floating validation-source | 6 | 1,927 | 300 | 179 | 37 | 2 |

### Archived camera and depth interventions

Each changed V2 decoder uses the original translation-only alignment of its own unfiltered parent, which also accounts for its native placement origin. These pre-texture rows use the saved learned material head, so their photographed ID counts use a different material policy from the hybrid counts above. The recorded-camera arm substitutes recorded rotation. The depth arms substitute recorded first-hit depth or exact owner-center geometry. The final arm additionally changes which source patches are eligible. These interventions diagnose camera and depth, with no new model fits. The replay has no inferred ground-plane, terrain-mask or horizon intervention and no comparable saved geometry oracle for the floating panel.

| Panel | Saved geometry | Exact positions | Photographed positions | Photographed positions and ID | Extras |
| --- | --- | ---: | ---: | ---: | ---: |
| Exterior | Historical source | 12,123 | 39 | 4 | 72,624 |
| Exterior | Recorded camera | 18,367 | 2,616 | 287 | 66,686 |
| Exterior | First-hit depth | 19,104 | 63 | 18 | 71,505 |
| Exterior | Recorded camera and first-hit depth | 42,294 | 13,816 | 1,297 | 48,437 |
| Interior | Historical source | 2,583 | 19 | 0 | 41,946 |
| Interior | Recorded camera | 3,489 | 83 | 5 | 41,095 |
| Interior | First-hit depth | 1,976 | 13 | 0 | 6,211 |
| Interior | Recorded camera and first-hit depth | 4,546 | 844 | 26 | 3,575 |

Using recorded depth alone on the interiors brings output from 44,529 blocks down to 8,187 along with a loss of 607 correct positions and six photograph-supported positions. The camera-and-depth arm gains 1,963 correct positions and 825 photograph-supported positions over the historical source on interiors. On exteriors it gains 30,171 correct positions and 13,777 photograph-supported positions. These gains justify measuring what source cues can improve camera and depth while keeping the photographed target contract.

**Decision.** Reject both keep-only selectors as experiment defaults. The exterior oracle shows room to improve target/background separation, but even perfect first-hit membership with this rule loses some correct coordinates. Prioritize camera and depth accuracy as the next experimentally supported avenue. A ground-derived pose cue remains a hypothesis that needs a source-only, paired test with a documented fallback on floating scenes.

## Reproduce

From the diagnostic checkout, using the visible-block V1 and V2 data roots and existing run receipts:

```powershell
& 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe' `
    experiments/ground-context/replay.py `
    --runs C:/code/minecraft/unrenderer/runs `
    --grounded-root C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/realistic-training-pilot-v2/training-data `
    --floating-root D:/MinecraftDatasets/visible-block-training-v1 `
    --out C:/code/minecraft/unrenderer/runs/ground-context/20261206/full
```

Pass `--smoke` with a fresh output directory for one frame per scene context. The replay checks the hashes in [protocol.json](protocol.json), checks every selected frame receipt and source input, and verifies the original translation-only scoring counts against the archived outputs. It reads only the specified development panel manifests. The output includes `scores.json`, the aggregate counts by panel, tier or split and shape, and `frames.json`, the per-image scores. `witnesses/` contains filter build dictionaries and image points. `examples/` contains source RGB with four-view overlays. Teal marks retained photograph-supported blocks, orange marks removed extras, gold marks removed correct coordinates and violet marks removed photograph-supported coordinates. Each dot marks a winning image patch.
