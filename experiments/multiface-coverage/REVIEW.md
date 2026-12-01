# Independent review of complementary-face evidence

**Decision.** Retain all-face material scoring for a source-only experiment once the pipeline can recover and assign two complementary crops to the same block. The upright-log probe establishes that the second face can improve material ranking when reference extraction supplies both faces. Keep the current coherent-layout arm as an experimental comparison. No weights or runtime defaults changed.

## What the comparison measures

Both reference-assisted arms start with the same 1,191 atlas IDs, photographed RGB, fixed blocks, and texture costs. The reference supplies each face's projected corners and exact first-hit ownership mask. Each retained face has at least 64 owned image pixels and an owner match for at least 75% of the rectified sample grid. The one-face arm uses the largest retained face by owned pixels. The all-face arm includes that identical crop and averages the scores over the other retained faces. The sample requires two different opaque texture contents after accounting for sprite rotations and reflections.

The exact recorded state is used to select and verify complementary examples and to grade outputs. The coherent-layout arm receives reference face directions and searches the catalog's available layouts. The true state and ID do not restrict its candidate search. All 89 graded blocks had their actual six-sprite layout in the bank. This label-assisted setup measures ranking given good face extraction. It leaves source-only extraction, exact state, and absolute orientation untested. [Protocol and receipt](RUN.md) · [Results](results.json)

## Results and limits

| Panel | Exact first, one / all / coherent | Rank five or better, one / all / coherent | Paired gains / losses, all faces versus one |
| --- | ---: | ---: | ---: |
| Sandstone discovery, 29 targets | 29 / 29 / 16 | 29 / 29 / 27 | 0 / 0 |
| Family-disjoint sandstone confirmation, 29 targets | 27 / 27 / 22 | 27 / 28 / 28 | 0 / 0 |
| Upright log probe, 31 targets | 18 / 24 / 24 | 24 / 30 / 30 | 7 / 1 |

The probe uses 16 layouts in one validation family, all at noon. The 31 targets span seven unstripped log species and all have the vertical Y axis. The seven gains and one loss span five layouts. Gains came from four mangrove and three spruce targets. One acacia target lost to repeater. The number of log targets with top-score ties fell from 18 to one. All-face and coherent-layout winners agree on all 31 logs. The release has four qualifying X-axis log appearances from two underlying placements and 1,140 qualifying Z-axis appearances by the 64-pixel count. None met the complementary footprint conditions for this probe. The release inventory found no stripped logs or named workstations. Evidence from the upright logs does not establish the effect for horizontal logs, stripped logs, workstation faces, other families, or lighting.

On sandstone, all 18 coherent-layout losses went to unmodeled slabs, 17 to cut sandstone slabs. The coherent cost enforces a common sprite layout for modeled candidates while fallback candidates retain the independently minimized cost for each face. That difference can favor fallback aliases even when the reference cube's state exists in the bank. The losses apply to this mixed scoring policy. They leave open whether a comparable treatment of sheet, slab, stair, and cube candidates would make state coherence useful.

In the overlapping historical source panels, the saved pipeline reached the right coordinate for 73 of 95 available complementary blocks in product, 63 of 111 in confirmation, and two of two in discovery. It selected no two-crop pair on any of those blocks. A source-only follow-up should count available complementary blocks, correct placements, selected face pairs, owner-verified pairs and pure pairs in each panel. It can then compare one face and all faces on matched blocks. Independent capture families with oblique log ends and workstation sides would address the uncovered cases.

I checked the manifest and script hashes against the compact receipt and recounted gains and losses from the saved per-block predictions. No new scoring or capture run was needed.
