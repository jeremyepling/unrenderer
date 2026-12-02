# Material recognition with recorded V2 face crops

This diagnostic asks how often the existing atlas matcher names a block when supplied its photographed face and first-hit owner mask. The comparison keeps block placements, source candidate generation and all weights outside the intervention. The recorded face geometry and ownership are supplied as answers for this diagnostic. Every scored color sample comes from the original RGB.

## Frozen protocol

The input is the 108-image V2 validation manifest from six held-out layout families. The inventory chooses each visible block's largest visible model face, with ties by face ID, before screening crop eligibility. That screen uses the recorded four corners, the pinned Java 26.3 client model, the captured model offset and the native first-hit raster. Every accepted face must reproject to its recorded image corners. At least 75% of the in-frame opaque UV lattice samples must belong to that exact face, with at least 12 unique owned image pixels. Unscored UV cells supply zero samples.

The 12 × 12 lattice covers the actual vanilla texture domain. Partial quads use the matching recorded state's UV extent. Unsupported or ambiguous UV locks, near-plane clipping and insufficient face support are excluded and counted separately. For opaque, full-square faces with weighted quarter-turns, the matcher receives a canonical UV orientation and considers all eight existing rotations and reflections. Partial quads retain their own verified UV map.

The sample keeps at most 30 eligible blocks per family and construction tier, with SHA-256 ordering and alternating shape and material groups. Within a tier, repeated views and lights of the same layout block contribute one observation. No rankings are available when the sample is saved atomically. Shape and material balancing produce a conditional diagnostic cohort. The sampled proportions do not estimate the overall prevalence of favorable crops, materials, or shapes.

Both catalogs rank the same RGB samples. The closed policy uses the historical 57 IDs and the broad policy uses the existing atlas's 1,191 eligible IDs and its normal reduced retrieval beam. The grayscale arms switch to the existing pattern score on crops below the frozen luma standard deviation of 0.035. Catalog misses remain in the denominator. Top-five recognition measures whether the correct ID survives the existing ranking. It does not measure state or orientation.

The source comparison joins the saved historical hybrid's original or alternate chart to the reference block by registered XYZ. The join uses no reference face ID or face normal. The source matcher sees the saved chart's original sample mask. The ownership audit counts samples on the selected reference face and on any face of the reference block separately.

## Eligibility

The inventory covered 59,868 visible block and 75,834 visible model-face observations. Of the 59,868 largest-face representatives, 46,372 passed eligibility. The exclusions were 12,054 below the ownership threshold, 806 with too few visible native pixels, 532 with too few in-frame UV cells, 56 with too few opaque UV cells and 48 with unresolved UV locks. After deduplication, 12,268 eligible layout, tier and block combinations remained. The 540 tested block faces span 107 RGB frames, six layout families and 68 block IDs. The independent raster check verified exact face ownership at all 51,327 positions sampled for ranking. [Per-tier and per-shape eligibility, exclusions and receipt hashes](summary.json)

| Construction tier | Visible blocks | Eligible face representatives | Selected |
|---|---:|---:|---:|
| Full-cube construction | 19,098 | 15,696 | 180 |
| Structural detail | 20,272 | 15,410 | 180 |
| Decorative detail | 20,498 | 15,266 | 180 |

## Conditional recognition

Each observation supplies one face for one target block. Table cells give correct first choice and correct within five, with the same denominator for all four arms. The historical closed catalog could name 181 of the 540 target instances. The broad catalog could name all 540 before per-crop retrieval.

| Construction tier | Faces tested | Closed | Closed with guard | Broad | Broad with guard |
|---|---:|---:|---:|---:|---:|
| All tiers | 540 | 85 / 155 | 94 / 158 | 126 / 192 | 152 / 252 |
| Full-cube construction | 180 | 32 / 45 | 36 / 50 | 47 / 64 | 62 / 84 |
| Structural detail | 180 | 24 / 58 | 27 / 56 | 27 / 52 | 35 / 72 |
| Decorative detail | 180 | 29 / 52 | 31 / 52 | 52 / 76 | 55 / 96 |

| Actual block shape | Faces tested | Closed | Closed with guard | Broad | Broad with guard |
|---|---:|---:|---:|---:|---:|
| Full cubes | 306 | 50 / 72 | 59 / 79 | 86 / 113 | 110 / 150 |
| Slabs | 97 | 0 / 37 | 0 / 33 | 4 / 7 | 4 / 18 |
| Stairs | 20 | 0 / 2 | 0 / 2 | 0 / 0 | 0 / 0 |
| Doors and trapdoors | 12 | 6 / 6 | 6 / 6 | 11 / 11 | 11 / 11 |
| Fences and gates | 74 | 29 / 38 | 29 / 38 | 0 / 36 | 0 / 46 |
| Other partial shapes | 31 | 0 / 0 | 0 / 0 | 25 / 25 | 27 / 27 |

There were no panes, thin-block or unresolved-shape observations in this panel. With the broad catalog, grayscale gained 36 first choices and lost 10. On the 181 face targets in both catalogs, the closed and broad unguarded policies scored 85 and 23 first choices respectively. The broad policy's overall gain comes from IDs absent from the historical catalog, while its broader competition weakens ranking on familiar IDs.

### Texture compatibility of wrong block IDs

A metadata check resolved the exact reference-face sprite for all 94 stair and fence/gate faces from their captured block states and matching vanilla model quads. The check uses the saved first-choice IDs. The wrong-ID columns count whether each candidate has that exact reference sprite among its atlas face textures.

| Actual shape | Catalog and policy | Exact block ID | Wrong ID with the reference sprite | Wrong ID without the reference sprite |
|---|---|---:|---:|---:|
| Fences and gates | Closed | 29 | 21 | 24 |
| Fences and gates | Closed with guard | 29 | 28 | 17 |
| Fences and gates | Broad | 0 | 36 | 38 |
| Fences and gates | Broad with guard | 0 | 46 | 28 |
| Stairs | Closed | 0 | 4 | 16 |
| Stairs | Closed with guard | 0 | 3 | 17 |
| Stairs | Broad | 0 | 4 | 16 |
| Stairs | Broad with guard | 0 | 0 | 20 |

In 46 of 74 broad guarded fence/gate cases the named block could use the same sprite as the observed face. Birch buttons proposed for birch fences are one example. The saved rankings identify the winning block ID. The sprite that supplied its winning score remains unknown. Sprite compatibility leaves shape and state unresolved. The broad guarded stair errors show that this distinction does not account for every shape's result. [Per-observation sprite and candidate audit](sprite-compatibility.json)

Under the original translation inherited from the unfiltered multiplier, 26 selected coordinates had a source chart. The reference crop raised first choices from two to four in closed and from one to nine in broad. The guard gave two to five and one to ten. The ownership audit reproduced the saved chart corners and traced all 3,582 sample slots to other labeled blocks. The chart's evidence point also belonged to another block in every case. This historical pairing compared different photographed content at the same registered coordinates. [Ownership audit counts and digest](summary.json)

### Source pairing with upright quarter-turns

Re-pairing by the independent upright alignment of the emitted hybrid put 214 of the same 540 targets at an emitted XYZ. Twenty-three had a saved source chart. Seven of the 23 were also present in the historical pairing, 16 were added and 19 historical pairs dropped out. Both comparisons use coordinate membership to join the charts. This sensitivity changes the alignment only and keeps the 540 reference face observations and their rankings fixed.

| Construction tier | Frozen faces | Correct emitted XYZ | Source charts at correct XYZ | Charts with any sample on the intended block | Charts with at least 75% on the selected face |
|---|---:|---:|---:|---:|---:|
| Full-cube construction | 180 | 82 | 12 | 2 | 1 |
| Structural detail | 180 | 68 | 8 | 1 | 1 |
| Decorative detail | 180 | 64 | 3 | 1 | 1 |
| All tiers | 540 | 214 | 23 | 4 | 3 |

Of 3,216 accepted source sample slots in these 23 charts, 388 landed on the selected face, 12 on another face of the intended block and 2,816 on other labeled blocks. Two of the 23 source evidence points belonged to the intended block. Three charts met the 75% cutoff for both the intended block and the selected face, one per tier.

Using the already saved block IDs on all 23 pairs, the source and reference crops gave three and five first choices for closed, four and six for closed with the guard, and one and three for broad. In the three pairs with at least 75% selected-face ownership, source and reference tied at one for closed, two for closed with the guard and zero for broad. Those three controlled comparisons offer little evidence about material ranking transfer. The archived hybrid has no broad guarded policy, so it has no saved source ID for that arm. [Per-pair quarter-turn alignment, ownership and saved IDs](upright-source-pairing.json)

**Decision.** Keep the broad grayscale policy as a diagnostic candidate for verified crops. Keep the existing experimental reconstruction decision. Even with supplied geometry and ownership, the best matcher named 152 of 540 targets and found 252 within five. Correct ownership and extent remain upstream dependencies. Catalog access and reliable ranking on supported crops are separate open problems. This run measures no placement, extra-block, state or orientation improvement.

## Fixed examples

The lowest sample hash per tier selected these examples before scoring. Gold marks the recorded model face. The atlas tile view shows only scored samples.

- [Full-cube construction, podzol face at the spruce stables](examples/spruce-stables-t0-angle-opposite-afternoon-recorded-face.png).
- [Structural detail, stripped spruce log face in the library](examples/spruce-library-t1-review-afternoon-recorded-face.png).
- [Decorative detail, cutout dandelion beside the quartz villa](examples/quartz-modern-villa-t2-angle-opposite-noon-recorded-face.png).

## Reproduce

From this checkout, use the existing CPU-capable Torch Python environment. The script never dispatches a CUDA operation. The raw run contains the frozen sample, eligibility and all ranking receipts, the paired source crops and one fixed example per tier.

The material implementation comes from `unrenderer-worktrees/combined-material-cues` at `cf6eaafdf383c1478138f012fddae04b6f40837f`. Vanilla model evaluation comes from `unrenderer-dataset-creation-worktrees/realistic-build-review` at `7d444c6e9ae741f3929fed31cceed0b5739108f9`. The verified sample SHA-256 is `49fdbaa84bd86b8eae5d4e743999690c623b23153f59255cf828edb24c9782f3`.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$python = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$data = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/realistic-training-pilot-v2/training-data'
$hybrid = 'C:/code/minecraft/unrenderer/runs/realistic-v2-pilot/20261201/hybrid-v2'
$client = 'C:/Users/jerem/.gradle/caches/neoformruntime/artifacts/minecraft_26.3_client.jar'
& $python -B experiments/v2-crop-diagnostic/run.py --root $data --hybrid $hybrid --client $client --out <fresh-output>
```

The verified CPU run took 27.0 seconds, including 14.7 seconds to inventory and freeze. It lives at `C:/code/minecraft/unrenderer/runs/v2-diagnostics/20261202/crops/verified`. The parent folder retains a preliminary inventory that excluded otherwise usable opaque weighted rotations. I corrected that fixed geometry equivalence before reading recognition results. The eligibility thresholds and sampling policy stayed the same. [Compact replay receipt](summary.json)

The upright re-pair uses the saved rankings and emitted builds. It reprojects saved chart cells, counts first-hit owners and reads the saved first-choice IDs. It does not run the matcher or any model.

```powershell
$crops = 'C:/code/minecraft/unrenderer/runs/v2-diagnostics/20261202/crops/verified'
$alignment = 'C:/code/minecraft/unrenderer/runs/v2-diagnostics/20261202/geometry/yaw-pipeline/scores.json'
& $python -B experiments/v2-crop-diagnostic/pair_upright.py --root $data --hybrid $hybrid --crops $crops --alignment $alignment --out <fresh-json>
```
