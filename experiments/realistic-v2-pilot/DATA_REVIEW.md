# Realistic V2 data and comparison review

## Frozen inputs

The producer freeze is `realistic-training-pilot-v2` from the `unrenderer-dataset-creation` worktree `realistic-build-review` at `7d444c6`. Its local artifact root is `C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/realistic-training-pilot-v2`. Unrenderer reads the producer's `training-data` directory directly.

| Input relative to the freeze | SHA-256 |
|---|---|
| `plan.json` | `2c24ec8435420ee637b8727f21442e488a717d6909e63759bc5c939cb254efab` |
| `pilot-audit.json` | `dc4228c3b67155fd4e2ac964f8fe3e1b1f4193f3baf7ce3c66d9d760e0e186e8` |
| `training-data/train.json` | `ca1c40ed89e16e62e0188166912d49d62f04394f91f4d740a167d6517af3753e` |
| `training-data/validation.json` | `6487bd819bb9705133a01846f69f33dbb6262fcc89665f8e88044a2086349f1a` |
| `training-data/summary.json` | `9035346509d7750a6f701cdb20823cb938ed4c47390d7e16578783470b120563` |

The independent check verified all 396 frame receipt hashes and five data-file hashes per frame, the originating native receipt hashes, and exact manifest membership against the plan. All PNGs have dimensions 1440 × 900 and align with the unsigned 16-bit face IDs and float32 depth rasters. Positive face IDs resolve to the complete visible block roster at unique world positions. All 198 matched lighting pairs have byte-identical ownership and depth rasters.

The 288 training frames cover 16 families. The 108 validation frames cover six disjoint families, four exterior and two interior. Every layout keeps its palette and all 18 combinations of three tiers, three angles and two lighting exposures in one split. Each tier has 96 training and 36 validation frames. The V1 split metadata shows zero exact frame-ID or family overlap between V2 and the sealed test. The audit used only split metadata for that comparison.

## Terrain and model shapes

The labels include native readback of staged scene cells, including authored terrain. The ambient world beyond those cells does not enter the label renderer. The producer flattens the recipe into one block-state map. The labels have no structure-versus-terrain role field. Floors and steps can share terrain elevation, and a material such as sandstone can serve both roles. The three validation tiers contain 4,152, 4,168 and 4,100 visible `grass_block` instances in order, alongside other authored terrain materials.

I checked every observed `geometry_kind=model` state across train and validation with the producer's `VanillaModels` resolver, using `cutouts=True` and `realistic=True`. The native Minecraft 26.3 client was `C:/Users/jerem/.gradle/caches/neoformruntime/artifacts/minecraft_26.3_client.jar`. Its SHA-256, `4508d006323f24fa02876310c192d739af56516eb259000ac50f0909a68c9a2d`, matches the frozen plan. I checked coverage on all six unit boundary faces in resolved model geometry before applying sprite alpha. The IDs below use the `minecraft:` namespace.

| Observed model shape | Verified IDs |
|---|---|
| Full cube | `glass`, `chiseled_bookshelf`, `flowering_azalea_leaves` |
| Partial, present in validation | `azure_bluet`, `cornflower`, `dandelion`, `lantern`, `lectern`, `poppy`, `potted_azalea_bush`, `potted_bamboo`, `short_grass` |
| Partial, training only | `allium`, `anvil`, `azalea`, `enchanting_table`, `pink_tulip`, `potted_azure_bluet`, `potted_brown_mushroom`, `potted_cherry_sapling`, `potted_dandelion`, `potted_dead_bush`, `potted_fern`, `potted_mangrove_propagule`, `potted_poppy`, `vine` |

Flowering azalea leaves occur only in training. Vanilla chiseled bookshelves account for 12 validation instances. The separate `lightning_rod` geometry kind occurs only in training. Assign an unresolved shape to unverified generic models. Keep scene tier, block geometry and extra shapes estimated from predicted IDs distinct when reading the score tables.

## Matched held-out comparison

Both checkpoints read only RGB. The evaluator registers each output with one whole-build integer translation that maximizes visible coordinate overlap. These counts are from the same 108 V2 validation frames. The archived comparator is the V1 product RGB checkpoint at SHA-256 `be56fc5b7698c44c0f3e5329cb382dc513f45aa1ae8be92c106bfdb1a9709810`. The V2 native-detail checkpoint is `e81952fc5f6208ac8540f7f986eada43ec4b812b6cb25e664e12a90a58c61856`. [Evaluation receipt](evaluation-summary.json)

| Validation tier | Visible blocks | Correct positions backed by the owner | Exact position and ID backed by the owner | Extras | Visible blocks with IDs outside each vocabulary |
|---|---:|---:|---:|---:|---:|
| Full-cube construction | 19,098 | 21 → 131 | 4 → 46 | 29,703 → 21,596 | 11,044 → 5,956 |
| Structural detail | 20,272 | 23 → 133 | 2 → 52 | 29,773 → 21,275 | 12,338 → 5,854 |
| Decorative detail | 20,498 | 18 → 141 | 2 → 45 | 30,436 → 22,289 | 12,608 → 5,808 |

V2 improved correct positions and reduced extras in all 18 family-by-tier groups. Exact IDs improved in 15 groups. Sandstone courtyard accounted for all three declines, with exact position and ID falling from 155 to 61 across its tiers as vocabulary coverage dropped. On the 11,662 visible targets with IDs in both vocabularies, exact position and ID increased from 308 to 708 and exact photographed-owner matches increased from zero to 27. The shared vocabulary covers 19.5% of validation targets.

Both runs used native XYZ regression and the same supervision objectives. The old fit used 48 images across 24 families, 1,920 updates and 57 material IDs. V2 used 288 images across 16 families, 2,880 updates and 126 IDs. Training data, vocabulary, shuffle and update budget all contributed to the comparison. The 108 validation images represent six independent layouts. On the 18 scored training exposures, V2 reached 34.56% position F1 and 15.47% position-plus-ID F1, versus 32.39% and 9.42% held out. The seen-image subset also had full vocabulary coverage, which prevents isolating a memorization effect.

Use V2 as the stronger RGB comparator on realistic builds. It reached 143 owner-backed exact block matches across 59,868 visible targets. Extras accounted for 65,160 of its 89,324 outputs. The archived old-cohort figures serve as historical context. On those 36 images, the old RGB reader reached 40 owner-backed exact ID matches, and the camera, adjacency and material hybrid reached 800 with a fixed output count and the camera baseline's registration. Retain the existing hybrid decision pending a matched hybrid comparison. [Old RGB report](https://github.com/jeremyepling/unrenderer/blob/9309a7c/experiments/product-camera-texture/README.md) · [Old hybrid report](https://github.com/jeremyepling/unrenderer/blob/b5fd9f1/experiments/product-pattern-and-openings/README.md)
