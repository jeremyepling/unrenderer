# Realistic V2 pilot: current development priority

Jeremy selected this realistic-build dataset as the primary focus for new pilot training. Original V1 examples and results remain historical controls, not the default population for new experiments. Do not mix versions or copy native frames into worktrees.

Read-only local root: `C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/realistic-training-pilot-v2/training-data`. These two descriptors are byte-identical copies of the producer's completed frozen manifests. No frames or labels are modified here.

| Manifest | Images | Families/layouts | SHA-256 |
| --- | ---: | ---: | --- |
| train.json | 288 | 16 | ca1c40ed89e16e62e0188166912d49d62f04394f91f4d740a167d6517af3753e |
| validation.json | 108 | 6 | 6487bd819bb9705133a01846f69f33dbb6262fcc89665f8e88044a2086349f1a |

Each family has three detail tiers, three angles and two lighting exposures, all confined to its assigned split. Tier labels come from hashed frame receipts: `0 Full blocks`, `1 Structural details`, `2 Decorative details`. Each tier has 96 training and 36 validation images. These are scene tiers, not mutually exclusive geometric block classes. Report both tier and actual shape when evaluating reconstruction.

Independent audit verified all 396 receipts and data hashes, native receipt linkage, frame identity, raster dimensions, positive face ownership, block mapping and unique positions. All 198 lighting pairs have identical ownership/depth labels. The six validation families are cantilever-villa, library, loading-bay, modern-loft, sandstone-courtyard and stables. Repeated exposures are controlled variants, not independent buildings. No sealed images were accessed.

The labels include authored scenic terrain. They do not preserve a clean building-versus-terrain role. Keep the established visible-block metric rather than guessing a role from material or height. Visible validation denominators are 19,098 / 20,272 / 20,498 by tier, including 4,152 / 4,168 / 4,100 grass-block observations respectively.

The current training material vocabulary contains 126 IDs. Nineteen of 75 visible validation IDs are absent from training, covering 17,618 of 59,868 photographed block observations. Report these as misses under exact-ID scoring and disclose coverage separately. Do not use validation labels to add training classes or silently exclude these blocks from the primary score.

The earlier 90-image realistic-build review was a curation pilot without a training split. It is distinct from both this dataset and Unrenderer's original Pilot-01 model experiment.
