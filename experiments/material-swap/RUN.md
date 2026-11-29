# Frozen geometry and material swaps

This round asks whether one frozen reader supplies material evidence that helps on the exact photographed blocks another reader already places correctly. Use the same [16 validation frames from eight disjoint families](../../datasets/pilot-01/validation.json) as the [matched coordinate pilot](../vote-round/RUN.md), and its three checkpoints. The development validation manifest SHA-256 is `84340e2333010960571e0a7ed7e9455748eed20b042b78c773e73b19800ac194`.

Compare the regression and neighbor-offset geometry outputs with material scores from all three frozen readers. Each geometry arm holds its emitted positions, winning screenshot evidence and original single translation fixed for every material comparison. The primary count requires the correct ID on a voxel whose supporting image sample belongs to that same photographed block. Keep position-plus-ID F1 and per-family scores alongside that count. The original geometry/material pairs are replay controls. No fit or sealed-test data are part of the comparison.

Advance a material substitution only if it improves photographed position-and-ID recovery on more than isolated examples. Coordinate matches credited to the wrong supporting pixels are insufficient. The oracle ID score describes the ceiling on these exact emitted positions and sources of image evidence.

## Swap results

All 32 geometry replay controls matched the archived per-frame scores and translations. Regression geometry emitted 1,253 correct coordinates and 35 exact photographed owners. Neighbor-offset geometry emitted 1,285 correct coordinates and 41 exact photographed owners. Each material donor picks its highest-scoring non-background class at the geometry winner's evidence patch. If background ranks first, the receipt records it and retains the voxel.

| Frozen geometry | Material output | Position + ID hits | Own position + ID |
| --- | --- | ---: | ---: |
| Regression | Regression | 36 | 0 |
| Regression | Neighbor-offset | 35 | 1 |
| Regression | Integer classification | 42 | 1 |
| Regression | Reference chooser among the three learned IDs | 66 | 2 |
| Regression | Reference ID of the photographed owner | 598 | 35 |
| Neighbor-offset | Regression | 31 | 0 |
| Neighbor-offset | Neighbor-offset | 29 | 0 |
| Neighbor-offset | Integer classification | 30 | 0 |
| Neighbor-offset | Reference chooser among the three learned IDs | 51 | 0 |
| Neighbor-offset | Reference ID of the photographed owner | 611 | 41 |

The two one-block gains occurred on different frames and families. Classification increased the count of typed coordinate matches on regression geometry by six, with 26 gained and 20 lost. The larger reference-assisted typed counts include repeated materials credited at coordinates whose supporting pixel belongs to a different block. The own-position-and-ID count distinguishes this from recovering the actual photographed block. These swaps show little usable complementarity among the three checkpoint heads.

```powershell
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$snapshot = 'datasets/pilot-01/validation.json'
$checkpoints = '../vote-grouping/runs/coordinate-pilot'
python -m evaluation.material_swap --root $root --snapshot $snapshot --checkpoints $checkpoints --out runs/material-swap/scores.json
```

[Swap score receipt with checkpoint hashes, per-frame alignment and per-family results](swaps.json)

## Atlas retrieval on reference-owned faces

The checked Java 26.3 atlas came from the same client build as all 16 screenshots. It ranks masked, perspective-rectified native RGB against rotated and reflected texture templates, with a bounded exposure adjustment and a 64-sprite shortlist. Faces with fewer than six valid rectified samples use the color and contrast description alone. The learned comparison pools the integer-classification checkpoint's non-background material probabilities over the same reference-visible faces, with its normal screenshot context. Reference ownership and projected quads define the regions. This comparison measures recognition with reference regions supplied.

| Material reader | Candidate IDs | True ID in catalog | Top 1 | Top 5 |
| --- | ---: | ---: | ---: | ---: |
| Learned classification head | 66 | 6,581 | 476 / 6,972 (6.83%) | 2,673 / 6,972 (38.34%) |
| Atlas restricted to the same vocabulary | 66 | 6,581 | 1,808 / 6,972 (25.93%) | 3,212 / 6,972 (46.07%) |
| Atlas across model-face IDs | 1,191 | 6,972 | 192 / 6,972 (2.75%) | 1,007 / 6,972 (14.44%) |

In the shared catalog cohort, the restricted atlas had 1,808 top-1 hits out of 6,581 faces versus 476 for the learned head. It improved top-1 counts in seven of eight families. Full-cube faces improved from 453 to 1,567 top-1 hits, and decorative faces improved from 23 to 241. For the open atlas, the true ID made it into the 64-sprite shortlist on 2,691 faces. Broader catalog coverage came with considerably weaker retrieval under this matcher. The reference crop results count faces, including multiple faces from the same block. The atlas uses whole sprites and can assign several IDs to the same sprite. Exact-ID ties use lexical order. This probe does not recover block states.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$atlas = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas'
python -m evaluation.material_atlas_probe --root $root --snapshot $snapshot --checkpoint "$checkpoints/classification.pt" --atlas $atlas --out runs/material-atlas/validation.json
```

[Atlas receipt with client and atlas hashes, coverage, timing, and per-family results](atlas-reference-faces.json)

## Atlas substitution from screenshot-only crops

Replay both geometry decoders again. At each emitted voxel's winning patch, take a fixed 16 × 16 crop directly from screenshot RGB and rank atlas materials. Crop selection uses the winning patch and image bounds. It does not consume reference ownership, face corners, or ID. Compare material outputs at the same emitted positions, evidence pixels and translations. All 32 archived original controls matched.

| Frozen geometry | Material output | Position + ID hits | Own position + ID |
| --- | --- | ---: | ---: |
| Regression | Original | 36 | 0 |
| Regression | Best previously scored learned donor | 42 | 1 |
| Regression | Atlas restricted to 66 IDs | 103 | 4 |
| Regression | Atlas across 1,191 IDs | 25 | 0 |
| Neighbor-offset | Original | 29 | 0 |
| Neighbor-offset | Best previously scored learned donor | 31 | 0 |
| Neighbor-offset | Atlas restricted to 66 IDs | 39 | 3 |
| Neighbor-offset | Atlas across 1,191 IDs | 0 | 0 |

The restricted atlas recovered three photographed blocks in the offset-span family with each geometry arm. Regression geometry also recovered one in recessed-loggia. The best learned donor on regression geometry recovered one in log-cabin-stoop. Geometry stays fixed at 35 and 41 own-position hits across 5,008 visible blocks. That is the maximum possible own-position-and-ID count for these two frozen outputs, even with perfect material selection. The best learned donor was chosen descriptively on the same validation set. These views have been reused in development and the gains need confirmation on a fresh family cohort.

```powershell
python -m evaluation.material_atlas_swap --root $root --snapshot $snapshot --checkpoints $checkpoints --swaps runs/material-swap/scores.json --atlas $atlas --out runs/material-atlas/source-only.json
```

[Screenshot-only swap receipt with fixed alignment, source and asset hashes, and per-family results](atlas-source-only.json)

## Independent OCR review and decision

An Astra Medium reviewer examined the round as a document-reconstruction problem and checked the populations and handoff between the two readers. The restricted atlas earns a place as a scored material candidate in the next geometry experiment. Keep it experimental. Three hits under each geometry arm come from the same validation frame, so summing the arms would overstate the transfer evidence. All 35 or 41 correctly placed owners were in the 66-ID vocabulary. The restricted atlas has not demonstrated retrieval beyond that catalog on these winners.

Prioritize screenshot-derived center and depth for geometry. Keep atlas material scores available alongside model scores for those candidate faces. Freeze the crop and ranking rules, then compare source-only substitutions on fresh development families. Report catalog misses, shared-texture ambiguity, incorrect unique matches, own-position-and-ID counts and extras. Keep registration fixed for the material comparison. If the material gain disappears outside offset-span, use the atlas as a diagnostic. The learned-to-learned swaps and larger training remain on hold.
