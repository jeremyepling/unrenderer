# Material shortlists on frozen placements

Keep the learned material head for top-one placement. The five-ID closed fusion improves shortlist recall on both development folds when learned and atlas use the same winner crop. It adds six and 14 true IDs over the stronger pooled specialist, but improves only four and two families over their better individual specialist. Its top-one result rises from 37 to 44 exact photographed matches on primary and falls from 54 to 26 on secondary. Treat the closed fusion as an experimental retrieval comparator. [Counts by frame, confidence, material and family](material-shortlist.json)

## Matched reference recognition

Score the existing 16 primary and 16 secondary camera-relative development views. The learned head pools native 4 × 4 patch probabilities over the recorded first-hit pixels. The atlas ranks those same native RGB pixels and uses masked projected-grid samples when at least six survive. For true-owner groups, the learned head averages the visible faces' probability vectors and the atlas combines their top-five lists by equally weighted reciprocal rank. Each owner counts once. These rows use reference face masks, projected quads and owner grouping.

The learned and restricted atlas catalogs both cover 57 distinct block IDs. The open atlas contains 1,191. Fusion sums equal reciprocal-rank contributions from each specialist's top five and keeps five distinct IDs. The confidence score retains the learned background class in normalization. The untruncated union measures reference-only availability of the true ID in either top-five list, with up to ten distinct candidates. A top-five hit is a retrieved material, while the deployed comparison chooses top one.

| Reference unit | Count | Learned top 1 / 5 | Closed atlas | Closed fused five | Open atlas | Open fused five | Closed raw union recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary native face | 7,151 | 1,213 / 2,375 | 2,229 / 3,066 | 1,468 / 3,503 | 1,339 / 2,024 | 1,558 / 2,627 | 3,935 |
| Primary true owner | 4,565 | 950 / 1,884 | 1,675 / 2,439 | 1,129 / 2,788 | 975 / 1,680 | 1,252 / 2,102 | 3,112 |
| Secondary native face | 8,122 | 1,029 / 2,901 | 1,226 / 2,239 | 1,018 / 3,202 | 395 / 868 | 1,223 / 2,610 | 3,984 |
| Secondary true owner | 5,498 | 821 / 2,363 | 766 / 1,686 | 717 / 2,445 | 251 / 672 | 969 / 2,119 | 3,116 |

The shared catalog covers 3,761 primary and 4,588 secondary true owners. The open atlas covers every true owner's ID, but puts only 33 of 804 primary and 27 of 910 secondary owners outside the learned vocabulary in its top five. Open fusion retains five and four of these respectively. The main atlas limitations remain identically rendered sprites, no block-state or model UV selection, and exposure fitting over bounded gains. The closed atlas's best two material errors tie on 276 primary and 162 secondary faces.

## Prediction support with geometry and registration fixed

Keep the original affine camera-relative XYZ, winning RGB patch, placement count and registration. The legacy control compares the learned winner against the historical 16 × 16 RGB atlas crop and exactly reproduces the previous material comparison. The matched full crop pools the learned probabilities from all the same native pixels used by the atlas. The matched same-voxel region restricts both methods to native pixels from patches whose frozen rounded position matches the winner's voxel, within the same crop. Atlas sampling in that region keeps bins with at least half masked support. Independent source placements and all source ranked lists are fixed before reference owners and IDs are read.

| Fold and source support | Learned top 1 / 5 | Closed atlas | Closed fused five | Open atlas | Open fused five | Closed raw union recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary legacy | 35 / 89 | 47 / 145 | 42 / 145 | 15 / 28 | 32 / 61 | 169 |
| Primary matched full crop | 37 / 92 | 47 / 145 | 44 / 151 | 15 / 28 | 34 / 70 | 173 |
| Primary matched same-voxel region | 34 / 90 | 51 / 150 | 47 / 148 | 19 / 42 | 33 / 75 | 179 |
| Secondary legacy | 52 / 110 | 17 / 90 | 29 / 121 | 1 / 10 | 53 / 82 | 164 |
| Secondary matched full crop | 54 / 111 | 17 / 90 | 26 / 125 | 1 / 10 | 55 / 85 | 168 |
| Secondary matched same-voxel region | 53 / 108 | 17 / 92 | 28 / 125 | 1 / 15 | 55 / 85 | 168 |

These rows count the 257 primary and 264 secondary placed blocks whose winning patch actually depicts that block. Out of all visible targets, primary has 2,109 correct coordinates, 2,456 misses and 9,207 extras. Secondary has 2,161 correct, 3,337 misses and 8,454 extras. Those totals are identical for every material policy. At the matched full crop, coordinate-plus-ID F1 is 3.95% learned, 6.16% closed atlas and 4.74% closed fusion on primary. Secondary is 4.37%, 1.76% and 2.63%. Comparing closed fusion's top-one IDs against the corresponding pooled learned classifier gains 20 and loses 13 on primary, and gains six and loses 34 on secondary. The unrestricted closed crop union averages 8.70 and 8.75 distinct candidate IDs. An oracle chooser over just the two specialist top-one IDs would obtain 67 and 66 exact matches.

## Material and confidence slices

- On grouped true owners, the closed atlas recognizes 372 of 511 primary textured proxy blocks at top one, versus ten learned. Secondary sees 149 of 801 versus 15. With predicted full crops, these counts are 17 versus two on primary and one versus one on secondary. The textured proxy covers planks, bricks and tiles.
- On the correctly photographed smooth proxy crops, closed fusion recovers 29 of 105 IDs at top one and 62 within five on primary. Its secondary counts are ten of 58 and 30 within five. The learned crop yields 22 and 49 on primary, and eight and 44 on secondary. The smooth proxy covers terracotta and concrete.
- The 14 least frequent learned IDs are defined by visible-owner counts on the 48 fitting images. None occur in primary's true-owner slice. On secondary, the closed atlas recognizes seven of 12 rare true owners and retrieves all 12 within five. The learned head retrieves none. Only three rare owners are placed with the correct evidence on secondary. The closed atlas retrieves one of three in full crops and three of three in the same-voxel region, with zero top-one hits. This is a small support check.
- The matched full crop's learned probability is below 0.25 on 194 of 257 primary and 186 of 264 secondary correctly photographed placements. The closed atlas's top-one result in that bin is 21 compared with 18 learned on primary, and seven compared with 32 on secondary. Low learned probability alone does not give a reliable atlas handoff. Only 12 correctly photographed placements across both folds reach a learned probability of 0.50.
- The open atlas's texture retrieval includes the true unseen-vocabulary ID for 25 of 37 primary and 12 of 27 secondary correctly photographed owners. Its top five include none of these IDs. This distinguishes catalog and first retrieval coverage from rank quality on predicted support.

## Reproduce

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$atlas = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas'
& $torch -m evaluation.material_shortlist --self-test
& $torch -m evaluation.material_shortlist --root D:/MinecraftDatasets/visible-block-training-v1 --camera-run ../camera-relative/runs/camera-pilot --atlas $atlas --out runs/material-shortlist-replay
```

The full CPU replay took 275.5 seconds and reproduced all 32 frozen affine build fingerprints and all historical learned and restricted atlas score controls. The private `source-winners.jsonl.gz` records ranked lists keyed by frame, winning evidence pixel and relative voxel. The compact score receipt keeps all fold slices and per-frame controls. Read its count arrays in the `counter_columns` order. No new fitting, GPU inference, sealed images or Minecraft launch was used.
