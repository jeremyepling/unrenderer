# Combine additional face crops with the low-contrast rule

This is a fixed-placement comparison of the previous whole-tile material matcher, the low-contrast grayscale rule, the additional-face crop policy, and both changes together. The learned winner is retained as a reference control. All four atlas policies use the same closed Java 26.3 catalog and legacy 16-pixel spatial RGB fallback when no permitted chart supplies a crop.

| Policy | Existing winning-patch chart crop | Additional face crop when the original chart is absent |
| --- | --- | --- |
| Original | Pattern then chroma | Legacy RGB |
| Grayscale guard | Pattern then chroma, with grayscale and edges below luma standard deviation 0.035 | Legacy RGB |
| Extra faces | Pattern then chroma | Pattern then chroma on the prior accepted alternate |
| Combined | Pattern then chroma, with grayscale and edges below 0.035 | The same low-contrast rule on the prior accepted alternate |

An alternate is the same saved source patch as in the upstream additional-face trial. That trial chose representatives from supported signed faces voting for the same fixed candidate and required the prior matcher to agree between the whole tile and central quarter. The replay reconstructs the original masked crop and checks this agreement and both prior top choices block by block before recording the new ranking. The guard changes only the material ranking of an admitted crop. Its new ranking has no effect on which alternate is selected or admitted. This isolates material classification from crop coverage. The fitted chooser remains a separate policy from the four arms in this run.

The source stage reads RGB, the hashed chart homographies, source contour support, source normals, the frozen material choices, and the prior alternate-face predictions. The label-side score uses each frozen build's saved integer translation. It verifies exact placements, misses, extras, the learned winner's scores, and original winning pixels. `photographed` uses first-hit ownership at the original winning patch. `alternate_patch_photographed` independently verifies that the alternate witness pixel belongs to the exact same registered block. The scorer preserves both exact block IDs and a second appearance check that treats wax variants as equivalent only if the pinned atlas maps them to identical sprite sets.

The 36 product views are the original development panel. Discovery and confirmation each have 16 near-frontal families absent from the original model fit. Confirmation excluded the discovery layouts. The angle and lighting panels each contain eight alternate captures from layouts in the product panel. Read the per-frame and fit-disjoint breakdown alongside the pooled result.

## Results

The combined policy adds 48 photographed exact IDs on the full product panel, 68 on discovery and 48 on confirmation. Its gains over the original matcher shrink to a tie on the 11 fit-disjoint product views and on the alternate-light panel. The additional-face policy alone has the best photographed count in both slices.

| Panel | Photographed exact positions | Learned | Original | Grayscale guard | Extra faces | Combined | Combined gains / losses vs original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Product, 36 | 1,408 | 395 | 767 | 784 | 800 | 815 | 60 / 12 |
| Product, 11 fit-disjoint | 487 | 88 | 292 | 286 | 302 | 292 | 10 / 10 |
| Discovery, 16 | 816 | 119 | 212 | 256 | 224 | 280 | 73 / 5 |
| Confirmation, 16 | 513 | 161 | 167 | 210 | 172 | 215 | 48 / 0 |
| Alternate angle, 8 | 198 | 59 | 86 | 86 | 105 | 105 | 23 / 4 |
| Alternate light, 8 | 354 | 81 | 147 | 142 | 152 | 147 | 9 / 9 |

| Panel | Correct positions / visible | Extras | Exact IDs at correct positions, original → combined | Typed F1, original → combined | Additional crops admitted | Exact alternate-patch owners, extra faces → combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Product, 36 | 5,847 / 10,087 | 12,464 | 2,764 → 2,933 | 19.47% → 20.66% | 937 | 97 → 99 of 110 |
| Product, 11 fit-disjoint | 1,841 / 3,393 | 3,513 | 953 → 935 | 21.79% → 21.38% | 293 | 39 → 37 of 41 |
| Discovery, 16 | 2,522 / 4,340 | 6,954 | 525 → 663 | 7.60% → 9.60% | 338 | 16 → 44 of 46 |
| Confirmation, 16 | 2,111 / 4,328 | 6,896 | 700 → 824 | 10.50% → 12.36% | 452 | 24 → 29 of 34 |
| Alternate angle, 8 | 1,262 / 2,419 | 2,483 | 546 → 598 | 17.72% → 19.40% | 200 | 28 → 28 of 28 |
| Alternate light, 8 | 1,296 / 2,418 | 2,781 | 555 → 568 | 17.09% → 17.49% | 186 | 16 → 16 of 22 |

The discovery result shows the strongest interaction between the two cues. On the 30 low-contrast alternates whose own patch is independently verified, the guard takes the extra-face classifier from 2 to 30 exact IDs. Confirmation gains five across nine such crops, while the original winning patch supplies most of its aggregate gain. The product fit-disjoint slice loses 11 dark oak plank IDs when the guard is added after extra faces. The alternate-light replay loses five green terracotta IDs. Exact-ID and same-sprite scores are equal on these fixed comparisons.

Carry both additional faces alone and the combined policy for the next comparison. The crop expansion transfers more consistently. Separate the low-contrast rule’s benefit on genuinely flat faces from errors when dark texture has low measured contrast. Use the same held-out positions and include the Dark Oak and Green Terracotta regressions when comparing any replacement source rule.

## Reproduction

Run under the Torch Python environment from the experiment worktree with `$env:PYTHONPATH='.;src'`, `$env:OPENBLAS_NUM_THREADS='1'` and `$env:OMP_NUM_THREADS='1'`. The old artifact root is `C:/code/minecraft/unrenderer/runs/product-pattern-and-openings-36`. Use a private new output root such as `C:/code/minecraft/unrenderer/runs/combined-material-cues`.

The confirmation panel needs the same established alternate source stage once. Run `material_multiface.py stage --prior <old>/flat-confirm-panel-retry --fixed <old>/flat-confirm-panel-retry/builds/adjacency --material <old>/flat-confirm-material --out <new>/confirmation-alternates`. All script paths below are relative to `experiments/product-pattern-and-openings`.

| Panel | `--run` under old root | `--alternates` under old root unless specified | `--reference` |
| --- | --- | --- | --- |
| Product | `material` | `multiface-chooser-frontal` | `runs/product-neighbor-filter-36/scores.json` under the original repo |
| Discovery | `material-fresh` | `multiface-chooser-fresh` | `<old>/fresh-ruler/scores.json` |
| Confirmation | `flat-confirm-material` | `<new>/confirmation-alternates` | `<old>/flat-confirm-panel-retry/scores.json` |
| Angle | `material-transfer-angle` | `multiface-chooser-angle` | `<old>/transfer/scores.json` |
| Lighting | `material-transfer-lighting` | `multiface-chooser-lighting` | `<old>/transfer-lighting/scores.json` |

Run `material_combined_cues.py source --run <material> --alternates <alternate-source> --out <fresh-output>`, then `material_combined_cues.py grade --run <material> --out <fresh-output> --reference <saved-score>`. The source and score receipts record input hashes, scope, code and raw paired changes. The two-frame smoke checks the original and extra-face policies against 61 already accepted alternate crops before bulk scoring.
