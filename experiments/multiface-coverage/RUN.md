# Complementary visible faces

The current dedicated dataset has enough sandstone and upright unstripped logs for reference-assisted checks of complementary faces. It has no visible furnace, smithing table, crafting table, other named workstation, or stripped-log examples. The log evidence comes entirely from one validation family. The saved source pipeline selected zero pairs of crops on these complementary blocks, even when it had registered the right block position.

[Machine-readable results](results.json) · [Family-disjoint material panel](../../datasets/multiface-coverage.json) · [Log probe panel](../../datasets/multiface-coverage-logs.json) · [Previous all-face material comparison](../product-pattern-and-openings/material-all-visible-faces.md)

## Dataset coverage

The scan opened only `labels.json` for the 18,432 train and 4,608 validation frames admitted by `D:/MinecraftDatasets/visible-block-training-v1/plan.json`. It excluded every test entry before opening frame files. The primary count requires two directions on the **same photographed block coordinate** with at least 64 first-visible pixels per direction. It resolves the exact recorded state against the matching Java 26.3 client, then compares the actual opaque sprite art after allowing rotations and reflections. This scopes the distinct-artwork claim to untinted, unanimated, complete single-cube models with unambiguous mappings. Face directions can qualify geometrically for other models, whose materials remain unclassified here.

| Release split | Frames scanned | Frames with complementary art | Layouts | Families | Block appearances |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 18,432 | 1,494 | 128 | 32 | 62,650 |
| Validation | 4,608 | 830 | 52 | 8 | 17,582 |
| Total | 23,040 | 2,324 | 180 | 40 | 80,232 |

The 80,232 appearances represent 22,464 distinct layout/variant/palette and block-coordinate combinations. Of 2,125,626 block appearances with two sufficiently visible directions, 1,502,840 resolved to the same artwork on their visible faces, 80,232 resolved to complementary art, 56,152 had unsupported cube-state mappings, and 486,402 were partial models. Lowering the threshold to 16 pixels yields 89,976 complementary appearances. Raising it to 128 yields 68,790.

| Material group | Complementary appearances | Unique variant placements | Layouts | Families |
| --- | ---: | ---: | ---: | ---: |
| Cut sandstone | 50,042 | 14,648 | 156 | 39 |
| Sandstone | 28,194 | 7,310 | 128 | 33 |
| Unstripped logs | 1,996 | 506 | 24 | 1 |

| Log axis | Species | Complementary appearances | Unique variant placements |
| --- | ---: | ---: | ---: |
| X | 2 | 4 | 2 |
| Y | 7 | 852 | 212 |
| Z | 7 | 1,140 | 292 |

The seven log species are acacia, birch, cherry, dark oak, mangrove, oak and spruce. For all materials, 69,182 appearances have an up face and a distinct side, and 9,906 have a down face and a distinct side. Each qualifying observation has two distinct sprites, including observations in which a third face repeats one of those sprites. Sandstone supplies different top, side and bottom artwork across viewpoints. The down and side evidence includes underhangs. The logger retains exact signed faces, state, coordinate and per-face pixel counts for each qualifying example.

The richest existing examples include `hip-roof-10-v0-p0-left-noon` with 180 cut sandstone blocks, `parallel-sheds-15-v0-p1-near-frontal-noon` with 90 sandstone blocks, and `log-cabin-stoop-12-v1-p0-left-noon` with 15 spruce log blocks. Each lives under the dedicated dataset's `frames/<frame-id>/` directory. The two X-axis log placements are in `log-cabin-stoop-18-v1-p0-left-noon` (dark oak) and `log-cabin-stoop-18-v1-p1-left-noon` (spruce), with paired afternoon versions. At the stricter footprint used for the log probe, the limiting complementary face covers at most about 37% for X and 53% for Z. No stripped log or named workstation appears even in the pre-filter visible state inventory.

## Reused source predictions

The grading side reused the saved registrations and face selections from the prior all-visible-face comparison. It reconstructed source chart sample coordinates using the saved homographies and support masks. An owned crop requires the selection witness to hit the available native face ID. A pure crop also requires at least 75% of chart-kept points to belong to that exact face. The audit grades face ownership and sampling purity independently of the inferred signed direction. The old panels overlap and are reported separately.

| Panel | Complementary blocks available | Right position | At least one selected crop | Two selected crops | Owned faces | Pure faces | Pure faces with exact sprite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Product | 95 | 73 | 37 | 0 | 21 | 19 | 12 |
| General confirmation | 111 | 63 | 21 | 0 | 9 | 9 | 9 |
| General discovery | 2 | 2 | 2 | 0 | 1 | 1 | 1 |
| Alternate angle | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Alternate light | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Reference-assisted comparison

The reference-assisted arms fix the same photographs, target blocks and 1,191 candidate IDs. Reference corners rectify the RGB crops. The first-hit ID map keeps only the exact face's samples, with at least 75% of the rectified grid required. One face uses the largest retained face by reference pixel count. All faces averages the score over the same block's retained faces, allowing independent sprite matches. The joint arm uses one plausible world-rotated texture layout where supported and the all-face score elsewhere. All three use the existing pattern and color cost. Their best-match rotation/reflection choices are still independent for each crop. This is a test of material ranking with labeled extraction and signed faces.

| Reference-assisted panel | Graded / selected | One / all / joint exact first | One / all / joint exact among first five | One / all / joint tied first |
| --- | ---: | ---: | ---: | ---: |
| Material discovery, eight train families | 29 / 32 | 29 / 29 / 16 | 29 / 29 / 27 | 29 / 29 / 17 |
| Material confirmation, eight disjoint validation families | 29 / 32 | 27 / 27 / 22 | 27 / 28 / 28 | 27 / 27 / 22 |
| Upright log probe, 16 layouts of one validation family | 31 / 31 | 18 / 24 / 24 | 24 / 30 / 30 | 18 / 1 / 1 |

All 58 graded blocks in the first two rows are sandstone or cut sandstone. Both log targets in that panel missed the purity threshold. The separate log panel used reference-only footprint and visible area to select up to two eligible logs per layout and favored covering distinct species. It covers all seven available species, with seven exact-ID gains and one loss from adding the second face. The loss was acacia log to repeater. The true ID's inclusion in the top-score tie and the coherent exact-visible-art alias score equal the exact first-place totals on these arms. Full block and partial shape atlas aliases can still tie in the flat arms. First place breaks score ties by fixed atlas ID order.

The exact reference six-sprite layout was present in the joint bank for all 89 graded targets. All 18 joint-arm sandstone losses went to slabs using the independent-sprite fallback, including 17 cut sandstone slabs. The coherent policy can raise costs for modeled cubes while leaving unmodeled competitors at their original lower all-face cost. These comparisons do not isolate a shape prior or test a source-only orientation decision.

## Atlas coverage and capture gaps

All 80,232 qualifying appearances have their recorded sprites linked to the correct named block in the existing atlas. The broad matcher uses 1,246 sprites linked to 1,191 block IDs. Its coherent six-face layouts cover 373 IDs and 649 deduplicated oriented sprite layouts. The other 818 IDs retain independent sprite matches. The full Java 26.3 client has 97 blockstate IDs without mapped atlas textures. The layout resolver treats weighted variants with differing texture assignments, multipart, partial, tinted, animated, cutout and unsupported UV cases conservatively for this inventory. Material matching allows eight UV variants and unresolved yaw per block. Exact UV mounting and absolute orientation recovery remain unmeasured. [Atlas shape inventory](../product-pattern-and-openings/material-shape-inventory.md)

The client and atlas already contain furnace front, lit front, side and top/bottom sprites, as well as smithing and crafting table top, side/front and bottom sprites. The same is true for stripped oak end grain and side sprites on X, Y and Z. The gap is photographed examples in this release. The smallest useful new set would include all four cardinal furnace fronts in lit and unlit states, visible top and underside cases for workstation cubes, and isolated stripped and unstripped logs in X/Y/Z at angles that expose an unobscured end and side. Different capture-layout families would support a transfer check. No captures or weights changed in this experiment.

## Reproduction

Base revision `cf6eaafdf383c1478138f012fddae04b6f40837f`. The scan ran in 293.95 seconds and the reference-assisted material and log passes ran in about 20 and 11 seconds respectively on CPU. Use the repository Python environment with Pillow, NumPy and Torch. Hashes and measured command-stage timings are in [results.json](results.json). Raw files are under `C:/code/minecraft/unrenderer/runs/multiface-coverage/`.

```powershell
$env:PYTHONPATH = '.;src'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$python = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$client = "$env:USERPROFILE/.gradle/caches/neoformruntime/artifacts/minecraft_26.3_client.jar"
$atlas = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas'
$run = 'C:/code/minecraft/unrenderer/runs/multiface-coverage'
$scripts = 'experiments/multiface-coverage'
$panel = 'datasets/multiface-coverage.json'
$logPanel = 'datasets/multiface-coverage-logs.json'
& $python "$scripts/inventory.py" --root $root --client $client --atlas $atlas --out $run
& $python "$scripts/freeze_panel.py" --root $root --inventory $run --out $panel
& $python "$scripts/freeze_panel.py" --root $root --inventory $run --out $logPanel --logs-only
& $python "$scripts/oracle.py" --root $root --client $client --atlas $atlas --panel $panel --out "$run/oracle.json" --device cpu
& $python "$scripts/oracle.py" --root $root --client $client --atlas $atlas --panel $logPanel --out "$run/oracle-logs.json" --device cpu
& $python "$scripts/saved_coverage.py" --inventory $run --out "$run/saved-coverage.json"
& $python "$scripts/summarize.py" --inventory $run --atlas $atlas --panel $panel --oracle "$run/oracle.json" --log-panel $logPanel --log-oracle "$run/oracle-logs.json" --saved "$run/saved-coverage.json" --out "$scripts/results.json"
```

**Decision** Retain all-face scoring as a candidate for a source-only test once it can recover and assign complementary crops to the same block. The upright-log result establishes worthwhile material headroom in the recorded family. The mixed joint/fallback matcher remains an experimental comparison. The next source-only evaluation should report correct-coordinate, chart selection and pure complementary-face recall before interpreting the exact-ID changes.
