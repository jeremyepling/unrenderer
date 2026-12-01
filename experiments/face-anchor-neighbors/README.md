# A complete face as a local block ruler

A supplied complete block face recovered **39 of 46** qualified neighboring crops around eight undersized archived anchors. Extrapolating the archived grids recovered zero at the same budget. Giving the exact grid the archived chart's observed proposal count reduced the recovery to **15 of 46**. Across all 36 sites that same matched-count comparison favored the observed chart, **281 to 209 of 538**. The next reconstruction comparison retains the archived support gate. The tested source-only seed selector and finite extent bank leave direct complete-face recognition open.

The experiment measures photographed face extraction through native first-hit pixels and known projective corners. It writes diagnostic quads and scores. It uses frozen placements, cached source fields and previously studied nonsealed development images. No model weights were trained. [Paired overlays](index.html) · [Machine-readable receipt](RESULTS.json) · [Independent review of the first pass](REVIEW.md)

## One exact face on 36 full-cube screenshots

The source archive contains 3,127 distinct chart cells. Before anchor selection, eight cells per frame are picked by SHA-256 of frame ID, chart ID, and `[u,v]`. The reference-assisted selector chooses one photographed cube face per scene at an archived evidence center. It requires four visible corners, at least 90% of the projected face area visible and a 12-pixel minimum side. It prioritizes an undersized archived crop, defined by area and coverage below 50% and native ownership of at least 75%. A good control has coverage and ownership of at least 85% and at most 0.15 unit UV RMS error. This yields eight undersized and 28 good anchors across 36 layouts and 26 families. Every selected anchor already has an archived crop. The targeted selection says nothing about the prevalence of undersized faces or coverage on scenes without a chart.

The exact arm receives the four corners of the chosen face. The archived arm receives the original chart homography at the same source cell. Both project the same 48 offsets within three cells of the anchor, excluding the center. An RGB seam score compares contrast across each predicted cell edge with contrast immediately inside. Its top-16 budget emits valid cells even under weak support. The observed-chart control restricts the archive to cells that produced at least one saved material crop. Reference bounds, neighbor ownership, depth and occupied cells enter only grading. The reference faces used to grade each frame are same-signed-plane, full-cube neighbors in the fixed offsets with at least 16 visible pixels. The supplied anchor and any face on its block are excluded from the outcome.

A qualified crop covers at least 80% of the photographed target's visible pixels, has at least 80% first-hit target ownership across the projected area in the image and has unit-corner RMS error of at most 0.20. Matches are deduplicated per face within each frame. The 538 face observations include 165 without any archived evidence center that points to the target owner. That subgroup measures absence of archived owner support at the saved sample centers. A neighboring owner's partial overlap with an archived crop may still exist.

| Grid and support | All valid proposals | Qualified faces, all slots | Proposals and qualified faces, RGB top 16 | Qualified at the observed chart's per-frame count |
| --- | ---: | ---: | ---: | ---: |
| Archived chart, observed cells | 367 | 324 / 538 | 281 / 323 | 281 / 538 |
| Archived chart, extrapolated | 1,707 | 400 / 538 | 231 / 576 | 178 / 538 |
| Supplied exact quad | 1,690 | 480 / 538 | 288 / 576 | 209 / 538 |

The equal top-16 comparison of exact and extrapolated grids improves 15 frames, ties 16 and loses five. Good anchors gain 18 qualified faces against extrapolation, from 231 to 249 of 492. Their observed-chart control qualifies 281 with 300 proposals. At the same 300 proposals per arm on those frames, the exact grid qualifies 194. The exact grid recovers 66 of 165 targets without archived evidence-center support at top 16, compared with 41 for extrapolation. At the observed count, those scores are 41 and 33. On 26 smooth concrete or terracotta targets the top-16 exact and extrapolated arms both qualify four. The observed chart qualifies 16. The undersized cohort contains zero smooth targets.

Of the exact grid's 576 selected crops, center rays hit 134 locations with no labeled building face, 91 parallel faces at another depth and 48 faces of another orientation. The 225 proposals in the first two categories also fail the combined geometry criteria. The observed baseline has three such failures in 323 proposals. Center-ray labels and pixel-level mixture are recorded independently, so a genuine partial occluder can be separated from majority wrong-plane evidence. In Recessed Loggia the exact quad recovers the photographed cherry faces next to the tiny crop and also proposes parts of the recessed facade. The sharp edge at a depth step can help an incorrect candidate score highly on RGB seams.

### Sensitivity of the projected grid

These perturbations alter only the supplied quad. They bound the diagnostic's dependence on unit scale, phase and corner placement. A diagonal phase offset of 0.20 tile already puts an ideal affine crop below 80% overlap if the target has all pixels visible.

| Supplied quad | Qualified faces, all slots | Qualified faces, radius one | Qualified faces, radius three | Qualified faces, RGB top 16 |
| --- | ---: | ---: | ---: | ---: |
| Exact | 480 / 538 | 137 / 156 | 177 / 201 | 288 / 538 |
| Both axes at 90% scale | 5 / 538 | 5 / 156 | 0 / 201 | 3 / 538 |
| Phase shifted +0.20 and −0.20 unit | 0 / 538 | 0 / 156 | 0 / 201 | 0 / 538 |
| One corner shifted +0.035 and −0.035 unit | 180 / 538 | 124 / 156 | 6 / 201 | 120 / 538 |
| Half-height pseudo-face | 0 / 538 | 0 / 156 | 0 / 201 | 0 / 538 |

These are conditional neighbor footprints. Per-neighbor masks would be needed to turn heavily occluded correct geometry into clean texture crops. The earlier reference crop experiment supplied both exact corners and ownership masks and found 473 exact IDs in 639 usable crops missing an original chart. Its one-ring source extension gained eight photographed exact IDs on the original panel and lost six on 11 fit-disjoint views. The archived crop gate remains the comparison control. [Earlier crop and extension results](../product-pattern-and-openings/material.md#crop-availability-and-reference-diagnostics)

## Genuine partial faces

The mixed panels contain 32 screenshots and 32 layouts across 16 families, drawn from the previous 16-train and 16-validation decorative cohorts. They supply 120 reference-selected anchors, at most one complete visible face in each shape and span class per screenshot. Eligibility allows 6-pixel minimum projected side, four visible corners and at least 90% area visibility. The same proposal radius, pixels, budgets and scoring apply. One arm treats the actual photographed face as a unit. The comparator supplies an oracle nominal one-block square on the same signed plane through the actual block footprint, including any unoccupied portion of the square. That comparator uses reference geometry to establish scale and phase. Scores exclude the sampled block. A face can span one unit on both axes even when its block is partial or when that face lies inside a voxel.

| Anchor geometry | Anchors | Sites with zero nearby coplanar cubes | Qualified neighboring cubes, actual face as unit → unit square, top 16 |
| --- | ---: | ---: | ---: |
| Full cube, unit span | 32 | 0 | 236 → 236 / 558 |
| Slab, unit span | 16 | 14 | 22 → 22 / 31 |
| Stairs, unit span | 7 | 4 | 13 → 13 / 21 |
| Trapdoor, unit span | 9 | 8 | 4 → 4 / 4 |
| Door, unit span | 4 | 4 | 0 → 0 / 0 |
| Slab, sub-unit span | 16 | 9 | 0 → 22 / 45 |
| Stairs, sub-unit span | 16 | 11 | 0 → 28 / 47 |
| Trapdoor, sub-unit span | 10 | 7 | 0 → 23 / 39 |
| Door, fence or fence gate, sub-unit span | 10 | 10 | 0 → 0 / 0 |

The actual sub-unit slab and stair faces can still be valid rulers for similarly sized parts on the same plane. Their top-16 proposals respectively recover 65 and 35 photographed partial target pieces at 80% coverage and ownership, versus zero where those proposals use entire nominal unit squares. The nominal unit geometry covers more pieces at lower ownership. Door, fence and gate examples remain sparse. Panes and other partial categories have no eligible anchors on these panels. This is a part-extent confusion diagnostic. It leaves actual block-shape and state recognition unmeasured.

## Two source-only checks on the original development panel

The first check freezes one source-selected seed per frame for each selection rule. Chart confidence, projected area and retained sample fraction score the strongest choice. Foreground-first uses cached RGB-derived inverse depth among seeds with at least 75% of the best structural score. The shortlist holds at most 12 seeds, with one per chart. Both rules offer six centered scale or phase options and verify RGB repetition on two spatial checkerboards, requiring both chart axes. The verifier excludes sampled pixels inside the union of every offered seed and held-out neighbor crop. This strict exclusion leaves little room on small chart supports. Each checkerboard compares offsets two cells apart, so harmonic ambiguity can survive. The run keeps existing crop sites and changes no placement. The foreground-first rule selects a different seed six times. Both variants abstain on all 36 frames. Best offered ties the original at the strongest rule's 31 of 33 assessable seeds and 136 of 138 assessable held-out neighbors. Foreground-first likewise ties at 30 of 32 seeds and 149 of 151 neighbors, on its own roster. These seed rosters primarily select already-good photos.

The second check uses all 288 hash-screened sites to measure candidate availability without choosing a source winner. The bank offers 29 transforms: seven centered isotropic pitches from 0.5× through 5×, two one-axis expansions, four single-axis phase shifts and 16 expansions pinned to one original corner. Expansion offers must have a 12-pixel minimum side and at least 75% of their 12×12 sampling grid inside the image. The original crop is retained at every site. The source process writes all quads before reference grading. The table uses the same 80% coverage, 80% ownership and 0.20 UV RMS criteria for photographed complete full-cube targets.

| Hash-screened crop site | Sites | Original qualifies | Any offered crop qualifies |
| --- | ---: | ---: | ---: |
| Already qualified | 216 | 216 | 216 |
| Undersized | 14 | 0 | 2 |
| Other measured failure | 36 | 0 | 4 |
| Unassessable under complete-face criteria | 22 | — | — |

The six recoveries span six families. Recessed Loggia requires a 4× corner expansion and Screen Wall requires 2×. The other four recoveries use a single-axis phase shift. Selection from this bank can recover at most six measured failures even with reference labels. Atlas reranking was skipped. The result identifies a proposal bottleneck for this bank. A different geometry source could still offer the missed complete faces.

## Decision

The subsequent [depth-and-normal verifier diagnostic](VERIFIER.md) preserved observed cells and recovered 26/36 additional qualified faces versus 18/36 with seam ranking, using the same supplied reference grid. At 144 additions the counts were 77 versus 51, but the geometry ranker still emitted 67 false proposals. The [source-only replay on eight disjoint families](TRANSFER.md) weakens adoption: geometry finds 15/60 qualifying additions versus seam ranking's 14/60, with 31 versus 12 wrong-depth errors. At matched eligible sites, exact corners improve 11 to 12 qualified crops, while entirely new owners remain at 11. Retain the geometric evidence as a research direction; do not adopt this ranking rule. These are not new correctly placed Minecraft blocks.

Retain the observed-chart support rules for reconstruction. Reject the two-axis repeat selector and this finite chart-repair bank as default crop changes. The complete-quad diagnostic isolates recoverable local geometry at failed anchors, but the source-selected transfer sites mostly already have good anchors. At four additions per frame, a reference chooser could recover only 19 valid crops among 60 emitted outputs; the tested rule recovers 15. The next test should measure abstention and selection of sites with useful missing evidence while preserving existing crops. More precise corners at these selected sites do not resolve the forced-output failure. The [component ablation](ABLATIONS.md) changes error types without improving the transfer total. No production behavior or training objective is changed.

## Reproduce

Run from this checkout. Each command takes a fresh private output directory for its run. The source phases open only the pinned RGB and archived source artifacts. Grading checks frame and label digests separately. The mixed cohorts are the already committed `datasets/camera-relative` manifests. The two source-only runs write a hash-checked source receipt before reading labels. No sealed examples or checkpoint updates enter the commands.

```powershell
$env:PYTHONPATH = '.'
$env:OPENBLAS_NUM_THREADS = '1'
$python = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$data = 'D:/MinecraftDatasets/visible-block-training-v1'
$archive = 'C:/code/minecraft/unrenderer/runs'
$panel = "$archive/product-camera-texture-36/panel.json"
$material = "$archive/product-pattern-and-openings-36/material"
$out = "$archive/face-anchor-neighbors"
$scripts = 'experiments/face-anchor-neighbors'

& $python "$scripts/run.py" --dataset $data --panel $panel --material $material --out "$out/oracle-final"
& $python "$scripts/mixed.py" --dataset $data --out "$out/mixed-final"
& $python "$scripts/source.py" source --dataset $data --panel $panel --material $material --out "$out/source-01"
& $python "$scripts/source.py" grade --dataset $data --panel $panel --out "$out/source-01"
& $python "$scripts/extent_bank.py" source --dataset $data --panel $panel --material $material --out "$out/bank-01"
& $python "$scripts/extent_bank.py" grade --dataset $data --panel $panel --out "$out/bank-01"
& $python "$scripts/collect_results.py" --private-root $out --out "$scripts/RESULTS.json"
& $python "$scripts/render_examples.py" --dataset $data --oracle "$out/oracle-final" --charts "$archive/product-camera-texture-36/charts" --out "$scripts/evidence"
```
