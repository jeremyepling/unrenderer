# Neighbor ranking with source anchors

On 16 layouts from eight families absent from the original verifier panel, the source-anchor ranker recovered **15 correct-slot crops from 60 additions**. RGB seams recovered **14 from 60**. All 15 geometry-ranked owners lacked an archived evidence-point witness, and 45 additions failed qualification. On the 14 layouts with a complete same-site reference anchor, replacing source corners with exact corners changed the geometry result from 11 to 12 qualifying crops out of 56 and recovered 11 owners without an archived witness in both arms.

## Results

The frozen source rule selected an anchor for 15 of 16 layouts. Thirteen anchor crops met the seed grading thresholds. The `zigzag-wall-01` layout had zero archived chart cells and emitted zero additions. The source ranked and could grade additions for `market-court-08`, whose anchor face did not qualify for exact rescue. This layout supplied the one-crop advantage over seams at four additions. All 15 source-seeded layouts filled the one- and four-addition budgets.

| Scope and anchor | Ranker | Qualified at top one | Owners without archival witness | Qualified at top four | Owners without archival witness |
| --- | --- | ---: | ---: | ---: | ---: |
| All 16 layouts, source | Depth and normals | 6 / 15 | 6 | 15 / 60 | 15 |
| All 16 layouts, source | RGB seam | 4 / 15 | 4 | 14 / 60 | 14 |
| All 16 layouts, source | Grid distance | 1 / 15 | 1 | 4 / 60 | 4 |
| Same 14 layouts, source | Depth and normals | 5 / 14 | 5 | 11 / 56 | 11 |
| Same 14 layouts, exact | Depth and normals | 6 / 14 | 5 | 12 / 56 | 11 |
| Same 14 layouts, source | RGB seam | 3 / 14 | 3 | 11 / 56 | 11 |
| Same 14 layouts, exact | RGB seam | 4 / 14 | 4 | 11 / 56 | 11 |
| Same 14 layouts, source | Grid distance | 1 / 14 | 1 | 3 / 56 | 3 |
| Same 14 layouts, exact | Grid distance | 1 / 14 | 1 | 4 / 56 | 3 |

Every qualifying proposal in the table matched its intended UV slot. At four additions on all 16 layouts, depth and normals ranked 8 background misses, 31 parallel-depth misses, 2 other-orientation misses and 4 below-threshold same-plane faces. RGB seams ranked 32 background misses, 12 parallel-depth misses and 2 other-orientation misses. The correct-slot crop metric measures image evidence for a local neighbor and supplies no exact block ID.

| Full eligible inventory | Valid additions | Distinct qualified owners at the intended slot | Distinct owners without an archive witness | Layouts without any qualifying candidate |
| --- | ---: | ---: | ---: | ---: |
| All source layouts | 534 | 28 | 28 | 9 / 16 |
| Same 14 layouts, source | 488 | 19 | 19 | 8 / 14 |
| Same 14 layouts, exact | 491 | 22 | 19 | 7 / 14 |

The full eligible inventory applies the same grader to every frozen candidate and deduplicates owners within each frame. Exact corners added only three qualifying opportunities in the paired pool and yielded the same 19 distinct owners without an archived witness in aggregate. A label-assisted best possible ordering of the source candidates could qualify at most **7 of 15** additions at one per frame and **19 of 60** at four. The four-addition budget therefore forces at least 41 false proposals on this roster, four fewer than the 45 observed. On the paired subset, the four-addition ceilings were 15 of 56 with source corners and 18 of 56 with exact corners. Both ceilings include at most 15 owners without an archived witness. The original oracle result depended on its selected anchors and panel. Keep the verifier as a diagnostic on this evidence.

## Evaluation

The frozen roster contains 16 previously studied development layouts from eight families absent from the original 36-frame verifier panel. Each family contributes one layout from the earlier discovery panel and one from its confirmation panel. The transfer used the archived RGB, depth, normals, chart cells and evidence points. These layouts are family-disjoint from the verifier panel and remain previously studied development examples.

The source pass selected one existing chart cell per frame with the previously used strongest-chart rule. The ranking uses chart confidence, projected cell size and retained crop samples. It uses the unmodified source quad at that site and runs the same depth and normal scorer, RGB seam ordering and grid-distance ordering as the original verifier. Existing archived cells are preserved. Only offsets missing from the selected chart's archive compete for additions.

The exact rescue pass then looks up the reference face at the frozen source evidence point. It uses exact corners only if that same site has a visible complete full-cube face with corners at least 12 pixels apart along every side. This arm uses the same archived UV roster. An archived UV slot can correspond to a different physical screenshot region when the anchor grid changes. If the source quad and exact quad yield different eligible offsets, each keeps its own ranked list and receives the same per-frame budget up to the smaller eligible count.

The final pass uses native first-hit labels to evaluate both frozen rankings. A qualified addition must recover a photographed coplanar full-cube neighbor within the reference neighborhood, with at least 16 visible pixels, at least 80% coverage and ownership, and normalized corner RMS at most 0.20. The correct-slot count additionally requires that the matched owner be the one at the proposed UV offset in the reference grid. An owner without an archive witness has zero archived evidence points on that face across all charts. The unconditional source denominator includes all 16 layouts, including any frame with no proposal or no gradeable source anchor.

## Reproduction

Run from the experiment checkout with a fresh output directory. The source phase writes the complete manifest and source ranks before either later phase reads the frame labels. The exact rescue phase uses reference data to establish only the same-site anchor. The grade phase checks both sets of frozen score artifacts before assessing their outputs.

```powershell
$env:PYTHONPATH = '.'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$base = 'C:/code/minecraft/unrenderer/runs'
$out = "$base/face-anchor-neighbors/transfer-01"
$script = 'experiments/face-anchor-neighbors/transfer.py'
foreach ($phase in @('source', 'exact', 'grade')) {
    & $py $script $phase --base $base --out $out --dataset D:/MinecraftDatasets/visible-block-training-v1
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
```

[Transfer script](transfer.py) · [Public run receipt](TRANSFER.json) · [Frozen verifier](VERIFIER.md) · [Component ablation](ABLATIONS.md)
