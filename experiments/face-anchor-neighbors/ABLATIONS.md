# Depth and normal component ablation

Ranking by depth residual alone cut parallel-depth errors from 31 to 24 at four additions per source-seeded frame, with 15 qualifying owners in both arms. Ranking by normal agreement alone yielded 42 parallel-depth errors and 13 qualifying owners. The depth-only ordering also raised other-orientation errors from 2 to 9. The frozen score components distinguish different failure classes, and neither component increased the transfer recovery count.

This exploratory comparison followed the transfer run. It used the saved component scores and froze the new orderings before reading ownership grades for this pass. Every method ranks the same eligible candidate roster at each budget. Both panels contain previously studied development frames.

| Panel | Ranker | Qualified at top one | Qualified at top four | Top-four owners without archived witness | Top-four parallel-depth errors | Top-four other-orientation errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original reference anchors | Depth and normals | 26 / 36 | 77 / 144 | 59 | 35 | 6 |
| Original reference anchors | Depth residual | 24 / 36 | 72 / 144 | 52 | 18 | 27 |
| Original reference anchors | Normal agreement | 20 / 36 | 68 / 144 | 54 | 53 | 6 |
| Original reference anchors | RGB seam | 18 / 36 | 51 / 144 | 35 | 21 | 11 |
| Original reference anchors | Grid distance | 13 / 36 | 35 / 144 | 28 | 31 | 37 |
| Family-disjoint source anchors | Depth and normals | 6 / 15 | 15 / 60 | 15 | 31 | 2 |
| Family-disjoint source anchors | Depth residual | 6 / 15 | 15 / 60 | 15 | 24 | 9 |
| Family-disjoint source anchors | Normal agreement | 6 / 15 | 13 / 60 | 13 | 42 | 0 |
| Family-disjoint source anchors | RGB seam | 4 / 15 | 14 / 60 | 14 | 12 | 2 |
| Family-disjoint source anchors | Grid distance | 1 / 15 | 4 / 60 | 4 | 14 | 7 |

The transfer denominator includes the 16th layout with no source seed, which used none of its slots. The reference-anchor panel and source-anchor transfer panel have separate candidate rosters and reference policies. [Original verifier](VERIFIER.md) · [Source transfer](TRANSFER.md)

## Reproduction

Run from the experiment checkout after both source passes are available. The `rank` phase requires only the frozen component scores. The `grade` phase verifies the frozen orderings and then reads the saved oracle grades or the development frame labels.

```powershell
$env:PYTHONPATH = '.'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$root = 'C:/code/minecraft/unrenderer/runs/face-anchor-neighbors'
$out = "$root/ablations-01"
$script = 'experiments/face-anchor-neighbors/ablations.py'
& $py $script rank --verifier "$root/verifier-01" --transfer "$root/transfer-01" --out $out
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $py $script grade --verifier "$root/verifier-01" --transfer "$root/transfer-01" --out $out --oracle "$root/oracle-final" --dataset D:/MinecraftDatasets/visible-block-training-v1
```

The aggregate receipt includes all false classes, empty budget slots, the input receipts, and the frozen ordering's SHA-256. [Ablation script](ablations.py) · [Public run receipt](ABLATIONS.json)
