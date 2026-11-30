# Source grouping with the frozen integer reader

The four fitting views reproduce the archived independent and reference-grouped results. Global voxel pooling recovers 11 net correctly placed and named photographed owners with identical coordinate support. Local anchors recover 13 and remove 115 extras, while dropping 32 correct coordinates. Requiring two joint votes removes 268 extras and retains 719 correctly placed and named owners, eight more than independent. Reference grouping recovers 327 net correctly placed and named owners with the same vote reducer. Keep the source selectors experimental pending a family-held-out comparison.

## Matched builds

The four views from two fitting families come from the [tiny training snapshot](../../datasets/pilot-01/tiny-train.json). The CPU replay uses the 8,000-update integer-coordinate checkpoint, seed 17, from the [fitting audit](../camera-texture-ruler/PILOT_FIT.md). The base revision is `e208f2e0ea2f17143ec843dbc3ac9de99dcf5d43` on `experiment/hour-performance`. Each source arm freezes its predicted build before opening first-hit labels. Each grouped arm uses the most frequent joint XYZ and material ID vote, with ties resolved by the strongest supporting material confidence and then patch order. The independent coordinate collision rule resolves competing group winners. Voxel pooling buckets exact predicted XYZ across the image, so the rule only changes the material and evidence chosen at each existing coordinate.

| Method | Correct | Missed | Extras | Placement F1 | Typed F1 | Photographed owner and ID | Gained / lost photographed owner and ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 1,441 | 78 | 498 | 83.34% | 81.49% | 711 | — |
| Independent, reference foreground mask | 1,441 | 78 | 487 | 83.61% | 81.81% | 713 | 2 / 0 |
| Voxel pooling | 1,441 | 78 | 498 | 83.34% | 82.24% | 722 | 12 / 1 |
| Learned affinity | 30 | 1,489 | 5 | 3.86% | 3.73% | 9 | 1 / 702 |
| Learned affinity with one-block XYZ edge gate | 151 | 1,368 | 129 | 16.79% | 13.67% | 17 | 5 / 697 |
| Local XYZ anchors | 1,409 | 110 | 383 | 85.11% | 83.72% | 724 | 31 / 18 |
| Local anchors, abstain on one joint vote | 1,381 | 138 | 230 | 88.24% | 86.90% | 719 | 40 / 32 |
| Reference owner groups | 1,192 | 327 | 43 | 86.56% | 85.77% | 1,038 | 446 / 119 |

The score columns use one best integer translation per build. Gained and lost counts compare against independent at the fixed training origin. Among these arms only the affinity builds move at ordinary registration. At fixed origin affinity has 30 correct coordinates, five extras and ten correctly placed and named photographed owners. Affinity with the XYZ gate has 150 correct coordinates, 130 extras and 19 correctly placed and named photographed owners. Typed F1 requires correct coordinates and ID. The photographed-owner metric also requires the winning RGB patch to depict the credited owner. [Per-frame scores, paired changes and hashes](source-grouping.json)

## Grouping errors

With the same foreground patches, voxel pooling merges distinct photographed owners in 1,522 of 1,939 groups. Of those groups, 1,464 contain at least two owners of the same material. Local anchors form 2,877 groups by accepting bounded one-step halos around connected exact-XYZ cores of at least three native patches. They reduce minority-owner patch assignments from 28,842 to 25,081. The grouping still merges distinct owners in 1,665 groups, including 1,573 with a same-material pair. It splits 1,407 of the 1,490 sampled owners across at least two groups. Abstention drops 588 groups, covering 603 patches. On gable-eaves left, local anchors gain 12 net photographed owner and ID hits. On gable-eaves near-frontal, they lose three. All 115 removed extras and 32 lost coordinate hits come from retaining a subset of the independent candidates.

The original affinity threshold accepts 175,033 of 175,779 first-hit same-owner edges and 21,587 of 23,951 edges between distinct photographed owners among predicted foreground pairs. It accepts 18,006 of 20,182 same-material cross-owner edges. Tightening the logit threshold from zero to two lowers same-owner acceptance to 62.54% and cross-owner acceptance to 36.99%. The grouped build still loses 75 correctly placed and named owners at fixed origin. At logit four, same-owner acceptance falls to 0.63% and the decoded scores match independent. The checked stricter thresholds either leave damaging links or erase the grouping effect.

## Next planned test

Fit an ownership readout on frozen RGB features and freeze the candidate geometry and material heads. Give separate normalized weight to same-owner links, same-material adjacent-owner boundaries, other adjacent-owner boundaries and foreground/background boundaries. Compare against an identically initialized readout with the original unweighted link loss. Fit the operating threshold on development families and replay both readouts with the same joint-vote selector on a separate family panel. Keep independent, voxel pooling and reference owner grouping as controls. Measure boundary acceptance by type, owner splits, preserved correct owners, and correctly placed and named photographed owners at comparable extras. If ranking remains poor with frozen features, the next question is whether patch features need a wider view of block boundaries. If reference grouping itself offers little gain on held-out families, fix candidate geometry before investing in owner grouping.

## Reproduction

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$checkpoint = '../camera-relative/runs/front100-ruler/gpu-long/integer/reader.pt'
& $torch -m evaluation.pilot_fit_source_grouping --self-test
& $torch -m evaluation.pilot_fit_source_grouping --root D:/MinecraftDatasets/visible-block-training-v1 --checkpoint $checkpoint --out runs/hour-performance/source-grouping-replay.json
```

The Python command verifies exact archive, checkpoint and snapshot hashes, every producer frame receipt and its listed inputs, normal RGB-only independent prediction, and per-frame archive scores for the independent, reference-masked and reference-owner arms. Pooling's coordinate support was identical before scoring. The scored replay took 15.8 process seconds through result construction. No training, sealed inputs or Minecraft client was used.
