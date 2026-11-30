# Boundary-balanced ownership probe

**Decision. Keep the independent decoder and prioritize candidate geometry.** The balanced readout nearly restores independent placement at its zero cutoff by disabling most links. It removes 21 extras with the same correct-coordinate support and loses one of five correctly placed and named photographed owners. The balanced comparison yields no repeatable benefit at training-calibrated cutoffs. Supplying true owner groups to the same reducer yields zero correctly placed and named photographed owners on these held-out views. [Scores, hashes and training curve](ownership-probe.json)

## What changed

Freeze the native integer reader after 2,560 joint updates from seed 17 on the archived 64 fitting views from 32 families. In both arms, refit only the 66 weights and biases in the original two affinity output filters. Each arm starts with the original affinity weights, sees the same shuffled image order and uses Adam at 0.003 for 40 epochs. The frozen 32-channel features, integer XYZ candidates and material scores are shared. Only the affinity objective changes.

The unweighted arm replicates binary cross-entropy across all eligible visible edges, averaged equally across horizontal and vertical directions. The balanced arm assigns equal weight within each direction to the present same-owner, same-material cross-owner, other cross-owner and foreground/background boundary categories. The 64 training images provide 2,937,326 same-owner links, 307,041 same-material cross-owner links, 65,145 other cross-owner links and 77,712 foreground/background links. Edges with only background are excluded from both losses. The two readout fits and train-only cutoff calibration took 16.44 process seconds on CUDA. The full process including single-thread CPU scoring took 78.06 seconds.

Each RGB-only affinity build links predicted foreground neighbors at the declared cutoff and extracts connected components. The group reducer and final coordinate collision rule are identical to the [tiny-fit grouping experiment](SOURCE_GROUPING.md). The comparison uses every one of the 16 frozen validation views from eight disjoint families. The independent control reproduces all 16 archived scores. The reference-only arm gives true first-hit owners to the reducer and removes false foreground. Its XYZ and ID candidates remain frozen model predictions.

## Decoded results

| Build | Correct | Missed | Extras | Placement F1 | Typed F1 | Correct photographed owner | Photographed owner and ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen independent | 912 | 4,096 | 3,448 | 19.47% | 1.35% | 20 | 5 |
| Voxel pooling | 912 | 4,096 | 3,448 | 19.47% | 1.30% | 17 | 3 |
| Archived affinity, zero cutoff | 102 | 4,906 | 109 | 3.91% | 0.11% | 0 | 0 |
| Unweighted BCE, zero cutoff | 124 | 4,884 | 140 | 4.70% | 0.11% | 0 | 0 |
| Balanced BCE, zero cutoff | 912 | 4,096 | 3,427 | 19.51% | 1.35% | 19 | 4 |
| Unweighted BCE, training 25th percentile | 638 | 4,370 | 1,914 | 16.88% | 0.63% | 9 | 1 |
| Balanced BCE, training 25th percentile | 547 | 4,461 | 1,743 | 14.99% | 0.71% | 11 | 0 |
| Unweighted BCE, training median | 770 | 4,238 | 2,542 | 18.51% | 0.84% | 13 | 1 |
| Balanced BCE, training median | 737 | 4,271 | 2,474 | 17.93% | 0.73% | 14 | 1 |
| Unweighted BCE, training 75th percentile | 851 | 4,157 | 2,970 | 19.28% | 1.00% | 23 | 2 |
| Balanced BCE, training 75th percentile | 853 | 4,155 | 3,042 | 19.16% | 1.01% | 15 | 1 |
| Reference owner groups | 361 | 4,647 | 737 | 11.82% | 0.85% | 4 | 0 |

Each row scores with one integer translation per build. Under the fixed training-origin translation, all arms score zero correctly placed and named photographed owners. Balanced BCE at zero cutoff preserves all 568 independent coordinate hits at that origin and drops 21 extras. The independent and balanced zero-cutoff builds use the same ordinary per-frame translations. The single ordinary photographed owner and ID loss is on corner-pavilion left.

## What the link scores explain

The unweighted and balanced zero cutoffs accept 99.51% and 1.31% of 751,660 held-out predicted-foreground pairs. Unweighted BCE accepts 99.59% of labeled same-owner pairs and 99.76% of labeled same-material cross-owner pairs. Balanced BCE accepts 1.35% and 1.16%, respectively. The balanced zero cutoff splits 4,721 of 4,794 sampled photographed owners across multiple groups. It gets close to independent output because most patches remain separate. Percentile cutoffs use only predicted-foreground logits on fitting views. At the training median, balanced allows 48.56% of same-owner held-out edges and 44.81% of same-material cross-owner edges. Unweighted allows 44.69% and 38.62%, respectively. These nearby operating points give no reason to prefer the balanced ranking for reconstructing blocks.

Earlier candidate scoring at the same fixed training origin found only one of 5,008 held-out owners with any exact XYZ and material vote at this checkpoint. The reference-grouped build and the earlier candidate diagnostic place the next investment in the geometry and material candidates. Revisit group learning once more held-out blocks have an exact candidate and true-owner grouping improves the decoded result. This probe used one seed, frozen native features, a linear readout and one joint-mode reducer. [Exact candidate support](reference-headroom.json)

## Reproduction

The frozen checkpoint and comparator come from the seed-17 run in the [training budget experiment](RUN.md#held-out-training-budget). The pre-probe code revision was `01f67d769552789da9a9330b3665044c1aa0ed76` on `experiment/hour-performance`. The runner checks the exact checkpoint and manifest bytes. Replaying a separately trained CUDA checkpoint requires recording it as a distinct experiment.

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$base = 'runs/hour-performance/seed-17'
& $torch -m evaluation.frozen_ownership_probe --self-test
& $torch -m evaluation.frozen_ownership_probe --root D:/MinecraftDatasets/visible-block-training-v1 --checkpoint "$base/reader.epoch-40.pt" --archive "$base/validation/scores.json" --out runs/hour-performance/ownership-probe-replay/full.json
```

The full private receipt and refit weights are under `runs/hour-performance/ownership-probe`. The saved compact score retains all aggregate diagnostics, both alignments per frame and every frame fingerprint. No sealed captures or Minecraft launch were used.
