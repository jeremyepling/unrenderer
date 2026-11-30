# Training budget and throughput

This round tests whether the native integer reader benefits from more updates on the existing family-held-out pilot. It also checks whether the same comparisons can run faster. The [voting experiment](SOURCE_GROUPING.md) tests how much the saved tiny-pilot candidates can gain from grouping. The development snapshots contain 64 training images from 32 families and 16 validation images from eight separate families.

## Performance

| Comparison | Original | Revised | Verification |
| --- | ---: | ---: | --- |
| Frozen 24-image camera/depth factorial | 138.1 s | 90.4 s serial, 33.2 s with four CPU workers | All 96 build hashes and scores match the archived result |
| Four-image CUDA pilot, 800 updates | About 19 s in the repeated baseline | 14.7 s | Deferred reporting reproduced CPU weights and losses exactly. CUDA weights varied between unchanged baseline runs. |

The factorial reuses the fingerprinted source caches through the [scorer runbook](../camera-texture-ruler/RUN.md#score-from-existing-caches). The pose-only comparison also reproduced 48 build hashes and scores. The resident training options retain sample order, losses, precision and optimizer settings. PyTorch's strict deterministic mode rejected the existing CUDA cross-entropy kernel, so the timings don't establish checkpoint parity on CUDA. See [performance timings and hashes](performance.json).

## Held-out training budget

Each fit uses Adam at 0.003 and shuffle seed 17, with initialization seeds 17 and 31. Both carry the optimizer continuously from epoch 40 through epoch 125. We compare the same 16 shots at fixed checkpoints with the independent decoder and the existing overlap registration. The longer fits took about 111 and 102 seconds of process wall time.

| Seed | Updates | Placement F1 | Typed F1 | Photographed owner and ID | Missing | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 2,560 | 19.47% | 1.35% | 5 | 4,096 | 3,448 |
| 17 | 3,968 | 17.79% | 1.00% | 1 | 4,015 | 5,160 |
| 17 | 8,000 | 17.40% | 1.55% | 3 | 3,888 | 6,743 |
| 31 | 2,560 | 20.74% | 0.99% | 0 | 4,001 | 3,698 |
| 31 | 3,968 | 19.46% | 1.05% | 3 | 3,855 | 5,691 |
| 31 | 8,000 | 19.14% | 2.64% | 8 | 3,806 | 6,353 |

Typed F1 increased at the final checkpoint on both seeds while placement precision fell and extras rose. Recovery of the photographed block at its own coordinate with the exact ID disagreed across seeds. The historical seed-17 2,560-step classification run scored 0.34% typed F1 and zero photographed ID-and-position hits with the same recipe. Inference comparisons within each new run control for independently refitted CUDA weights.

[Seed 17 per-frame scores](seed-17-validation.json) · [Seed 31 per-frame scores](seed-31-validation.json) · [Historical baseline](../vote-round/RUN.md#held-out-results-and-scale-decision)

At equal per-image output counts, ranked by material confidence, the 8,000-step builds still had lower placement F1 and more extras on both seeds. Under each checkpoint's own registration, typed F1 was 1.77% and 2.82% for the final checkpoints. Holding translation fixed to the epoch-40 build reduced these to 0.92% and 1.28%, with one exact photographed-owner hit per seed. Much of the apparent gain depends on the scoring translation. [Seed 17 equal-output results](seed-17-equal-output.json) · [Seed 31 equal-output results](seed-31-equal-output.json)

The reference-origin diagnostic counts at least one correct material vote per owner before selection. That count rose from 859 to 1,732 for seed 17 and from 908 to 2,181 for seed 31. Exact XYZ and ID appeared together for only 12 and 15 of 5,008 owners after 8,000 updates. These label-assisted counts measure candidate support and are separate from ordinary reconstruction. [Reference-origin diagnostic](reference-headroom.json)

## Boundary readout on held-out families

The ownership probe refits only the two affinity output filters of the seed-17 epoch-40 checkpoint, with identical 2,560-update budgets. Geometry and material logits are shared. One refit uses ordinary binary cross-entropy. The other weights within-owner links, same-material boundaries, other block boundaries and foreground/background boundaries equally when present. Both use the same joint vote reducer as the four-image comparison.

| Owner selection | Correct coordinates | Extras | Photographed owner and ID |
| --- | ---: | ---: | ---: |
| Independent votes | 912 | 3,448 | 5 |
| Original affinity | 102 | 109 | 0 |
| Refit with ordinary loss at zero logit | 124 | 140 | 0 |
| Refit with balanced loss at zero logit | 912 | 3,427 | 4 |
| Reference owner groups and same reducer | 361 | 737 | 0 |

At zero logit the balanced readout links only 1.31% of predicted-foreground adjacent pairs. The three cutoffs calibrated from the fitting images also fail to give consistent recovery. True owner groups remove many extras and recover zero typed owners. This contrasts with the improvement from 711 to 1,038 on four fitting images. On the held-out pilot, improving the pool of position candidates takes priority over another grouping refinement. [Probe report and reproduction](OWNERSHIP_PROBE.md)

## Metric depth from frozen spatial features

The independent Astra Medium review recommended a matched center-depth head on frozen native RGB or Depth Anything V2 spatial features. Earlier work supplied only a scalar depth map. The spatial features reduced median metric depth error against the matched RGB head and frozen affine depth on both folds. At common output counts and the frozen affine translation, the feature head recovered 131 and 118 photographed positions, compared with 230 and 234 for the frozen affine baseline. Correct photographed IDs fell from 32 and 47 to 23 on each fold. Keep the affine baseline and the learned feature head as experimental evidence. [Matched feature probe](DEPTH_FEATURES.md)

A replay split the fitted residual into an image-wide median and a spatial remainder. The median alone preserved the frozen affine near-pair depth order and lowered median depth error on both folds. With common output counts and translation it raised correctly placed and named photographed owners from 32 to 41 on the primary fold and lowered them from 47 to 29 on the secondary fold. The result leaves affine as the reference and supports testing image-wide metric calibration as a simpler candidate. [Residual replay](DEPTH_RESIDUAL.md)

## Reproduce

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$train = 'datasets/pilot-01/train.json'
$valid = 'datasets/pilot-01/validation.json'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
foreach ($seed in 17, 31) {
    $out = "runs/hour-performance-replay/seed-$seed"
    & $torch -m training.train --root $root --snapshot $train --out "$out/reader.pt" --epochs 125 --save-epoch 40 --track --seed $seed --shuffle-seed 17 --native-ownership --native-coordinate-classification --device cuda --device-resident --loss-report-interval 16
    & $torch -m evaluation.training_report --root $root --snapshot $valid --checkpoints "$out/reader.epoch-40.pt" "$out/reader.epoch-62.pt" "$out/reader.pt" --out "$out/validation"
    & $torch -m evaluation.checkpoint_budget --root $root --snapshot $valid --checkpoints "$out/reader.epoch-40.pt" "$out/reader.pt" --out "$out/equal-output.json"
}
```
