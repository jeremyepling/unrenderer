# Group native-reader votes by block

[GitHub issue #1](https://github.com/jeremyepling/unrenderer/issues/1) · [Vercel report](https://unrenderer-training-review.vercel.app/vote-grouping/)

Use the same four training images and the saved native epoch-200 checkpoint from the [native ownership experiment](../native-ownership/RUN.md). The [frozen manifest](../../datasets/pilot-01/tiny-train.json) has SHA-256 `b6c0890d7b046bba166c80f9e0e27b2583d6c867ffd619695adae217fda8aec7`. The weights have SHA-256 `03b17abe82dbe2dbc6b4050cf26f5222b9913acc59e4aca64872cdbc098073f0`. All three arms use the same weights, screenshot inputs and scorer. Code for inference and scoring is `aa6d199`. This is a four-image training-set replay.

- **Independent votes.** Round each foreground vote and keep the most confident vote per coordinate.
- **Ownership grouping.** Connect horizontally or vertically adjacent foreground samples where learned same-block probability is at least 0.50. Each connected group emits its strongest coordinate-and-ID pair by summed vote confidence. Track a contributing sample as evidence. If two groups emit the same coordinate, keep the one with greater support.
- **Ownership grouping with position check.** Add a local edge check that disallows a link when the two unrounded position votes differ by more than one block on any axis. A chain of links can still span multiple blocks.

Judge readiness for a small held-out pilot by greater own-position-plus-ID recovery, fewer extras and no decline in pooled position-plus-ID F1. Check the per-image outcomes for concentrated gains or avoidable losses. The scorer fits one translation per build using coordinate overlap, then uses it for ID and photographed-block scoring.

```powershell
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$weights = '../native-ownership/runs/native-ownership/reader.pt'
foreach ($decoder in 'independent','affinity','affinity-xyz') {
    python -m evaluation.training_report --root $root --snapshot datasets/pilot-01/tiny-train.json --split train --checkpoints $weights --decoder $decoder --out "runs/vote-grouping/$decoder"
}
```

## Result and decision

| Decoder | Correct positions | Missing | Extras | Position + ID F1 | Own position + ID |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent votes | 816 | 703 | 3,261 | 24.16% | 53 |
| Ownership grouping | 45 | 1,474 | 56 | 2.47% | 1 |
| Ownership grouping with position check | 81 | 1,438 | 225 | 3.40% | 0 |

The independent replay matched the saved baseline. Both grouping rules failed the pilot criterion. They emitted only 101 and 306 positions, respectively, across four images with 1,519 visible blocks. The next useful diagnostic is to separate large components that span several photographed owners from distinct components that choose the same coordinate. That can use the frozen weights and four images. Until recovery improves on this check, keep independent votes as the comparison baseline and hold the grouped decoder.

[Independent replay](independent/scores.json) · [Ownership grouping](affinity/scores.json) · [Ownership grouping with position check](affinity-xyz/scores.json)
