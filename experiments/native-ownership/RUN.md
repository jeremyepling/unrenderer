# Native detail and ownership on four images

[Research question and decision](https://github.com/jeremyepling/unrenderer/issues/1) · [Visual report](https://unrenderer-training-review.vercel.app/native-ownership/)

## Inputs and method

Both fits used the four training views in [the frozen manifest](../../datasets/pilot-01/tiny-train.json), seed 17, Adam at 0.003 and 800 updates. The manifest SHA-256 is `b6c0890d7b046bba166c80f9e0e27b2583d6c867ffd619695adae217fda8aec7`. The baseline is the saved CPU fit from [pilot 01](../pilot-01/RUN.md). The challenger and scorer ran from `f3a202dd9e143b58fb235617dbfcd07519c44a82` using PyTorch 2.11.0+cu128. The challenger fit ran on an RTX 4080. The same scorer aligned each build by one translation and checked the winning image sample against the actual photographed block.

The challenger sees every native RGB pixel in 4 × 4 patches and predicts one vote per patch. It also learns whether adjacent patch centers belong to the same block. The final decoder rounds coordinates and keeps the strongest material vote at each occupied location. It currently has no ownership grouping step. This comparison changes image detail, model capacity, context, and supervision together.

```powershell
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$snapshot = 'datasets/pilot-01/tiny-train.json'
python -m training.train --root $root --snapshot $snapshot --epochs 200 --seed 17 --track --native-ownership --device cuda --out runs/native-ownership/reader.pt
python -m evaluation.training_report --root $root --split train --snapshot $snapshot --checkpoints ../first-training-report/runs/tiny-01/reader.pt runs/native-ownership/reader.epoch-100.pt runs/native-ownership/reader.pt --out runs/native-ownership/comparison
```

## Decision

Hold larger training. The challenger raised strict position-plus-ID F1 from 15.80% to 24.16%. It recovered 53 of 1,519 photographed blocks at their own coordinates with correct ID, compared with 24 for the baseline. Extras rose from 1,206 to 3,261. The angled decorated gable gained 28 own-block-and-ID matches, accounting for 28 of the net gain of 29. Both morning views lost own-block-and-ID matches.

An independent audit found that sample centers covered 1,283 visible blocks at 96 × 60 and 1,490 at 360 × 225. The extra input detail exposes more blocks. Most of that opportunity still fails to reach the decoded build. The next bounded test is to group compatible image votes before placing one block per group and measure the same own-block and extras counts. These four views measure training-set recovery. They provide no held-out result.

[Matched scores and checkpoint hashes](comparison/scores.json) · [Baseline panels](baseline/README.md) · [Challenger panels](comparison/README.md) · [Training curve](curve.json)
