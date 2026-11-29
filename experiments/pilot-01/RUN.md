# Pilot 01

Producer: jeremyepling/unrenderer-dataset-creation at c8e528a60b2fcba19c9b216dbffd07125360439a for the split recipe. Native frame receipt hashes in datasets/pilot-01 identify the actual data. Train and validation each contain two daytime views per assigned family. The tiny diagnostic uses four training images. All three selections were frozen before their respective fits. This is a bounded baseline with a fixed 96 × 60 reader, CPU Adam at 0.003, seed 17 and one update per image. The reference geometry is used only in supervision and scoring.

From the checkout with the project installed, choose fresh run and report directories for a replay.

```powershell
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
python -m training.train --root $root --snapshot datasets/pilot-01/train.json --epochs 20 --track --out runs/pilot-01/reader.pt
python -m evaluation.training_report --root $root --snapshot datasets/pilot-01/validation.json --checkpoints runs/pilot-01/reader.epoch-1.pt runs/pilot-01/reader.epoch-10.pt runs/pilot-01/reader.pt --out experiments/pilot-01/validation
python -m training.train --root $root --snapshot datasets/pilot-01/tiny-train.json --epochs 200 --track --out runs/tiny-01/reader.pt
python -m evaluation.training_report --root $root --split train --snapshot datasets/pilot-01/tiny-train.json --checkpoints runs/tiny-01/reader.pt --out experiments/pilot-01/tiny-train
Copy-Item runs/pilot-01/reader.curve.json experiments/pilot-01/curve.json
python -m evaluation.site experiments/pilot-01
```

Each panel uses a predetermined frame index. Green and yellow require the winning model sample to belong to the photographed block at the registered position. Blue marks a position credited from other image evidence, including background. Black is outside the visible reference blocks. Extras are reported numerically. This run compares checkpoints of the same reader. Historical wall-reader scores use different cohorts and are unsuitable as a matched baseline. The tiny model saw its four scored images during training.
