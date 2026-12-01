# unrenderer

Reconstruct the visible blocks of a Minecraft build from a single screenshot, including their relative positions, block IDs, and observable states.

Read the [project plan](PROJECT_PLAN.md) for the training sequence, candidate-placement comparisons, release workflow, and recommended reviewer roles.

## Run the offline bootstrap

Install with `python -m pip install -e .` in a Python environment with CPU PyTorch. Set `$root` to the existing producer's `visible-block-training-v1/smoke` directory. The checked-in snapshot pins one training frame. Use a fresh run directory each time.

```powershell
$snapshot = 'datasets/producer-smoke.json'
$id = 'columned-porch-12-v0-p0-near-frontal-afternoon'
$run = 'runs/first-smoke'
unrenderer-train --root $root --snapshot $snapshot --epochs 1 --out "$run/reader.pt"
Copy-Item "$root/frames/$id/rgb.png" "$run/input.png"
unrenderer --image "$run/input.png" --checkpoint "$run/reader.pt" --out "$run/build.json"
unrenderer-score --root $root --snapshot $snapshot --split train --id $id --build "$run/build.json"
```

The build JSON contains integer positions in a common relative frame, predicted block IDs, and a supporting image sample in the declared evidence resolution. The bootstrap scorer selects a single translation by position overlap and reuses it for material scoring. It is intended for small frames. The train-frame run verifies plumbing. Held-out accuracy, state prediction and joint placement selection are subsequent milestones.

## Experiment history

Start with the [research workstreams and active experiments](experiments/STATUS.md) to see which branches are doing what, whether any weights changed, and what has been adopted. Read the [findings and confidence log](experiments/LEARNINGS.md) for decisions and unresolved questions, the [experiment document index](experiments/EXPERIMENT_INDEX.md) for historical receipts across branches, and [GitHub issues](https://github.com/jeremyepling/unrenderer/issues) for active research questions. The index is discovery; it does not imply every report has been reviewed.

## Training reports

Use the [guided screenshot review](https://unrenderer-training-review.vercel.app/review/) when a reconstruction decision needs visual feedback. The review page shows the evidence, offers frame-specific questions, and exports answers for sharing in chat.

See the [live training report](https://unrenderer-training-review.vercel.app/pilot-01/) and [reproduction commands](experiments/pilot-01/RUN.md). The dedicated [dataset producer](https://github.com/jeremyepling/unrenderer-dataset-creation) owns capture and labels. First-hit supervision and visual scoring run offline against frozen training and validation manifests.

For a new native fit, use the full producer data root. With CUDA PyTorch and enough GPU memory for the prepared samples, `--device cuda --device-resident` uploads them once. `--loss-report-interval` batches loss transfers and curve writes, while still recording every epoch and flushing on checkpoint epochs. Repeat `--save-epoch` to retain additional weights from the same optimizer run.

```powershell
$dataRoot = 'D:/MinecraftDatasets/visible-block-training-v1'
$run = 'runs/native-fit'
unrenderer-train --root $dataRoot --snapshot datasets/pilot-01/train.json --epochs 40 --native-ownership --device cuda --device-resident --track --loss-report-interval 8 --save-epoch 10 --out "$run/reader.pt"
python -m evaluation.training_report --root $dataRoot --snapshot datasets/pilot-01/validation.json --checkpoints "$run/reader.epoch-10.pt" "$run/reader.pt" --workers 4 --out "$run/validation"
```

The trainer defaults to CPU, one-epoch reporting and checkpoints at the existing `--track` milestones. Reports default to one CPU worker. Several workers can speed up larger reports, and a single worker avoids process startup on small reports.
