# Realistic V2 native-reader pilot

**Decision:** retain the V2-trained checkpoint as the current RGB-only experimental comparator on realistic V2. It is not a replacement for the camera/texture pipeline or a production release. Prioritize this dataset for further development and report its three scene tiers separately.

This native-reader experiment is an auxiliary comparison. Its reference is the saved RGB component used in the product camera/texture experiments (`be56fc5…`), and its candidate has the same native-detail model and three supervised targets, trained on V2. It does not reproduce the latest complete reconstruction approach. Jeremy clarified that the intended comparison is the newer camera/texture pipeline. That replay is tracked in [issue 3](https://github.com/jeremyepling/unrenderer/issues/3), with its frozen arms and adoption history in [HYBRID_REVIEW.md](HYBRID_REVIEW.md). Keep the native-reader results as a control, not as a substitute for the hybrid test.

## Frozen inputs and training

- Dataset: [producer manifests and audit](../../datasets/realistic-v2/README.md), 288 training frames/16 families, 108 validation frames/six disjoint families. Each family keeps all tiers, angles and lighting together. No sealed frames.
- Primary checkpoint: `C:/code/minecraft/unrenderer/runs/realistic-v2-pilot/20261201/native-detail/reader.pt`, SHA-256 `e81952fc5f6208ac8540f7f986eada43ec4b812b6cb25e664e12a90a58c61856`.
- Archived baseline: `C:/code/minecraft/unrenderer-worktrees/camera-relative/runs/camera-pilot/baseline.pt`, SHA-256 `be56fc5b7698c44c0f3e5329cb382dc513f45aa1ae8be92c106bfdb1a9709810`.
- V2: seed 17, Adam 0.003, 10 epochs, 2,880 optimizer steps, CUDA RTX 4080, device-resident training samples. Intermediate epochs 1 and 5 retained. Final epoch 10 was fixed before evaluation rather than selected from validation results.
- Old model: same architecture and native resolution, 40 epochs/1,920 updates on 48 V1 images across 24 families, 57 material classes. V2 has 126 material classes and a different shuffle sequence. This is not an isolated experiment on dataset size, architecture, or compute.
- V2 native training subprocess: 71.10 seconds, including data verification/preparation. This is not measured kernel-active GPU time. The raw training receipt records environment, source hashes, commands and timing scope.

An auxiliary 96×60 fit finished before Jeremy clarified that the latest models were the intended comparison. It is retained privately for recoverability and is not a primary comparison arm. No additional fit was needed: the completed native V2 arm already matched the relevant saved model architecture.

## Evaluation and results

The evaluator uses only an RGB file and checkpoint for prediction. It applies the historical maximum coordinate-overlap translation, breaking ties lexicographically, once per complete output. Shape and vocabulary subsets retain that same registration. Photographed ownership requires the winning image sample to come from the block at the registered position. Coordinate-only hits can be coincidences and are reported separately.

| Scene tier | Visible targets | Photographed correct placement | Also correct material | Extras |
| --- | ---: | ---: | ---: | ---: |
| Full-cube construction | 19,098 | 21 → 131 | 4 → 46 | 29,703 → 21,596 |
| Structural detail | 20,272 | 23 → 133 | 2 → 52 | 29,773 → 21,275 |
| Decorative detail | 20,498 | 18 → 141 | 2 → 45 | 30,436 → 22,289 |
| All tiers | 59,868 | 62 → 405 | 8 → 143 | 89,912 → 65,160 |

All 18 family×tier groups improve coordinate overlap and reduce extras. Sandstone courtyard regresses in exact coordinate-plus-ID counts because its vocabulary coverage worsens; modern loft still has no photographed exact-ID success. On 11,662 targets both vocabularies can name, exact coordinate-plus-ID improves 308→708 and photographed exact-ID improves 0→27. Expanded vocabulary helps, but does not explain every observed gain.

Only 143/59,868 targets have exact IDs and photographed placement, and about 73% of emitted blocks are extras. All photographed exact-ID successes are full cubes. The 3,936 partial-shape targets include eight coordinate-plus-ID hits (six slabs, two fences/gates), none backed by their own photographed pixels. Block state correctness is unmeasured because this reader emits IDs without state predictions. Authored scenic terrain is included; the data does not preserve a clean structure/terrain role for filtering.

The 18-image training subset is six source-hash-selected images per tier. It is a seen-data diagnostic, not a tiny-data memorization experiment or a clean estimate of the train/validation gap. Validation has six independent layouts with 18 controlled exposures each, not 108 independent buildings. Epoch 5→10 gains 72 photographed exact-ID matches and adds 22,423 extras; do not extrapolate that more epochs alone will solve reconstruction.

## Verification and artifacts

The independent data reviewer checked all 396 producer receipts and data files, family grouping and native model geometry. Exact registration matched 103 synthetic cases, including ties and sparse cases. Three fixed images per final checkpoint matched the original CPU decoder and registration; CUDA outputs also matched those six CPU cases exactly with TF32 disabled. The final shape-reporting replay reproduced all 468 per-frame decoded-build fingerprints and all primary scores from the original evaluation.

Raw checkpoints, curves, per-frame predictions and full scores remain under `C:/code/minecraft/unrenderer/runs/realistic-v2-pilot/20261201/`. The corrected evaluation directory is `matched-validation-v2`; it preserves decoded builds for future aggregation without rerunning models. The initial `matched-validation` receipt is retained. Only selected evidence images and compact reports are published; full dataset assets, checkpoints and raw human responses remain outside the site.

[Full results](RESULTS.md) · [Compact receipt](evaluation-summary.json) · [Independent review](DATA_REVIEW.md) · [Visual report](https://unrenderer-training-review.vercel.app/realistic-v2-pilot/)

## Reproduce

`run_training.py` contains the exact original two-arm commands and refuses to overwrite its output. For a new reproduction choose a fresh private run ID; the native arm uses the same `training.train` module as main. The primary evaluation has its own executable wrapper:

```powershell
./experiments/realistic-v2-pilot/Run-Evaluation.ps1 `
  -Python <CUDA-python.exe> -DatasetRoot <V2-training-data> `
  -TrainManifest datasets/realistic-v2/train.json `
  -ValidationManifest datasets/realistic-v2/validation.json `
  -Baseline <be56fc5-checkpoint> -Native <e81952f-checkpoint> `
  -Output <fresh-private-output> -Device cuda -WithIntermediate
python experiments/realistic-v2-pilot/render_report.py --raw <completed-evaluation-output>
```

The reporting scripts collect results; they do not select thresholds, tune per-example rules or grant deployment approval. Next steps should retain this RGB comparator, distinguish material recognition from geometry and ownership, and check whether improvements survive the supported-face/assembly stages before a larger training run.
