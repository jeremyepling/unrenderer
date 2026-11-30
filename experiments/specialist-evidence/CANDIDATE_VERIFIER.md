# A small source verifier for the fixed geometry bank

Keep the affine control. A verifier trained to recognize whether a source patch supports its exact photographed XYZ improved the fitting-family comparison but lost correctly named owners on primary development. The same fit gained some on secondary development. This does not justify a larger or GPU-trained version of the same scoring objective and cue set. [Machine-readable receipt](candidate-verifier-summary.json)

The source bank, rounded geometry, common anchor, and top-1 RGB ID of each patch are the same as in the [candidate audit](CANDIDATE_AUDIT.md). The verifier never receives the registered world position as a feature. It scores each distinct aligned voxel and supporting patch using class confidence and margin, agreement across the native, camera and frozen-depth proposal groups, distinct patch support at the voxel, and agreement from adjacent patches. It distinguishes agreeing adjacent patches with flat depth and normals from those across an observed depth or normal break. Related geometry variants count once per proposal group and the groups share some inputs.

The locked ridge-logistic fit used 6,010,001 distinct patch and voxel pairs, with 118,058 exact photographed-owner labels, from the 48 historical fitting views. Owner weights split across each owner’s offered candidates. The two frozen RGB readers had already trained on these families. Four-fold CV held out families from the new verifier fit and selected the 0.005 score margin under a pooled no-extra-increase rule. It did not test the whole pipeline on unseen families. The lock was written before scoring the 32 development views, whose source candidate arrays and affine outcomes replayed the original audit exactly. Fitting including CV took 74.0 seconds on one CPU thread and the complete replay took 117.0 seconds. No sealed fixtures or GPU were used.

The model first considers higher-scoring supporting evidence at the same affine voxel. It keeps the donor when the score gain does not clear the locked margin. The swap policy also lets a higher-scoring voxel supported by at least two patches replace a lower-scoring voxel, retaining the same output count with a 10% replacement cap. A fixed source control combines confidence, distinct proposal groups and neighboring support in the same two policies. The model inherits the chosen patch’s top-1 RGB ID. It neither trains a material head nor adjusts alignment.

## Held-out results

Each entry gives primary / secondary. Position counts and extras use the same total output budget within each fold. The common shift is the frozen affine registration. Ordinary scoring allows each emitted build one whole-build position-only shift.

| Method and registration | Correct positions | Extras | Exact photographed XYZ | Exact photographed XYZ and ID | Position-and-ID F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Affine, either shift | 2,109 / 2,161 | 9,207 / 8,454 | 257 / 264 | 35 / 52 | 3.87% / 4.32% |
| Confidence and support, fixed footprint | 2,109 / 2,161 | 9,207 / 8,454 | 201 / 276 | 22 / 58 | 3.61% / 4.05% |
| Verifier, fixed footprint | 2,109 / 2,161 | 9,207 / 8,454 | 225 / 295 | 30 / 61 | 3.82% / 4.26% |
| Confidence and support, swaps at common shift | 2,151 / 2,163 | 9,165 / 8,452 | 201 / 278 | 23 / 54 | 3.80% / 4.03% |
| Verifier, swaps at common shift | 2,152 / 2,157 | 9,164 / 8,458 | 228 / 297 | 30 / 58 | 3.93% / 4.33% |
| Confidence and support, swaps at ordinary shift | 2,170 / 2,204 | 9,146 / 8,411 | 181 / 297 | 23 / 61 | 4.22% / 3.91% |
| Verifier, swaps at ordinary shift | 2,170 / 2,196 | 9,146 / 8,419 | 233 / 347 | 29 / 63 | 4.19% / 4.13% |

On fitting-family CV, the locked verifier’s fixed-footprint and swap policies increase exact own IDs from 280 to 323 and 335. The swaps reduce pooled extras by five. Held-out fixed-footprint changes recover seven primary owners with exact IDs and lose 12. They recover 15 secondary owners with exact IDs and lose six. The shared shift keeps geometry fixed in this comparison and the allocation of evidence still fails to repeat across cohorts.

The geometry-changing policy replaces 1,124 / 1,054 voxels. At the common shift it gains more coordinate hits in primary and loses four in secondary. Exact own-ID changes are seven gains and 12 losses in primary, 16 gains and ten losses in secondary. The ordinary shifts move on five primary and seven secondary views, which accounts for why ordinary scoring can improve unowned coordinate counts without reproducing a gain in photographed owners under the common shift. The family results include both gains and losses. The small bank already contains many reference-detectable alternatives, but these local agreement and confidence cues fail to pick them reliably across build families.

## Replay

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$camera = '../camera-relative/runs/camera-pilot'
$normals = '../camera-relative/runs/pretrained-cues'
& $torch -m evaluation.specialist_candidate_verifier --self-test
& $torch -m evaluation.specialist_candidate_verifier --root D:/MinecraftDatasets/visible-block-training-v1 --camera-run $camera --train-normals "$normals/normal-cache-train" --secondary-normals "$normals/normal-cache-secondary" --audit runs/candidate-audit-01 --out runs/candidate-verifier-replay
```

Private execution receipts are `runs/candidate-verifier-01/locked-fit.json` and `runs/candidate-verifier-01/scores.json`. The compact receipt records the model, selected training-only score margin, provenance, pooled scores and family deltas.
