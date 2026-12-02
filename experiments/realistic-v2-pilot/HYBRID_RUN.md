# Realistic V2 camera and texture replay

The frozen Realistic V2 validation manifest supplies 108 images. Each scene tier has 36 images across the same six families. Angles and lighting variants are repeated views of those families. The V2 native outputs come from the existing matched validation run. The hybrid replay uses the archived V1 RGB material head, camera-relative head, depth calibration and chart assets, with zero optimization steps.

## Source policies

- **Multiplier parent.** Infer camera-relative votes with the archived camera model. Combine predicted depth and normals with the archived texture-ruler multiplier and prepare the unfiltered build.
- **Extra faces.** Keep the historical 80% per-frame adjacency selection, ranked by patch support and three-dimensional face-sharing neighbors. Rank an admitted primary chart crop by pattern and chroma. Where the primary crop is absent, admit an alternate voted face only when its whole and central crops select the same ID. Other candidates use the original 57-ID patch fallback.
- **Extra faces with grayscale guard.** Use the same blocks, winning image samples and admitted crops. For a crop below a luma standard deviation of 0.035, use the archived grayscale and edge ranking. The original patch fallback stays fixed.
- **Same-crop broad atlas.** Use the same fixed crop and fallback roster with the existing open chart retrieval beam and open RGB patch fallback. The atlas covers 1,191 IDs. This experimental texture choice uses the existing crops. The later all-visible-face scorer uses a different crop search.

The chart and hybrid source phases read RGB, archived weights, fixed lens parameters and RGB-derived charts, depth and normals. The source manifest authenticates input RGB hashes. Ground-truth coordinates, block states and first-hit owner rasters enter grading after the source receipt is complete. The grader uses the overlap-maximizing integer translation of each hybrid multiplier parent for all three filtered material arms. The saved V2 native build receives its own overlap-maximizing translation. Ties use the lexicographically smallest translation. Primary scores include every visible reference block, including frames with no emitted foreground. The photographed-position metric requires the winning source sample to belong to the block at the registered coordinate. The grade also measures alternate crop provenance.

See [the historical reconstruction](https://github.com/jeremyepling/unrenderer/blob/b5fd9f1/experiments/product-pattern-and-openings/README.md) and [the grayscale comparison](https://github.com/jeremyepling/unrenderer/blob/4a0ecd6/experiments/product-pattern-and-openings/material-combined-cues.md).

## Commands

Run from the Realistic V2 experiment worktree. Use the independent V2 dataset release and a fresh output path. The pinned Windows chart host uses Python 3.12.14 and the archived ONNX Runtime 1.23.2 CPU provider. The neural replay uses the existing Python 3.13.5 PyTorch 2.11.0+cu128 environment. The wrapper sets one OpenBLAS/OMP host thread. The chart stage uses two ONNX threads per worker. The geometry readers run on the RTX 4080 with TF32 disabled. Atlas ranking, geometric postprocessing and grading run on the CPU.

~~~powershell
$chart = 'C:/Users/jerem/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$torch = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$data = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/realistic-training-pilot-v2/training-data'
$base = 'C:/code/minecraft/unrenderer/runs/realistic-v2-pilot/20261201'
$job = @{
    ChartPython = $chart
    TorchPython = $torch
    DatasetRoot = $data
    Output = "$base/hybrid-v2-replay"
    NativeScores = "$base/matched-validation-v2"
}

& ./experiments/realistic-v2-pilot/Run-Hybrid.ps1 @job -Phase charts -Workers 3 -Smoke
& ./experiments/realistic-v2-pilot/Run-Hybrid.ps1 @job -Phase source-and-grade -Smoke
~~~

After the smoke passes, run the following commands in separate sessions with the same inputs and output. Source processing can consume each chart after its atomic provenance receipt arrives. Grading waits for the complete chart and source receipts.

~~~powershell
& ./experiments/realistic-v2-pilot/Run-Hybrid.ps1 @job -Phase charts -Workers 6
& ./experiments/realistic-v2-pilot/Run-Hybrid.ps1 @job -Phase source-and-grade -Stream
~~~

## Verification and provenance

The three-image chart smoke used Quartz Modern Villa at the same noon angle in each tier. It produced 28, 27 and 2 charts in 36.42 seconds. The archived Columned Porch comparison reproduced the multiplier positions, IDs and winning pixels, then reproduced both material decisions and alternate provenance for all 601 filtered candidates. In the three-image V2 smoke, CPU and CUDA predictions agreed on decoded positions, IDs and evidence, including the broad-atlas control. The grading smoke reproduced the saved native scores and reconciled each material arm's original, alternate and patch-fallback counts.

The six-worker chart pass finished in 483.41 seconds with the smoke outputs reused. It found 196 charts in full-cube construction, 126 in structural detail and 100 in decorative detail. The streamed source command took 722.49 seconds. Its 108 per-frame source times totaled 708.03 seconds, including 30.97 seconds for camera and ruler geometry. Across the command, CUDA reader forwards took 1.71 seconds, or 4.31 seconds including transfers. The chart pass and source replay overlapped, so their elapsed times describe separate commands. Label-side grading took 10.71 seconds. All three commands completed successfully.

| Frozen input | SHA-256 |
| --- | --- |
| V2 producer capture plan | 2c24ec8435420ee637b8727f21442e488a717d6909e63759bc5c939cb254efab |
| V2 train manifest for shape catalog comparability | ca1c40ed89e16e62e0188166912d49d62f04394f91f4d740a167d6517af3753e |
| V2 validation manifest | 6487bd819bb9705133a01846f69f33dbb6262fcc89665f8e88044a2086349f1a |
| Validation RGB panel | ec337c0d325904e4f1d2e3bf9b569c537b814e9e11f99b358e89e30361b73f41 |
| RGB chart cache receipt | dce44dacbf98ceba715e479ae358f2db0337c44b0de9f7059778645a2e126289 |
| Historical V1 baseline.pt | be56fc5b7698c44c0f3e5329cb382dc513f45aa1ae8be92c106bfdb1a9709810 |
| Historical V1 camera.pt | 64794783a96493ebab27b5a8f170bc9615778e5cdd2b9c92ac099f6da2578c54 |
| Historical V1 calibrated-depth.json | 83df5b031a6940fbada27cf967ee63170b94f710977cdb665e1ca99d71981c33 |
| V2 native epoch 10 control | e81952fc5f6208ac8540f7f986eada43ec4b812b6cb25e664e12a90a58c61856 |
| Saved V2 native grading receipt | cf5a3462482965e278a46d4e044bc7365ef38cbc2cbedd6ab32a45af82c18d5f |
| Java 26.3 atlas manifest | f33529ac90984827e82bf8720d8bd122e11f1386fb6c49a70379437a3c4c54a2 |
| Frozen source depth model | fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d |
| Frozen source normal model | 24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0 |
| Native geometry audit client assets | 4508d006323f24fa02876310c192d739af56516eb259000ac50f0909a68c9a2d |

The hybrid policy worktree revision is cf6eaafdf383c1478138f012fddae04b6f40837f. The pinned chart builder repository revision is fb1c5e76d3ac0a51cbe00b277de9b51a19db17e9 and its builder SHA-256 is b30add7dec62871ce68b7a94a9211c1ca3895a5bfd07a91a1a020b299af92513. The V2 validation snapshot binds every frame report to the producer capture and its data hashes.

The run uses the private directory C:/code/minecraft/unrenderer/runs/realistic-v2-pilot/20261201/hybrid-v2. The charts/receipt.json file records every RGB, chart packet and sampled-field fingerprint. The chart packets authenticate their source surface maps. The source/receipt.json file records each predicted build and witness file hash, per-image source timing, model and atlas identity, and the archive control. The report/scores.json file records per-image reconstruction, attribution and shape counts. The report/summary.json file has the tier-level report inputs. Six fixed RGB-hash-selected examples have paired overlays in report/. The source and grader record their script digests in the receipts.

The final verification checked the hashes of all 432 decoded hybrid build files and 108 witness files. It reconciled the block-shape totals with each arm's primary counts and the material-source attribution with each arm's exact coordinate and photographed ID counts. See the [compact receipt](hybrid-summary.json).

| Completed output | SHA-256 |
| --- | --- |
| source/receipt.json | 8bc1c1f9f1f5888bcc88442aeb3777bb432536e1e016754606be5a1a2551fc43 |
| report/scores.json | 1fb65caeab3f9b73be2d82f63eba0f4aafcd3a6ae54f88bd9bff3d103e22f36c |
| report/summary.json | e20aea11a6b695276166842010a5655a55cf3abc7a797c7041c6378980911f4b |

| Adapter | SHA-256 |
| --- | --- |
| Run-Hybrid.ps1 | 7863e2906a03ce919f114271094c0cc2a2a48c52d56330e80a7a190172415729 |
| hybrid_charts.py | 35b270f99efe2a977fd6b59eca97d7dd3fa7153de8b4af325a4a2678e53df2cc |
| hybrid_source.py | 676a8ac26f1e511bfebcabc042faafa7f76e7444409b49d9911106bd94a4ad1e |
| hybrid_grade.py | c006acd1d723d5ede1d65fccc22898c5c98a8a4c659bec626a56f1e0cfabec1d |
