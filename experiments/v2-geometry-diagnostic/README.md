# Realistic V2 recorded-geometry diagnostic

This scoring replay tests which camera and depth corrections survive the historical hybrid's coordinate voting, strongest-witness deduplication, and 80% adjacency filter. It uses the 108 validation images from six held-out V2 families. The six fixed pilot images are the same two RGB-hash-selected examples per tier used in the original V2 report. Frozen checkpoints, chart geometry and the learned material head are shared across the placement arms. The experiment trains no weights.

## Interventions

| Arm | Source handoff replaced |
| --- | --- |
| Historical source | None. Use the wide RGB rotation, calibrated multiplier depth and learned block-center ray. |
| Recorded camera | Replace the world-to-camera rotation. Keep the source center ray and depth. |
| First-hit depth | Substitute the recorded surface's camera-forward z on source foreground samples with a recorded first hit. Feed that z into the existing center conversion. |
| Camera and first-hit depth | Apply both preceding changes. This still uses the learned center ray and treats surface z as the input center z. |
| Owner-center depth | Set camera-forward z to the owning block's center depth at overlapping samples. Keep the source ray and rotation. |
| Camera and owner-center depth | Use the recorded rotation and owner-center z. Keep the source center ray. |
| Camera and owner-center correspondence | Substitute both recorded center depth and center ray on the source/first-hit overlap. Source-only foreground votes retain their source depth and ray under the recorded rotation. |
| Owner center and recorded foreground | Give the decoder each positive-depth sampled visible owner center and remove source-only foreground. Use the original head's best non-background material ID and its probability at those patches. |

The depth raster stores forward-axis z in blocks at the photographed surface. It differs from Euclidean ray length and from depth at the owning block's center. The stronger center arms look up the first-hit block, add 0.5 on each lattice axis to form its center, then transform that point by the recorded camera. The raster lists only first-hit faces, and an unsampled visible face cannot contribute a patch vote. No intervention supplies block IDs from the reference.

For the six pilot images, replay the full historical extra-face texture policy on the historical source, camera with surface z, exact-center correspondence, and recorded foreground arms. Those four texture rows use the same frozen charts and source normals. World-frame interpretation of the normals in downstream stages follows each arm's rotation. The all-image material scores use the existing learned head at the decoded winning patch. This keeps the broader geometry sweep bounded and isolates geometry from texture ranking.

## Projection and scoring checks

- The label convention uses pixel-edge coordinates, with native pixel centers offset by 0.5. The 4 × 4 vote lattice reads pixel index 2 in each axis, which is at 2.5 within the patch. Check the recorded rotation for orthonormality and reconstruct the stored world-to-pixel matrix from K, the rotation and the eye.
- Reproject the recorded visible face corners. Independently back-project each sampled raster z along its native patch-center ray. The resulting world-space point must lie on the first-hit face's plane. Reproject and invert every eligible sampled owner center to check the block-center handoff. Keep samples with nonpositive owner-center z out of the center substitutions and report them.
- Reproduce the saved parent coordinates, block IDs, and winning image samples. Reproduce the saved filtered roster and winning image samples. Grade the saved texture build again against the same targets and shift. The six-image material replay also checks the regenerated full texture output against the saved one.
- Register each arm's parent by one integer translation maximizing coordinate overlap, with a lexicographic tie-break. Hold that shift through the adjacency filter and texture stage. In the two exact-center arms, also check the translation implied by the actual eye and the winning quantization anchor. The latter test measures agreement in the recorded coordinate system.

One recorded first-hit or owner-center substitution changes what the reconstruction is given. These interventions diagnose the existing decoder and its evidence. They do not establish a deployable screenshot-only result or mathematical ceilings on alternate assemblers.

## Reproduction

Use the experimental worktree and the read-only cached V2 hybrid source artifacts documented in the [hybrid run](../realistic-v2-pilot/HYBRID_RUN.md). The fixed cases run on the CPU. The full replay runs the two frozen neural heads on the archived RTX 4080 configuration with TF32 disabled. Projection, decoding, filtering and grading run on the CPU. The script loads the frozen model settings from the archived hybrid code and verifies the producer manifest, chart and source receipts, and saved build hashes.

~~~powershell
$env:PYTHONPATH = 'src;.'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$torch = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$data = 'C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/realistic-training-pilot-v2/training-data'
$cached = 'C:/code/minecraft/unrenderer/runs/realistic-v2-pilot/20261201/hybrid-v2'
$out = 'C:/code/minecraft/unrenderer/runs/v2-diagnostics/20261202/geometry'
$common = @('--root', $data, '--train', 'datasets/realistic-v2/train.json', '--validation',
    'datasets/realistic-v2/validation.json', '--cache', $cached)
$script = './experiments/v2-geometry-diagnostic/geometry.py'

& $torch $script @common --out "$out/fixed" --scope fixed
& $torch $script @common --out "$out/all-cuda" --scope all --device cuda
& $torch $script @common --out "$out/fixed-texture" --scope fixed --texture
~~~

The initial CPU-only full run stopped after 69 images when the archived CUDA build for spruce-stables-t2-angle-opposite-noon selected a different winning patch. The parent had 1,230 coordinates in both replays and the filtered roster had 984 in both. At local coordinate (-7, 5, 4), the spruce-plank winner shifted from pixel patch (159, 114) in the archive to (159, 113) on CPU. The incomplete run and witness-difference receipt are under the private all/ directory. The completed all-image comparison uses the archived prediction device to preserve strict source parity.

The private directories hold per-frame receipts and decoded parent, filtered and, where enabled, texture builds. The compact receipt records the per-tier, shape, candidate-reach and stage totals. Each oracle row keeps the complete visible reference denominator. The fixed-run directories also contain the exact initial runner bytes used for their recorded script fingerprints.

## Upright alignment sensitivity

The additional scorer uses the saved all-image geometry and both saved RGB controls on the CPU. It adds four possible upright headings to the existing reference alignment and reproduces each translation-only row before reporting the alternate alignment. It performs no inference or decoding and leaves the primary scores intact.

~~~powershell
$rgb = 'C:/code/minecraft/unrenderer/runs/realistic-v2-pilot/20261201/matched-validation-v2'
& $torch ./experiments/v2-geometry-diagnostic/yaw.py --root $data --validation datasets/realistic-v2/validation.json --geometry "$out/all-cuda" --rgb $rgb --out "$out/yaw-with-rgb"
~~~

The [full heading sensitivity result](YAW_FULL.md) reports all three tiers. The private yaw-with-rgb/scores.json receipt retains all four candidate shifts and their scores for each saved build.

The complete-pipeline comparison aligns each emitted build instead of using the hybrid's unfiltered parent. The three saved hybrid material arms share one emitted-roster alignment because their coordinates and winning samples match. The scorer reuses the direct-RGB decoded alignments from the preceding command.

~~~powershell
& $torch ./experiments/v2-geometry-diagnostic/relative_pipeline.py --root $data --validation datasets/realistic-v2/validation.json --hybrid $cached --yaw "$out/yaw-with-rgb" --out "$out/yaw-pipeline"
~~~

See the [complete-pipeline comparison](YAW_PIPELINE.md). For each image, the private yaw-pipeline/scores.json receipt records the shared hybrid rotation and translation under the extra-faces arm's yaw record.
