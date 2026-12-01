# Mixed decorative shape routing

This experiment keeps one source-predicted placement roster per RGB frame and compares three material choices. Every arm starts with the same 1,191 Java 26.3 atlas IDs and the same texture costs. The hard gate can temporarily exclude IDs whose resolved model envelope is exclusively opposite the image cue. The soft arm adds a cost to those IDs. Mixed and unresolved IDs retain the same scores and eligibility throughout. Exact block states are unevaluated. Decorative use can overlap with any geometry.

The geometry baseline reuses the frozen camera-relative checkpoint, calibrated RGB inverse depth and 80% adjacency budget. It projects a unit cube around each predicted position. Camera-facing faces supply rectified texture samples where the frozen source patch votes support the candidate. With no usable projected face, every arm receives the same unrectified RGB crop from the winning patch. This projective-crop baseline differs from the earlier archived-chart all-face comparison.

The diagnostic cue looks for foreground occupancy inside a half-face or central strip and high-confidence image background outside it. A missing vote, another candidate's evidence, or a clipped face cannot establish a silhouette gap. Two perpendicular filled faces supply a cube-compatible cue. This cue can still occur on partial shapes. A single apparently full face stays ambiguous. The source code fixes confidence, scale, support and routing thresholds before grading either complete panel. Weak evidence and conflicts retain the unrestricted ranking. This test examines full and partial compatibility. The silhouette rule does not distinguish exact stair, fence, slab or door states.

Each face has a 12 × 12 sample grid, a minimum projected side of 16 pixels and at least 24 candidate-supported samples for material matching. Diagnostic shapes use foreground probability of at least 0.80 and background probability of at least 0.95 from the frozen native reader, with at least six distinct supporting patches. A partial template allows at most 10% contradictory support in either region. The full cue allows at most 3% background on each supporting face. The hard gate activates at strength 0.80. The soft arm activates at 0.65 and penalizes the opposite resolved geometry by 0.25 × strength × the gap from the best material cost to the 12th cost, floored at 0.000001. Scores within 0.000001 of the minimum count as tied.

Grading applies one coordinate-overlap translation to all arms, then counts exact positions, exact IDs and exact IDs backed by the original photographed owner, by first-hit truth geometry. It separately verifies which projected material crops have at least half their unique sampled patches on that photographed block. An extra is categorized from the predicted ID's atlas model envelope and its ID family where applicable. A mixed or unresolved extra remains mixed or unresolved. Labels are read only in the grading command.

## Reproduce

Run from this checkout with the existing Torch environment. Use a fresh private output directory. Run development first and preserve its source receipt, script hashes and settings before grading secondary. Secondary uses previously cached RGB inverse depth. No archived builder, model fit or Minecraft client is needed.

```powershell
$base = 'C:/code/minecraft'
$torch = "$base/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe"
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$camera = "$base/unrenderer-worktrees/camera-relative/runs/camera-pilot"
$atlas = "$base/workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas"
$client = "$env:USERPROFILE/.gradle/caches/neoformruntime/artifacts/minecraft_26.3_client.jar"
$out = "$base/unrenderer/runs/decorative-shape-routing"
$scripts = 'experiments/decorative-shape-routing'
$env:PYTHONPATH = '.;src'
$env:OPENBLAS_NUM_THREADS = '1'
$sourceArgs = @('--root', $root, '--camera-run', $camera, '--atlas', $atlas, '--client', $client, '--device', 'cuda')

& $torch -m unittest discover -s $scripts -v
& $torch "$scripts/shape_source.py" @sourceArgs --role development --out "$out/development"
& $torch "$scripts/shape_grade.py" --root $root --source "$out/development" --out "$out/development-score.json"
# Preserve the development rule and source hashes before the secondary replay.
& $torch "$scripts/shape_source.py" @sourceArgs --role secondary --out "$out/secondary"
& $torch "$scripts/shape_grade.py" --root $root --source "$out/secondary" --out "$out/secondary-score.json"
```

For a one-frame smoke, use a fresh output path and pass `--prefix 1` to source and `--smoke` to grade. Bulk outputs include a per-panel source receipt, per-frame gzip JSON lines, and one grouped grading receipt. Source receipts include the matched manifest and per-frame screenshot and cached-inference hashes. The evaluator uses the exact frame receipts to verify the label payloads.
