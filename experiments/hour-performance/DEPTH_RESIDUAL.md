# Per-image and spatial depth corrections

A single depth offset per image accounts for nearly all the V2 residual's median depth improvement on the secondary fold. The offset preserved the affine baseline's local order in both folds. Keep affine as the placement comparator. The median correction lost photographed positions on the primary fold and lost them on both folds under shared alignment.

Reuse the [frozen V2 head and projections](DEPTH_FEATURES.md). For each image, take the median of its residual predictions over valid predicted foreground. The median arm adds that scalar to affine depth at every valid patch. The spatial arm subtracts the same median from the predicted residual before adding it to affine depth. Both use the existing positive depth clamp. The full-residual replay reproduced all 32 original build fingerprints. The experiment used zero optimizer updates and ran in 64 seconds on one CPU thread.

| Fold and arm | Median error, blocks | Near-pair order | Ordinary placement / typed F1 | Ordinary own / own + ID | Ordinary extras |
|---|---:|---:|---:|---:|---:|
| Primary · Affine | 2.712 | 73.28% | 26.56% / 3.87% | 257 / 35 | 9,207 |
| Primary · Full residual | 2.469 | 68.21% | 27.32% / 4.69% | 292 / 56 | 11,156 |
| Primary · Median | 2.598 | 73.28% | 27.37% / 4.43% | 232 / 56 | 9,191 |
| Primary · Spatial | 2.738 | 68.21% | 26.83% / 4.53% | 290 / 64 | 11,187 |
| Secondary · Affine | 3.558 | 70.07% | 26.82% / 4.32% | 264 / 52 | 8,454 |
| Secondary · Full residual | 2.304 | 64.12% | 27.66% / 2.86% | 349 / 55 | 11,217 |
| Secondary · Median | 2.318 | 70.07% | 27.18% / 4.52% | 296 / 54 | 8,777 |
| Secondary · Spatial | 3.770 | 64.12% | 26.51% / 2.51% | 299 / 41 | 10,887 |

| Fold and arm | Equal-output own / own + ID | Extras | Equal-output own / own + ID, affine shift | Extras |
|---|---:|---:|---:|---:|
| Primary · Affine | 229 / 32 | 6,965 | 229 / 32 | 6,965 |
| Primary · Full residual | 234 / 44 | 6,917 | 130 / 23 | 7,388 |
| Primary · Median | 215 / 54 | 6,899 | 211 / 41 | 7,189 |
| Primary · Spatial | 216 / 51 | 6,995 | 112 / 19 | 7,474 |
| Secondary · Affine | 234 / 47 | 7,124 | 234 / 47 | 7,124 |
| Secondary · Full residual | 256 / 44 | 7,089 | 118 / 23 | 7,715 |
| Secondary · Median | 265 / 51 | 7,057 | 159 / 29 | 7,425 |
| Secondary · Spatial | 231 / 33 | 7,246 | 124 / 15 | 7,566 |

The equal-output budget includes camera depth and all four arms above. With each arm's own shift, the median correction gains 22 and four exact photographed IDs. Holding the affine shift gives gains of nine on primary and losses of 18 on secondary. Both folds have more extras at that shared shift. The spatial correction alone worsens median depth and near-pair order on both folds. [Score and replay receipt](depth-residual.json)

## Reproduce

Use the saved feature cache and fitted head from the [spatial feature commands](DEPTH_FEATURES.md#reproduce), then run the inference-only decomposition.

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
& $torch -m evaluation.frozen_depth_residual_decomposition --root $data --primary $primary --secondary $secondary --features "$out/features" --camera-run $prior --probe-run "$out/probe" --out "$out/decomposition"
```
