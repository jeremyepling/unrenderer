# Held-out patch silhouette test

Keep affine depth. The silhouette selector lost correctly placed and named photographed owners on both development folds. It selected the largest positive offset, +5.78 blocks, on 22 of 32 frames. At equal output count and ordinary whole-build registration, only two of eight families improved on each fold.

| Fold and method | Correct positions | Missing | Extras | Photographed owner | Photographed owner and ID |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary affine | 1,827 | 2,738 | 6,300 | 221 | 31 |
| Primary silhouette | 1,513 | 3,052 | 6,614 | 85 | 14 |
| Primary reference chooser, per-image extras capped at affine | 1,995 | 2,570 | 6,132 | 365 | 115 |
| Secondary affine | 1,863 | 3,635 | 5,948 | 232 | 46 |
| Secondary silhouette | 1,659 | 3,839 | 6,152 | 189 | 34 |
| Secondary reference chooser, per-image extras capped at affine | 2,041 | 3,457 | 5,770 | 433 | 122 |

For each of the 13 fixed offsets, the selector built full unit cubes from one half of a native checkerboard using that half's strongest patch as the anchor. It projected the cube union into the other half, scored foreground recall and background recall equally in a fixed two-patch boundary band, then exchanged halves and averaged. The foreground and center rays share RGB model context. Cubes approximate decorative geometry. Source scoring took 31.3 seconds on CPU. Each frame and every candidate key and applied offset matched the separate oracle grading receipt. [Source scores](silhouette-source.json) · [Paired outcomes and family breakdown](silhouette-grade.json)

Among nonzero candidates, the silhouette score distinguished exact photographed-ID gains over affine with mean within-image AUC 0.548 on each fold (12 and 11 eligible frames). Requiring an exact-ID gain with no additional extras lowered AUC to 0.418 and 0.463 (11 and nine frames). At the fixed affine registration and equal count, the selector retained 12 and three exact photographed IDs. Unfiltered ordinary outputs retained 21 and 44 against 35 and 52 for affine, while adding 3,063 and 2,471 extras. These results reject the fixed selector on these reused folds.

## Reproduce

From the checkout, use the project Python environment with `PYTHONPATH=src;.` and fresh output paths.

```powershell
python -m evaluation.depth_offset_silhouette --self-test
python -m evaluation.depth_offset_silhouette --root D:/MinecraftDatasets/visible-block-training-v1 --camera-run ../camera-relative/runs/camera-pilot --out runs/image-depth-calibration/silhouette-source.json
python -m evaluation.depth_offset_silhouette_grade --source runs/image-depth-calibration/silhouette-source.json --oracle runs/depth-offset-headroom/full.json --out runs/image-depth-calibration/silhouette-grade.json
```
