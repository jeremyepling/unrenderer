# Crop footprint audit

Three panels in [Texture, rulers, and openings](https://unrenderer-training-review.vercel.app/review/?round=texture-ruler-and-openings) show the actual source-chart footprint and the straightened samples. This audit compares those saved chart cells against recorded face projections and native first-hit ownership. It covers three development frames, with no training, new predictions, or estimate of the overall failure rate.

| Panel | Source area / nominal face area | Photographed face pixels inside quad | Retained samples on exact face | Normalized corner error |
| --- | ---: | ---: | ---: | ---: |
| Open Belfry 03, cherry | 5.2% | 197/3,803 (5.2%) | 144/144 | 0.643 |
| Cross Gable, weathered cut copper | 18.9% | 160/334 (47.9%) | 107/125 | 0.587 |
| Hip Roof 03, dark oak | 100.5% | 2,537/2,668 (95.1%) | 127/127 | 0.038 |

The cherry face had four visible corners. Sampling a small interior region yielded perfect ownership while skipping nearly all of the face. Two of the cut copper face's corners were occluded. Its chart missed over half of the target pixels the camera could see and included 18 samples from other faces. The dark oak chart fits closely. Its preview shows 17 masked samples as gray. Those values are for display and are excluded by the matcher. The retained sample centers span V 0.149–0.999 in the true face coordinates.

## Definitions

- Nominal area is the polygon area in native screenshot coordinates of the recorded projected face, including hidden regions. The area ratio divides source-quad area by this nominal area, so it can exceed 100%.
- Visible coverage counts native first-hit pixels of the exact face whose centers fall inside the source quad. Its denominator is all first-hit pixels of that face, independent of which chart samples were retained.
- Sample ownership checks each of the retained positions against the native first-hit map. The exact-face count uses the face selected by the recorded 360 × 225 winner anchor. The exact-block count also accepts other faces on the same voxel.
- The reference face corners map to `(0,0), (1,0), (1,1), (0,1)` in recorded order by homography. This expresses location within the face independent of atlas orientation. Kept integer sample positions use pixel centers at `(x+0.5, y+0.5)`. Corner RMS uses the best cyclic or reversed corner order and divides by the reference face's mean projected side length.
- The reference corners and owner map are used only for evaluation. The saved producer created its chart and sample coordinates from source inputs.

## Reproduce

Use the archived `product-pattern-and-openings-36/material` run and `product-camera-texture-36/panel.json` with the development capture root `visible-block-training-v1`. Run from the repository root with NumPy and Pillow installed. The script verifies the saved chart inputs against the source receipt and emits the same JSON as [RESULTS.json](RESULTS.json).

```powershell
$env:PYTHONPATH = '.'
python experiments/review/crop-audit/audit.py --dataset <dataset-root> --run <material-run> --panel <geometry-panel-json>
```

The review revision, manifest, panel, rank archives, source samples and reference hashes are recorded in the result. A subsequent comparison should preserve positions and rankers, measure crop extent and exact-face ownership together, then replay independent cases before changing the material policy.
