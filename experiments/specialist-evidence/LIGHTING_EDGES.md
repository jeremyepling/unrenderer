# RGB edge contrast across matched lighting

Keep RGB contrast as a candidate cue. In these mild lighting changes, a stable contrast sign did not distinguish a depth step from flat texture or a material transition. This test measured edge evidence only. It did not estimate which plane was nearer, infer scale, or place blocks. [Compact receipt](lighting-edges.json) · [Builder feedback that motivated the check](review/R01-feedback.md)

We compared 30 noon and afternoon screenshot pairs from 15 historical development families. The entire motivating screen-wall family was held out of this diagnostic. Every retained pair has the same camera, raster hash, and parsed visible geometry and world readback. Secondary readback JSON differs in object-key order, with identical parsed values. Both files of every pair were independently hash-checked. The reported visible RGB change ranges from 1.64 to 4.50 levels on the 8-bit scale. The panel does not provide a substantial change in shadow shape.

Each measure compares two horizontal or vertical RGB samples four pixels apart in a fixed image-axis order. Labels enter afterward to distinguish first-visible full-cube samples on same-facing physical depth steps, coplanar samples from different owners, and samples within one face. Different planes can occlude one another. The depth-step sample definition allows those cases. We cap each class at 4,096 deterministic samples per frame. Nearby samples are correlated, so the family count is more informative than a pixel-level significance test.

| Reference class | Sampled pairs | Median absolute noon / afternoon luma | Noon contrast ≥5 retaining strength and sign | Sign flips with contrast ≥5 in both views |
| --- | ---: | ---: | ---: | ---: |
| Same-facing depth step | 6,022 | 25.79 / 24.74 | 5,372 / 5,448 (98.6%) | 0 / 5,372 |
| Coplanar, different owners | 89,438 | 4.89 / 4.57 | 43,579 / 44,430 (98.1%) | 0 / 43,579 |
| Within one visible face | 122,880 | 2.43 / 2.22 | 42,386 / 43,892 (96.6%) | 0 / 42,386 |

Contrast magnitude distinguishes steps from coplanar owners with pooled AUC 0.794 at noon and 0.795 in afternoon. The noon AUC is 0.861 on primary and 0.735 on secondary. It exceeds 0.5 in 13 of 15 families, with a family median of 0.699. The two-view minimum contrast with matching sign yields AUC 0.793. Strong RGB contrast direction has median cross-light cosine above 0.999 in every headline class. None of the physical steps at fixed 2, 5 or 10 luma thresholds reverse polarity while remaining strong in both views. Coplanar and within-face edges also persist, so stable sign by itself offers no separation on this panel.

When both samples have the same block ID, step versus coplanar noon AUC is 0.802. With different IDs on both sides, it falls to 0.649. A narrower same-ID slice requiring one block of plane separation and one tangential block step yields 0.768 across 344 samples in six views. Stable contrast offers a way to propose an edge, and visible contact or geometric agreement remains necessary to decide whether that edge connects or separates planes. The effect of large moving cast shadows remains unmeasured.

The CPU diagnostic took 6.5 seconds. It used no fit, predictor change, game launch or sealed input.

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
& $torch -m evaluation.specialist_lighting_edges --root D:/MinecraftDatasets/visible-block-training-v1 --out runs/lighting-edge-stability-replay/summary.json
```
