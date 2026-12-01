# Overlap and scored crop pixels

The review site now separates **overlapping block / overhang** from **bad crop — cannot judge**. Both may be selected alongside a material response. The optional flags preserve existing answers. This is a review-interface change, not an automatic occlusion detector.

Two more saved crop panels were matched to their source artifacts and evaluated against native first-hit labels. These are targeted development examples, not an independent prevalence estimate. No crop, material prediction, placement, or model weight changed.

| Case | Nominal face area ratio | Visible face coverage | Retained samples on target face | Samples not on target block | Excluded samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open Belfry 01, cyan terracotta | 101.2% | 2,421 / 2,456 (98.6%) | 125 / 127 | 2 | 17 / 144 |
| Staggered Windows 03, copper | 99.9% | 2,577 / 2,590 (99.5%) | 120 / 120 | 0 | 24 / 144 |

Their reference projections have one and two occluded corners respectively. The fitted quad is nevertheless close to the nominal face boundary (normalized corner RMS 0.016 and 0.005). An occluding object in the crop does not necessarily mean that its pixels entered the matcher: masked samples are excluded from scoring, although the preview can still show the overlap or display padding. Conversely, the two retained Belfry samples outside the target block demonstrate that masking is not perfect. These measurements neither invalidate a human observation of overlap nor prove the remaining evidence sufficient to identify the material.

The requested Recessed Loggia 13 panel is not in this archived run's example manifest. It remains unmeasured here; another crop was not substituted.

## Reproduce

Run from this checkout with NumPy and Pillow installed. The wrapper calls the unchanged original crop audit and checks sample accounting, source hashes, and the development split. The JSON contains no raw review responses.

```powershell
$env:PYTHONPATH='.;src'
python experiments/review/crop-audit/overlap_audit.py --dataset <dataset-root> --run <product-pattern-and-openings-36/material> --panel <product-camera-texture-36/panel.json> --out <results.json>
```

[Results and hashes](OVERLAP_RESULTS.json) · [Original metric definitions](README.md) · [Review form](https://unrenderer-training-review.vercel.app/review/?round=texture-ruler-and-openings)

Decision: adopt the review options and retain separate extent, ownership, occlusion, and recognizability judgments. No crop correction or reconstruction change is adopted from this audit.
