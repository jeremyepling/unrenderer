# Source-only mixed-shape results

**Decision: do not adopt this crop-and-rank recipe or either shape gate.** The experiment completed, but the unrestricted atlas baseline already performed poorly, and neither gate improved it. This does not reject shape-guided matching as a research direction.

No weights were trained. The three arms share frozen placements, camera/depth inputs, projected crops, atlas costs and per-frame registration. This is a new projective-crop baseline, not the previous chart-based matcher; its counts are not a same-input trend against the earlier 36 screenshots. [Protocol](RUN.md) · [Execution receipts](RESULTS.json) · [Independent audit](REVIEW.md) · [Issue 2](https://github.com/jeremyepling/unrenderer/issues/2).

## Matched panel results

| Panel | Visible | Correct positions | Photographed correct positions | Extras | Photographed exact IDs: unrestricted / hard / soft |
| --- | ---: | ---: | ---: | ---: | ---: |
| development, 16 | 4565 | 1957 | 163 | 7102 | 0 / 0 / 0 |
| secondary, 16 | 5498 | 1963 | 298 | 6535 | 6 / 6 / 6 |

The independent saved-output audit also compares the original learned material winner on these exact placements: 28 versus 0 photographed exact IDs in development, and 56 versus 6 in secondary (learned versus projected-crop atlas). This is a strong reason to withhold the replacement, not a claim that the learned pipeline is good enough.

## By reference geometry

All three tested arms have identical hit totals in every category. Decorative use overlaps geometry; it is not a separate mutually exclusive category. State properties are not scored here.

| Panel / geometry | Visible | Correct positions | Photographed correct positions | Correct coordinate+ID | Photographed coordinate+ID |
| --- | ---: | ---: | ---: | ---: | ---: |
| development / full_cube | 3761 | 1662 | 145 | 58 | 0 |
| development / stairs | 175 | 67 | 4 | 0 | 0 |
| development / slab | 528 | 198 | 14 | 0 | 0 |
| development / trapdoor | 65 | 23 | 0 | 0 | 0 |
| development / door | 4 | 0 | 0 | 0 | 0 |
| development / fence | 29 | 6 | 0 | 0 | 0 |
| development / fence_gate | 3 | 1 | 0 | 0 | 0 |
| secondary / full_cube | 4571 | 1658 | 256 | 22 | 6 |
| secondary / slab | 612 | 210 | 24 | 0 | 0 |
| secondary / stairs | 207 | 63 | 15 | 0 | 0 |
| secondary / trapdoor | 76 | 20 | 3 | 0 | 0 |
| secondary / door | 6 | 4 | 0 | 0 | 0 |
| secondary / fence | 23 | 8 | 0 | 0 | 0 |
| secondary / fence_gate | 3 | 0 | 0 | 0 | 0 |

No reference panes or unresolved shapes occur in these panels. Small door and gate counts cannot support broad conclusions. Extras are partitioned by predicted geometry in RESULTS.json, since an extra has no corresponding reference block. Gate changes only relabel extras; they do not remove them.

## What this teaches us

- Source crops with majority first-hit support at a correct coordinate were available for only 124/1,957 development and 170/1,963 secondary positions. Even that test establishes ownership, not correct whole-face extent, scale or UV alignment.
- The hard gate excluded 12 true IDs across the panels (1 development, 11 secondary), all already missed by unrestricted ranking. Equal final hit totals therefore do not establish a safe gate.
- The independent review verified matching ID namespaces, ownership sampling and preserved learned predictions. Broad ranking often selects partial/transparent-sprite candidates. Sparse-alpha scoring is a code-supported confound, but its share of the failure has not been causally measured.
- The source cue was uninformative on almost every photographed correct position. Its negative result does not measure the potential of a reliable silhouette detector supplied with correct crops.

## Next decision

Validate crop extent, scale/UV and alpha/foreground explanation on a small matched corpus before tuning the gate. Keep the learned and old material controls on the identical roster. Then rerun the three routing options with full-cube regressions, partial-class gains and correct-ID exclusions visible. The earlier reference-assisted full-cube filter remains a conditional diagnostic; no production inference or checkpoint changed.
