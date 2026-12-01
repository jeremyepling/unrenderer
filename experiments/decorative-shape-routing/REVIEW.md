# Independent review of mixed decorative shape routing

**Decision.** Reject the current projected-crop and shape-routing recipe as an experiment or production default. Both gates left exact-ID accuracy unchanged across two separate development panels, and the hard gate excluded true IDs on each. The shape hypothesis remains open because few correct placements had owner-verified crops or usable shape cues. The next comparison should first verify projected crop ownership, signed face and texture alignment, then compare material choices on those same fixed placements. No weights or production defaults changed.

## Matched replay

The unrestricted policy ranked materials from RGB with the broad 1,191-ID atlas. The hard policy excluded IDs whose resolved shape was incompatible with a strong image cue. The soft policy penalized those IDs. All three policies used the same fixed placements, RGB evidence and material costs. Mixed and unresolved IDs remained eligible and unpenalized. The projective-crop baseline used a different source path from the earlier archived-chart trial. The frozen camera-relative model supplied the block grid and predicted RGB depths. The frozen native reader supplied background and foreground confidence. Its class zero is trained on patches without a first-hit block owner. Confidence in that class is the model's estimate of background.

The source commands read RGB, cached RGB-derived depth, checkpoints and the static shape inventory. Reference data supplied the integer coordinate-overlap registration, ownership and truth IDs during grading. Each frame used one coordinate-only registration for all arms. Development has 16 views in eight families. Secondary has 16 views in eight different families. No sealed examples were used. [Runbook and fixed thresholds](RUN.md)

| Panel | Visible | Fixed outputs | Correct positions | Extras | Photographed correct positions | Photographed exact IDs, unrestricted / hard / soft | Exact IDs at correct positions, unrestricted / hard / soft |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 4,565 | 9,059 | 1,957 | 7,102 | 163 | 0 / 0 / 0 | 58 / 58 / 58 |
| Secondary | 5,498 | 8,498 | 1,963 | 6,535 | 298 | 6 / 6 / 6 | 22 / 22 / 22 |

Position-plus-ID F1 was 0.851% in development and 0.314% in secondary for every arm. A photographed correct position requires the original winning patch's first-hit owner to be the block at that registered coordinate.

The groups below use the producer's first-hit geometry categories. The geometry categories describe block shape. Decorative use can overlap with any geometry in the scene and has no separate role label in this grading receipt. State properties such as stair facing and slab half were outside the score. Every hard and soft comparison had zero exact-ID gains and zero losses in every row, including the photographed subset.

| Reference geometry | Development visible / correct position / photographed correct position / exact ID | Secondary visible / correct position / photographed correct position / exact ID |
| --- | ---: | ---: |
| Full cube | 3,761 / 1,662 / 145 / 58 | 4,571 / 1,658 / 256 / 22 |
| Slab | 528 / 198 / 14 / 0 | 612 / 210 / 24 / 0 |
| Stairs | 175 / 67 / 4 / 0 | 207 / 63 / 15 / 0 |
| Trapdoor | 65 / 23 / 0 / 0 | 76 / 20 / 3 / 0 |
| Door | 4 / 0 / 0 / 0 | 6 / 4 / 0 / 0 |
| Fence | 29 / 6 / 0 / 0 | 23 / 8 / 0 / 0 |
| Fence gate | 3 / 1 / 0 / 0 | 3 / 0 / 0 / 0 |
| Pane | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

All photographed exact IDs were full cubes. The extra count stayed fixed by construction. Hard and soft routing changed the assigned geometry of a small number of those extras.

## Evidence and exclusions

| Panel | Correct positions with a verified projected crop | Full or partial cues on all outputs | Cues on extras | Cues at a correct position with any verified crop | Hard activations at correct positions | Opposite truth geometry | True IDs excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 124 / 1,957 | 115 | 100 | 1 | 2 | 1 | 1 |
| Secondary | 170 / 1,963 | 120 | 85 | 3 | 16 | 13 | 11 |

A verified crop has at least half of its unique sampled support patches on the registered block. The verified-crop intersection establishes that at least one crop on the candidate has this support. The score does not verify that the triggering crop passed that check, that its samples belong to the proposed signed side, or that its texture grid is aligned. A shape cue on an extra has no correctly placed block to support it under the fixed registration.

The excluded true IDs were full cubes already missed by the unrestricted matcher. Secondary also had two hard exclusions of the true shape class for slabs whose mixed ID remained eligible. No hard gate activated on a photographed correct position in either panel. These sparse activations limit conclusions about the silhouette rule's potential. The earlier reference-assisted cube replay on all-full panels remains a conditional diagnostic and did not demonstrate that a source cue would route these mixed scenes safely. [Earlier cube diagnostic](../product-pattern-and-openings/material-shape-inventory.md)

## Material control on the same roster

The independently counted results below read the source roster's original learned ID and unrestricted atlas winner at identical registered coordinates. Every winning-patch owner agreed with the reference ID at that coordinate. Prediction and reference IDs used the same namespace. Label downsampling matched native training patch centers on all 32 images. Pre-budget output counts of 11,316 and 10,615 matched the prior global-affine receipts on the same two manifests. The existing coordinate inversion and its synthetic scale check are consistent with the projected camera convention. The low observed crop ownership still leaves real projection and face assignment errors unresolved.

| Panel and evidence | Positions | Original learned exact ID | Unrestricted atlas exact ID | Truth in atlas top set | Atlas winner with same catalog sprite set |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development, correct coordinate | 1,957 | 324 | 58 | 64 | 64 |
| Development, original photographed patch | 163 | 28 | 0 | 2 | 2 |
| Development, verified projected crop | 124 | 28 | 0 | 0 | 0 |
| Secondary, correct coordinate | 1,963 | 295 | 22 | 26 | 26 |
| Secondary, original photographed patch | 298 | 56 | 6 | 6 | 6 |
| Secondary, verified projected crop | 170 | 33 | 4 | 4 | 4 |

The atlas top set includes the winner and any tied IDs within the scoring tolerance. Full ranked lists were not saved. The catalog sprite-set check compares all mapped sprites for each ID. It does not inspect state or prove visual equivalence in the photographed view.

The shared atlas matcher computes weighted texture errors over each candidate sprite's alpha support and adds a transparency penalty. That gives sparse and opaque candidates different comparison support. Saved cases include tuff bricks ranked as beetroots and deepslate tiles ranked as a cauldron, including crops whose support patches all belong to the true block. The four beetroot sprites cover 5.9% to 45.3% of their texels, whereas the tuff brick and deepslate tile sprites are opaque. Sparse-alpha scoring is a code-supported confound. The saved output identifies the winning block ID but lacks its chosen sprite and cost components, so the incidence or causal contribution of sparse alpha is unmeasured. Incorrect UV alignment, lighting, mixed crop pixels and fallback sampling also remain possible contributors. [Saved audit metrics and cases](REVIEW.json)

## Reproduce the audit

From the checkout, use the paths and Torch Python environment defined in the [runbook](RUN.md). The audit reads saved predictions and grades only.

```powershell
& $torch "$scripts/review_audit.py" --root $root --run $out --atlas $atlas --out "$scripts/REVIEW.json"
```
