# All visible face material comparison

## Question and scope

Does using every usable, source-predicted visible face of each fixed candidate block improve material identification, including blocks whose sides have different textures? Can a conditional grayscale rule preserve the earlier gains without the dark-oak and green-terracotta regressions?

This experiment changes material selection only. It does not train weights, move blocks, add blocks, or remove extras. A separate state-consistency diagnostic tests whether a proposed block state predicts compatible textures on the other visible faces; supported geometry and orientation limits must be reported separately. Hidden faces supply no image evidence. Every candidate is considered; usable evidence still depends on the source model and chart coverage.

## What the existing implementation does

`material_multiface.py` enumerates supported signed-face representatives, but `source_face_expansion` uses an alternate only when the original chart is absent. Its separate consensus arm requires agreement on a block ID across axes. The combined-policy experiment reused only the selected alternate, not all available faces on every block.

`evaluation/material_atlas_probe.py::load_atlas` loads each texture's `face_blocks` mapping, so different sprites can support the same block ID. It supplies eight rotation/reflection variants per sprite. It discards model-face direction and joint block-state constraints: matching bark and end grain to a log ID is possible, but matching a physically consistent oriented log is not enforced. This is a limitation of the current experiment, not evidence that those constraints are unhelpful.

## User requirements added before execution

The full atlas, not the learned material vocabulary, is the primary candidate space. People can build with any block. Keep restricted-catalog scores only as matched controls. Report missing catalog entries and unsupported geometry/state cases explicitly; broad texture naming does not establish correct stair/door/slab geometry.

A high-confidence face should propose block IDs and possible orientations; those hypotheses predict the other visible faces. Other faces can confirm or reject a proposal. Do not hard-lock a single face winner. Distinguish block-ID confidence from orientation evidence and retain unresolved alternatives. This is a separate comparison from independently pooling face votes.

## Predetermined comparisons

- Reproduce the saved additional-faces-only policy as the named baseline and the previous combined policy as a reference.
- Aggregate available face evidence by block ID for all candidates, allowing each face to match a different sprite belonging to that ID.
- Compare bounded image-only grayscale conditions: contrast relative to brightness; independent face corroboration; grayscale pattern candidates disambiguated by color.
- Keep original registration, block roster, coordinates and scoring policy fixed. Labels are used only after source prediction for evaluation.
- Report the original 36-view product panel, discovery and confirmation panels separately, with alternate-angle and alternate-lighting checks. Do not pool overlapping panels. These are reused development panels, not a new untouched test set.

## Decision criteria

A material candidate should improve photographed exact-position-plus-ID counts on confirmation, with regressions explicitly shown on the fit-disjoint product and lighting slices. A pooled improvement alone does not establish broad transfer. Report exact gains and losses, coverage, and dark-oak/green-terracotta outcomes. Any apparent face benefit must be interpreted alongside whether source-assigned faces actually belong to the proposed block; only the scorer may check this against labels.

No production default changes are authorized as part of this comparison. The final recommendation must distinguish adopting a candidate for the next experiment from changing a runtime default.

## Limits of state verification

The optional coherent-state arm checks whether visible face textures can coexist on one valid model layout relative to the recovered grid. The parser conservatively supports complete, untinted, single-cube models. It retains six-sprite layouts, not named blockstate properties. Common yaw alternatives are optimized separately per block, and texture rotations/reflections are independently marginalized per face. This does not measure absolute cardinal orientation, exact state recovery, shared build bearing, or correct UV mounting. Non-cube IDs remain available in the broad texture catalog but lack this cube-layout constraint.

## Results

**Measured:** all five source passes completed on CUDA with saved weights and fixed placements. The source passes took approximately 68.4 seconds of wall time in total; CPU grading took approximately 5.2 seconds. These are timed command stages, not measured GPU-active minutes, and do not include implementation work. No training occurred. [Research issue](https://github.com/jeremyepling/unrenderer/issues/2).

Counts below are exact IDs on the original-patch photographed, correctly positioned blocks. This denominator is narrower than all visible blocks. Panels are reported separately because they are not independent and have been reused for development.

| Policy | Product 36 / 1,408 | Discovery 16 / 816 | Confirmation 16 / 513 | Angle 8 / 198 | Lighting 8 / 354 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior additional faces, restricted catalog | 800 | 224 | 172 | 105 | 152 |
| Prior combined grayscale rule, restricted catalog | 815 | 280 | 215 | 105 | 147 |
| New all-face scoring, restricted catalog | 810 | 248 | 170 | 113 | 149 |
| Broad atlas, one geometry-ranked face | 245 | 87 | 90 | 44 | 59 |
| Broad atlas, all usable faces | 245 | 87 | 90 | 45 | 59 |
| Broad atlas, joint model-layout check | 245 | 87 | 90 | 45 | 59 |
| Broad atlas, trusted-anchor verification | 245 | 87 | 90 | 45 | 59 |
| Broad atlas, brightness-relative grayscale rule | 238 | 91 | 92 | 43 | 51 |
| Broad atlas, cross-face grayscale corroboration | 245 | 87 | 90 | 45 | 59 |
| Broad atlas, grayscale candidates then color | 255 | 109 | 134 | 45 | 55 |

The direct all-face comparison is **open one versus open all**: ties on four panels and one additional photographed exact ID on angle. Restricted all-face scoring changes crop selection and scoring relative to the old expansion, so its gains are not a clean measure of multi-face aggregation alone. The conditional grayscale arms were tested within the new broad-catalog pipeline, not as exact replacements for the prior restricted combined rule.

On product, all policies retain 18,311 outputs, 5,847 correct coordinates of 10,087 visible blocks, 4,240 missing and 12,464 extras. All panels retain the original coordinates, evidence anchors and frozen registration. Material-only matching does not resolve these geometric errors.

### What limits the conclusion

- **Face ownership:** product has 9,527 candidates with no usable chart crop, 8,615 with one, 168 with two and one with three. Only one candidate has two distinct face anchors independently verified to belong to its registered block. Confirmation has seven. A source-assigned crop can belong to a neighboring block; collecting more such crops is not automatically stronger evidence. Ground-truth ownership is used only for this diagnosis.
- **Broad-catalog ambiguity:** the atlas maps 1,191 IDs, including shape variants and IDs sharing sprites. Product broad-all rises from 245 exact to 300 under the existing verified wax-equivalence check; that check does not cover every indistinguishable ID. Infested stone bricks versus ordinary stone bricks and full block versus stair/slab candidates require separate interpretation. Do not claim every broad-catalog loss is an alias without checking it.
- **Useful broader coverage:** discovery has 30 photographed Oak Logs. The restricted vocabulary cannot name any; ordinary open matching names two and pattern-then-color names four. There are no owner-verified two-face Oak Logs in that slice.
- **State evidence:** coherent-layout parsing covers 373 IDs; 818 retain independent face matching. Synthetic bark/end-grain and impossible perpendicular-end controls passed. No panel contains a block with two owner-verified faces and different fitted coherent sprites, so this run cannot establish the different-side hypothesis on real screenshots.
- **Anchor confidence:** the verification arm starts with the geometry-ranked first crop and then tests sprite confidence. It does not choose the most materially confident crop among all faces. That part of Jeremy's proposal remains incompletely tested.
- **No decorative screenshot test:** reference blocks in these five panels classify as full cubes in the separate model inventory. The inventory and shape diagnostics are separate evidence.

### Decision

Keep the broad atlas as the candidate space required by product scope, but **do not replace the current exported material choice with this broad top-one matcher**. It has not earned that promotion. Retain same-catalog one-face and all-face controls and the restricted historical controls for measurement. Pattern-then-color is a candidate cue: it improves broad confirmation from 90 to 134 but loses under lighting, 59 to 55. The relative grayscale and corroboration tests did not establish a reliable general replacement.

Next, measure reliable face-to-block assignment and shape compatibility before judging whether multi-face reasoning works. A label-assisted face-ownership/shape substitution is a diagnostic ceiling only; any promising result must be followed by source-only detection on independent examples. No production prediction code or default changed.

### Reproduction and receipts

New scripts are `material_all_visible_faces.py` and `material_face_bank.py`. [Compact execution evidence](material-all-visible-faces-results.json) records commands, panel hashes, code hashes, device, timings and summaries. Raw outputs are under `C:/code/minecraft/unrenderer/runs/all-visible-face-material/{product,discovery,confirmation,angle,lighting}`. Source predictions are frozen before label-side grading. Earlier baseline receipts are unchanged. See the [non-full-block inventory and seven synthetic shape checks](material-shape-inventory.md).


## Independent review

GPT-6.2 Sol Medium independently checked the receipts and code, and GPT-6.2 Astra Medium reviewed the results as an outside OCR/computer-vision scientist. Astra's initial recommendation was to prioritize evidence ownership and a matched source-only decorative shape comparison. Its conclusion was unchanged after the shape inventory arrived.

The outside review judged confidence high in the fixed development counts, low in claims about the general utility of complementary faces or coherent states. The current run fairly tests the implemented extractor and ranker, but hardly tests truly complementary side textures: only 12 placements across the five panels have two verified face anchors, and none select different sprites. These panels are not independent and the count is not 12 independent experimental replications. Anchor ownership does not establish whole-crop purity or correct signed direction.

It recommended: (1) available-to-selected-to-owned multi-face recall and crop purity, with oracle crops separated from source inference; (2) hard versus soft shape routing on matched decorative source frames while retaining mixed/unknown hypotheses; (3) a frozen policy on untouched development families/lighting. It also requested separating exact score ties, correct-ID-in-tie, wrong sprites, fallback cases and newly covered IDs before explaining the broad-catalog loss as shape ambiguity.

**Effect on recommendation:** no production promotion. The review reinforces retaining broad candidates while fixing and measuring evidence assignment, and adds tie accounting and crop-pixel purity as necessary diagnostics. The outside review did not recommend reverting product scope to 57 IDs.
