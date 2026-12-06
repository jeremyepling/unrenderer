# unrenderer project plan

Recover the visible blocks in one Minecraft screenshot, in their correct positions relative to one another. A world translation is arbitrary. A porch shifted relative to its house is an error. Occluded volume stays unknown. The capture owner's other views, camera records and world truth supply supervision or scoring only.

Jeremy's latest instruction supersedes the earlier rotation allowance: primary product scores preserve orientation and allow only the documented integer translation. Quarter-turn rescoring is diagnostic only, never a promoted result. Floating builds and builds on varied ground are both required; ground-plane cues must be optional. Keep authored floors, paths and foundations in scope. Raw training-head metrics retain their supervised target coordinates.

## Training order and decision points

The current pilot-data priority is the [realistic V2 dataset](datasets/realistic-v2/README.md), selected for builds people would actually submit. Report full-block, structural-detail and decorative-detail scene tiers separately. Compare with the latest relevant model/pipeline results from V1, clearly identifying dataset and method changes; do not automatically restart from the original bootstrap pilot.

| Stage | Deliverable | Evidence required to proceed |
| --- | --- | --- |
| 0. Connect the data | Read a frozen producer frame by ID and hash, identify first-visible owners, fit a tiny reader, run RGB-only prediction, decode and score relative block placements. | Run the complete path offline from a standalone RGB file. The bootstrap in this branch exercises this stage. |
| 1. Establish the direct reader | Use whole-image context plus native detail to learn which pixels belong to each block, including separate faces of the same stair. Learn relative placement from the beginning. First overfit a handful of training scenes, including a decorative case. | Inspect correspondence at native resolution and decoded layouts. Resolve coordinate, visibility and label errors before adding capacity. The current 96 × 60 dense voting baseline loses tiny faces and is a wiring control. |
| 2. Test joint geometry and appearance training | On identical family-held-out daytime data, compare geometry and ownership alone with geometry plus a material-ranking head. Keep preprocessing, updates and placement decoder fixed. Score the geometry-only arm with the same frozen material readout if comparing typed builds. | Measure strict placement and position-plus-ID F1, photographed-owner matches, misses, extras and lost neighbors. Report by family and full-cube/decorated cohort. Keep material scores separate from evidence for existence. Split the material model only if a matched experiment warrants it. |
| 3. Measure placement alternatives | For an uncertain observation, retain its image support, candidate integer placements, candidate materials, and predictor version. A repeated row may share an offset. Run the same frozen candidates through direct first choice, reference-assisted best feasible selection, and a screenshot-only local consistency check. | If the reference-assisted result is poor, improve candidate coverage. If the gap is large, test whether row alignment, occlusion order and projection resolve the ambiguity. Keep reference answers out of both deployable arms. |
| 4. Add a relationship scorer if needed | Train on realistic candidate offsets, with same-plane, signed-depth, row-misalignment and unrelated-neighbor cases. Use the training capture coordinates to label choices. Permit abstention. | Promote only when the scorer improves decoded builds across families and preserves correct neighbors. Use constrained search only where the simpler selector demonstrably fails. |
| 5. Extend states and scale | Model distinguishable decorative states using grouped visible model faces. Use matched variants to check whether a shape change damages nearby ordinary blocks. | Confirm gains on independently authored development builds, freeze weights and rules, then schedule sealed evaluation. Scale the data or model in response to a measured failure. |

## Reproducibility and ownership

The producer owns recipes, capture code, camera/world readback, first-hit labels, revisions and integrity audits. Keep one copy in the external fixture library. Each training snapshot lists stable frame IDs and hashes of producer receipts. A corrected RGB exposure gets a new revision even if its geometry is identical. Derive supervision anew from that snapshot. Cache by data revision, target-builder revision and preprocessing configuration. Keep all cameras, palettes, lights and matched states from one template family together.

GitHub owns code, small descriptors, experiment configurations and decision records. Use a branch for a code change, a run ID for each fit and a tag for a release. Record dataset and split fingerprints, code revision, seed, environment, checkpoint hash, baseline and evaluator revision in each published comparison. The legacy wall reader and Appearance Grid are frozen external baselines. Re-establish comparable baseline scores on the chosen daytime validation cohort.

Use a Hugging Face dataset repository for verified train/development shards and a dataset card when a release is ready. Use a model repository for selected checkpoints, preprocessing, model cards and linked scores. Pin immutable revisions. Keep sealed evidence access separate. The code checkout contains only small descriptors, so a shared read-only dataset root works across worktrees without sparse checkout.

## Skills, agents and Minecraft

| Existing capability | Recommendation |
| --- | --- |
| reconstruction_architecture_reviewer | Reuse the independent read-only review brief when comparing model boundaries, proposal formats or evaluator fairness. Adapt paths and the product contract before installing a project-local role. |
| visible-block-training | Keep the capture and whole-wall runbook with the producer. Carry over the family splits, first-hit supervision, frozen receipts, and screenshot-only inference checks. |
| minecraft-algorithm-benchmark and floating-single-run-review | Reuse matched inputs, reproducible scores and visual evidence principles. Create a local offline benchmark skill after the first held-out comparison establishes the real commands. |
| floating_failure_analyst, floating-failure-trace and floating-perfect-stage | Adapt their diagnostic method when the three candidate-selection arms exist. Follow a photographed block through proposal, selection and export. Distinguish reference-assisted results from deployable inference. |
| Floating repair, coordinator and mobile review roles | Leave these with the legacy pipeline. Introduce roles here when repeated work has a verified command and a clear owner. |

Routine training, prediction and scoring use saved files. Minecraft belongs in two specific workflows. New capture or label validation goes through the producer. A later optional end-to-end export acceptance check can load a generated build in a disposable world to verify coordinates, states and orientation in the game. Start with an offline export decoder. A game launch is unnecessary for the model-development loop.
