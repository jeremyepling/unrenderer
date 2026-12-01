# Research status

This is a curated map of current research and relevant completed controls. It is not a claim that every historical experiment has been reviewed. Each experiment records execution separately from adoption.

Read [LEARNINGS.md](LEARNINGS.md) for confidence and counterevidence, [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) for historical receipts, and [issue 2](https://github.com/jeremyepling/unrenderer/issues/2) for current discussion.

Workstreams are research questions, not a commitment to separate models. A branch is a code workspace, not a success verdict. Run status and adoption are recorded separately.

## Workstreams

| Workstream | Question | This round |
| --- | --- | --- |
| Camera and geometry | Where are surfaces, grids, depths and local block boundaries? | Audit whole-face crop extent and alignment; camera/depth weights unchanged. |
| Block placement and assembly | Which visible faces belong to one block, and where should each block go without extras? | Complementary-face selection is a bottleneck; no assembly/placement change adopted. |
| Material and atlas matching | Which block IDs and face textures explain the observed pixels? | Reference-cropped upright logs improve18 to24/31 with two faces; source extraction remains unresolved. |
| Shape and observable states | Is it a cube, slab, stair or another shape, and which visible orientation/state fits? | Mixed source-only hard/soft gates tied and excluded true candidates; do not adopt this recipe. |
| Model training and representation | What should learned models predict, and can training improve those outputs? | No new optimizer steps or weights this round; use saved model controls. |
| Dataset, evaluation and review | Does the data cover real builds, and do scores reflect correctly supported reconstruction? | Dataset gaps measured, category reports and tracking implemented; guided feedback received privately. |

## Experiments and branches

| Experiment / workstream | Run status / weights | Branch and snapshot | Decision | Evidence / next step |
| --- | --- | --- | --- | --- |
| All visible face evidence — Material and atlas matching, Block placement and assembly | completed; no new weights | `experiment/combined-material-cues` (cf6eaafd) | Tested; broad top-one matcher not adopted. Keep full-catalog candidates. | [Results](https://github.com/jeremyepling/unrenderer/blob/cf6eaaf/experiments/product-pattern-and-openings/material-all-visible-faces.md). Measure available versus selected complementary faces and ownership before inferring multi-face value. |
| Known-full-cube shape filter — Shape and observable states, Material and atlas matching | completed; no new weights | `experiment/combined-material-cues` (cf6eaafd) | Oracle diagnostic supports a source-only test; no detector adopted. | [Results](https://github.com/jeremyepling/unrenderer/blob/cf6eaaf/experiments/product-pattern-and-openings/material-shape-inventory.md). Replace reference shape knowledge with measured source-only evidence on mixed scenes. |
| Distinct face texture coverage and subset — Material and atlas matching, Dataset, evaluation and review, Block placement and assembly | completed; no new weights | `experiment/multiface-coverage` (1f00ea77) | Retain all-face scoring for source-only testing; oracle result is not production adoption. | [Coverage and test](https://github.com/jeremyepling/unrenderer/blob/1f00ea77ae65d74b5f30973962076076db52c8b5/experiments/multiface-coverage/RUN.md). Recover complete complementary crops; add workstation/stripped and axis-diverse data in a separately scoped capture task. |
| Source-only mixed-shape routing — Shape and observable states, Material and atlas matching, Camera and geometry | completed; no new weights | `experiment/decorative-shape-routing` (e8d33e62) | Do not adopt this projected-crop matcher or hard/soft routing recipe. | [Results by shape](https://github.com/jeremyepling/unrenderer/blob/e8d33e62490ca8c397d8e04c76aeaf3aef5280f8/experiments/decorative-shape-routing/RESULTS.md). Validate source crop extent and alpha/foreground ranking first; shape hypothesis remains open. |
| Whole-face crop extent audit — Camera and geometry, Material and atlas matching, Dataset, evaluation and review | completed; no new weights | `feature/guided-image-review` (023bae5b) | Two undersized/misaligned crops verified; prioritize extraction checks, no runtime fix adopted. | [Quantitative audit](review/crop-audit/README.md). Test complete-face extent/phase plus ownership; keep display padding separate from matched samples. |
| Review site and research tracking — Dataset, evaluation and review | completed; no new weights | `feature/guided-image-review` (023bae5b) | Workstream map, findings log and reporting instructions implemented on feature branch. | [Review site](https://unrenderer-training-review.vercel.app/review/). Update from receipts after each round; preserve private responses separately from public tested findings. |
| Historical camera and texture product comparison — Camera and geometry, Material and atlas matching | completed; no new weights | `experiment/product-camera-texture` (9309a7c7) | Historical comparison; adoption not reassessed in this round. | [Receipt](https://github.com/jeremyepling/unrenderer/blob/9309a7c/experiments/product-camera-texture/README.md). Reuse its evidence; rerun matched geometry controls if camera/grid inputs change. |
| Historical neighboring-face extra-block filter — Block placement and assembly, Camera and geometry | completed; no new weights | `experiment/product-neighbor-filter` (24b30ba0) | Historical comparison; no new assembly change this round. | [Receipt](https://github.com/jeremyepling/unrenderer/blob/24b30ba/experiments/product-neighbor-filter/README.md). Recheck effects on extras and openings after upstream geometry changes, not after material-only swaps. |
| Historical native-detail ownership training — Model training and representation, Block placement and assembly | completed; trained weights | `experiment/native-ownership` (76ea0605) | Small fitting-set result, not generalization evidence. | [Receipt](https://github.com/jeremyepling/unrenderer/blob/76ea060/experiments/native-ownership/RUN.md). Use as training history; do not imply that current atlas tests retrain this model. |
| Complete-face anchor and neighboring-grid strategy — Camera and geometry, Material and atlas matching, Block placement and assembly, Model training and representation | planned; no new weights | `feature/guided-image-review` (023bae5b) | Independent OCR review recommends bounded tests; no algorithm or training change adopted. | [Proposed comparisons](review/crop-audit/anchor-strategy.md). First test whether a reference-provided full face improves neighboring cells, excluding the anchor from scoring. Then compare source anchors anywhere versus foreground-first at equal budget. |
| Automatic source-selected crop screen — Camera and geometry, Material and atlas matching, Dataset, evaluation and review | completed; no new weights | `feature/guided-image-review` (023bae5b) | Measured crop validity problems without human-selected cells; no source correction adopted. | [Automatic scan](review/crop-audit/AUTO_README.md). Test anchor utility on neighboring cells; use automated labels to narrow future human review to ambiguous candidates. |

## Production versus experiments

The current round changes experiment and reporting branches only. No production predictor, default, or released checkpoint has been replaced. Saved model inference, atlas matching and diagnostics are not new training.

Local main snapshot: `002ef896897f448c210e723245f6a0e72ac05ec5`. Branch snapshots do not establish remote publication; the publishing owner verifies that separately.

## Update contract

Edit `research-tracks.json` from execution receipts, then run `python -m evaluation.research_status`. Use stable experiment IDs across reruns; append an evidence link and explain revised decisions in LEARNINGS.md. The script checks the map and adds local Git snapshots; it does not inspect datasets, monitor jobs, train models, or turn plans into results. Historical coverage is selective, not a complete reassessment.
