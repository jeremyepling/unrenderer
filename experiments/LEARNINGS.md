# What we have learned



## Current dataset priority: realistic V2



Jeremy selected realistic V2 as the primary development population. [Pilot report](https://unrenderer-training-review.vercel.app/realistic-v2-pilot/) and `experiment/realistic-v2-pilot` record the first native RGB fit: 288 train views/16 families, 108 validation views/six disjoint families, with full-block, structural-detail and decorative-detail tiers kept separate. All tiers of each family remain together. Do not return to the old synthetic corpus as the default without a concrete control or regression reason.



On identical V2 validation frames, the latest product RGB checkpoint versus its V2-trained same-architecture counterpart improves photographed placement **62→405**, photographed placement plus exact ID **8→143**, and extras **89,912→65,160**. Tier results (photographed placement / photographed ID / extras) are full **21→131 / 4→46 / 29,703→21,596**; structural **23→133 / 2→52 / 29,773→21,275**; decorative **18→141 / 2→45 / 30,436→22,289**. Six fixed paired examples are source-hash-selected. CPU/CUDA checks agree, and the corrected shape-report replay preserves all 468 decoded-build fingerprints.



**Decision:** retain V2 epoch 10 (`e81952fc…`) as the RGB-only experimental comparator. No production or hybrid promotion. All 143 photographed exact-ID hits are full cubes, while 3,936 partial-shape targets have zero. About 73% of output blocks are extras. Sandstone courtyard regresses in coordinate-plus-ID because its vocabulary coverage worsens. Vocabulary, data, shuffle and update budget differ (1,920→2,880); shared-vocabulary photographed exact IDs still improve 0→27. High confidence in these fixed comparisons, limited generalization confidence from six layouts. Eighteen controlled exposures per layout are not independent samples.



The old hybrid's 800 photographed exact IDs on 10,087 V1 targets remain historical context, not a matched baseline: different images, preprocessing, assembly and registration. The RGB-only fit was initially too narrow for the requested latest-approach comparison; the complete hybrid was subsequently rerun as described below. Increasing native training from epoch 5 to 10 gained 72 photographed exact IDs and added 22,423 extras, so longer fitting alone is not an established answer. Checkpoint hashes, vocabulary limits, model-shape audit, training exposure and runtime are in the linked report and `DATA_REVIEW.md`.



This is the decision log, not a replacement for run receipts. See [STATUS.md](STATUS.md) for the workstream/experiment/branch map and current execution status. **Coverage is partial:** this initial sweep assesses the findings below; the [generated document index](EXPERIMENT_INDEX.md) lists historical reports whose conclusions have not all been reassessed. Do not interpret an indexed report as an endorsed conclusion. Main and experiment branches differ; adoption requires an explicit implementation revision.



## Latest camera/texture approach actually replayed on V2



[Issue 3](https://github.com/jeremyepling/unrenderer/issues/3) · [Frozen replay and hashes](https://github.com/jeremyepling/unrenderer/blob/045f7486663db8982094b343569ed38b4826d715/experiments/realistic-v2-pilot/HYBRID_RUN.md) · [Independent audit](https://github.com/jeremyepling/unrenderer/blob/045f7486663db8982094b343569ed38b4826d715/experiments/realistic-v2-pilot/HYBRID_REVIEW.md) · [Results](https://github.com/jeremyepling/unrenderer/blob/045f7486663db8982094b343569ed38b4826d715/experiments/realistic-v2-pilot/HYBRID_RESULTS.md).



The latest approach was a hybrid, not a replacement RGB checkpoint: camera/depth/normal evidence, source texture grids, support/adjacency selection, then pattern/chroma with qualified additional faces. Frozen old weights were replayed on all 108 V2 validation images (six families). Baseline / grayscale challenger / same-crop broad-atlas photographed exact IDs are **5 / 6 / 1**, all with **58 photographed positions and 114,570 extras** under the historical parent-translation rule. V2-trained RGB gets **143 exact photographed IDs, 405 photographed positions and 65,160 extras**. No new training occurred for the hybrid replay.



The historical closed baseline by full / structural / decorative scene tier gets photographed positions **13 / 20 / 25**, photographed exact IDs **1 / 1 / 3**, and extras **36,885 / 38,315 / 39,370**. The grayscale rule adds one structural-tier hit and reduces overall coordinate-plus-ID 1,022 to 1,016. All strict exact-ID successes are full cubes; partial shapes have zero out of 3,936 targets. States are not predicted.



[Alignment sensitivity](https://github.com/jeremyepling/unrenderer/blob/045f7486663db8982094b343569ed38b4826d715/experiments/realistic-v2-pilot/alignment-sensitivity.md) gives the filtered hybrid the same independent overlap-maximizing rule as RGB: **54 photographed positions, 11 exact photographed IDs, 114,356 extras**. Thus the gap versus V2-trained RGB remains. The saved old RGB control on the same V2 images has **62 / 8 / 89,912**: the independently aligned hybrid gains three exact photographed IDs but loses eight photographed positions and adds 24,444 extras. Raw coordinate overlaps and exact IDs can improve while owner-backed quality and extras deteriorate; do not use those raw counts alone as evidence of a better build.



Measured source failure: **119,513/129,276 outputs (92.45%)** use patch fallback; only **2/1,178** admitted alternate witnesses correspond to their registered block. The broad atlas covers every V2 target ID but reduces coordinate-plus-ID to 273 and strict exact-ID to one. This is a reduced-beam same-crop matcher, not an exhaustive all-face test. The 57-ID cap is real but is not the only failing mechanism.



**Decision:** retain V2 RGB as a stronger experimental control; do not promote the transferred hybrid, grayscale rule or broad control. Prioritize a small V2 geometry/correspondence intervention to distinguish camera/depth from block association and determine which training target is useful. Neither pipeline is production-ready. Do not infer that a V2-trained hybrid would lose, that RGB architecture is inherently better, or that the task is unlearnable: training populations differ and only six independent validation layouts were tested.



Confidence is high in these decoded comparisons: all 432 hybrid builds and 108 witness files checked, 54 frame/arm scores independently reproduced, source-only boundary audited, historical parent and material decisions reproduced on one archived canary. The canary uses cached old charts and does not establish old-panel-wide fresh-chart parity. No specific causal domain-shift explanation has been isolated. Existing crop and material findings retain their original conditional scope; this is stronger evidence that their old-data improvements do not by themselves establish whole-build transfer to V2.



## How to read confidence



- **High within tested scope:** result directly checked in code/receipts or reproduced on fixed inputs. This does not mean broad product generalization.

- **Moderate:** consistent development evidence with limits such as reused families, chart-conditioned crops, or no independent replication.

- **Low / hypothesis:** plausible mechanism or synthetic/oracle evidence without a deployable screenshot comparison.



Keep confidence in the observation separate from confidence in its explanation. Record contrary results and the smallest test that would change the decision. Do not invent numerical probabilities.



## Current findings



| Finding | Evidence and scope | Confidence | Decision / adoption | What could change it |

| --- | --- | --- | --- | --- |

| Native detail and ownership supervision improved tiny training-set matches but increased extras. | [Issue 1](https://github.com/jeremyepling/unrenderer/issues/1): four fitting views, photographed position+ID 24 to 53 of 1,519 visible blocks; extras 1,206 to 3,261. [Receipt](https://github.com/jeremyepling/unrenderer/blob/76ea060/experiments/native-ownership/RUN.md). | High in this tiny training comparison; low for generalization. | Historical result; does not establish readiness to scale. | Memorization and held-out tests with fixed output budget and independently supported placements. |

| Whole rectified texture patterns contain useful material evidence. | [Material report](https://github.com/jeremyepling/unrenderer/blob/b5fd9f1/experiments/product-pattern-and-openings/material.md): same 601 photographed chart crops, pattern+chroma 474 vs spatial RGB 421; 57 gains, 4 losses. Closed catalog and chart-conditioned input. | Moderate for usable chart crops; not all source blocks. | Retain pattern evidence in candidates. No claim that this solves position or crop extraction. | Matched broader-catalog and independent crop coverage tests. |

| Adding grayscale to the earlier additional-face policy helps some panels but does not transfer uniformly. | [Combined receipt](https://github.com/jeremyepling/unrenderer/blob/4a0ecd6e43c3b6f64cd5de1c2736587dba081d81/experiments/product-pattern-and-openings/material-combined-cues.md): confirmation 172 to 215 photographed IDs, discovery 224 to 280; fit-disjoint product 302 to 292, alternate light 152 to 147. Positions/extras fixed. Panels overlap in families and are now reused development data. | High for recorded counts; low for the proposed dark-texture explanation. | Combined remains a candidate; additional faces alone is a comparison reference, not a product-wide restricted-catalog commitment. | Conditional rule that retains gains on independent data and addresses the recorded oak/terracotta regressions. |

| The previous expansion does not jointly use all visible faces for every block. | Same receipt and `material_multiface.py`: alternate replaces missing original chart; sprite-to-ID mapping permits different sprites but loses joint state constraints. | High, source-supported. | Test all usable visible faces with same-catalog controls. | Results of [issue 2](https://github.com/jeremyepling/unrenderer/issues/2). |

| All blocks must be eligible, not only IDs in the training vocabulary. | Product requirement clarified by Jeremy. Existing broad atlas maps 1,191 IDs; not all special-renderer blocks are represented. Shared textures create material/shape ambiguity. | Requirement, not an accuracy finding. | Broad atlas is the candidate direction; closed catalog is a diagnostic control only. | No benchmark gain justifies silently narrowing product scope. Coverage gaps must be explicit. |

| Full/non-full shape hypotheses could help distinguish blocks sharing a texture. | User hypothesis; inventory and targeted diagnostics in issue 2. Hard early gates may exclude correct IDs; mixed states such as double slabs need explicit treatment. | Low until source-only comparison. | Test unrestricted, hard-gated and soft-hypothesis variants on the same evidence; no production adoption. | Candidate recall, material accuracy and final placements on independent decorative examples, especially ambiguous/occluded shapes. |



## Latest assessed run: full atlas, faces and shape



[All-face receipt](https://github.com/jeremyepling/unrenderer/blob/cf6eaafdf383c1478138f012fddae04b6f40837f/experiments/product-pattern-and-openings/material-all-visible-faces.md) Â· [Shape inventory, synthetic checks and oracle](https://github.com/jeremyepling/unrenderer/blob/cf6eaafdf383c1478138f012fddae04b6f40837f/experiments/product-pattern-and-openings/material-shape-inventory.md) Â· [Issue 2](https://github.com/jeremyepling/unrenderer/issues/2).



- **Measured, high confidence in tested scope:** same 1,191-ID bank, one selected face versus all selected faces ties on four panels and gains one photographed exact ID on angle. Only 12 frame-block observations have two independently owner-verified selected face anchors, none with different selected coherent sprites. This does not establish that complementary sides are unhelpful. Whole-crop purity and exact orientation remain unverified.

- **Measured:** broad pattern candidates then color improve confirmation 90 to 134 and discovery 87 to 109 photographed IDs, but lose lighting 59 to 55. Do not adopt as a universal final chooser. Candidate recall and tie accounting are needed; the broad top-one policy falls well below historical restricted-catalog scores.

- **Inventory, source-supported:** 432 full, 392 partial-only, 104 mixed and 263 unresolved IDs among the 1,191 mapped atlas IDs. The remaining 97 client blockstate IDs lack mapped textures. Current dedicated secondary validation has 927 partial blocks in 16 frames. Its eight family IDs are disjoint from the eight in the 16-frame development manifest; pilot validation overlaps secondary and is not another independent holdout.

- **Oracle-assisted diagnostic:** excluding known partial-only IDs while retaining full/mixed/unknown candidates raises confirmation 90 to 122 / 513 and lighting 59 to 77 / 354. Coordinates and prior predictions replay identically. No-chart fallback remains unchanged. The panel-wide full-cube assumption comes from reference counts; this is not a screenshot detector. Zero losses are expected because the oracle retains the truth, not evidence of safe source routing. High confidence in conditional counts; low confidence in net product gains until tested with real shape errors.

- **Independent review:** Sol Medium checked implementation/receipts; outside Astra Medium independently recommended evidence-ownership diagnostics and a mixed decorative source-only hard/soft/unrestricted comparison. The oracle addendum raised the priority of the shape test but did not justify adoption. Coordinator agrees. Do not revert product scope to 57 IDs.

- **Adoption:** experiments only on `experiment/combined-material-cues` at `cf6eaaf`; no production predictor, checkpoint or default changed. Keep the broad bank as candidates, not an automatically trusted final winner.



## Complementary faces and mixed-shape round



[Coverage and oracle log test](https://github.com/jeremyepling/unrenderer/blob/1f00ea77ae65d74b5f30973962076076db52c8b5/experiments/multiface-coverage/RUN.md) Â· [Source-only shape results by category](https://github.com/jeremyepling/unrenderer/blob/e8d33e62490ca8c397d8e04c76aeaf3aef5280f8/experiments/decorative-shape-routing/RESULTS.md).



- **Measured dataset gap:** 23,040 admitted train/validation frames, no sealed examples read. At least 64 first-visible pixels on each of two genuinely different face textures yields 80,232 observations: 78,236 sandstone/cut sandstone and 1,996 unstripped logs. Logs cover 506 layout/variant/palette coordinates in 24 layouts, all one validation family. X-axis coverage is only 2 such placements. No visible named workstations or stripped logs occur even before the visibility threshold. Counts are not independent block/family replications. Atlas assets already include those missing materials; this is photographed-data coverage, not missing furnace face textures.

- **Positive reference-assisted result:** 31 upright logs, seven species, 16 layouts, one family; exact ID 18 to 24, top-five 24 to 30, seven gains/one loss, top-score ties 18 to 1. Ground-truth extraction/direction, not deployable source crops. High confidence in conditional counts, low in cross-family/axis generalization. Retain the multi-face hypothesis and prioritize source extraction. Saved source panels select zero pairs on their available complementary blocks.

- **Joint-score limitation:** all 18 sandstone coherent-layout losses went to slab competitors using unconstrained fallback, while all correct layouts were in the bank. This is evidence of asymmetric candidate treatment, not evidence that physical coherence is harmful. Do not promote that hybrid score.

- **Negative source-only recipe:** on 16 development and 16 disjoint-family secondary views, unrestricted/hard/soft gates tie at 0/163 and 6/298 photographed exact IDs. The preserved learned material winner on those same positions gets 28 and56. The hard gate excludes 12 true IDs, all already missed. No partial category gains. Source crop/rank quality is too weak to conclude a general shape-detector ceiling; sparse-alpha scoring is a plausible confound whose causal contribution remains unmeasured. Do not adopt this recipe. No weights changed.

- **Historical scope:** earlier fixed-panel counts remain reproducible. Grayscale, pattern/color and shape recommendations need matched reruns after crop/scale/atlas changes. Dataset coverage and reference-crop log evidence survive those changes. Assembly/extras need rerunning if positions/grid/ownership change, not merely because a material label changed.



## Crop completeness audit



[Reproducible three-case audit](review/crop-audit/README.md). No new predictions or training; recorded source chart cells are compared with native first-hit labels only for evaluation.



- Cherry: all 144 retained samples belong to the correct face, but the crop encloses only 197/3,803 visible pixels (5.2%). The reference face has all four corners visible. This directly demonstrates that perfect ownership can coexist with a very incomplete whole-face crop.

- Cut copper: source area is 18.9% of nominal full-face area, encloses 160/334 actually visible target pixels (47.9%), and includes 18 retained samples from other faces. Two reference corners are occluded. Separate true occlusion from failure to cover pixels that are visible.

- Dark oak: source area is 100.5% of nominal face area, encloses 95.1% of visible target pixels and has 127/127 owned samples. Its 17 excluded grid samples are gray only in the preview. This is not evidence of a gross scale/warp failure, and the matcher does not read that gray padding.



Confidence is high for these three measured cases, not an estimated dataset-wide failure rate. The priority shifts to validating source crop extent/scale/UV and ownership before adjusting grayscale gates or drawing stronger conclusions about broad material matching. Retain old measurements with their original crop-conditioned scope, then replay relevant controls after extraction changes. Raw review responses and incomplete choices remain private; no additional human answer blocks these diagnostics.



## Automatic crop screen



[Source-selected screen](review/crop-audit/AUTO_README.md): 288 distinct chart cells, eight per each of 36 archived development frames, selected by deterministic source-only hashes from 3,127 candidate cells. None overlap the three previously reviewed cells. All 288 were assessable in this run; guards preserve unassessable rows in other inputs. Forty-eight cells across 23 frames trigger at least one fixed descriptive extent/alignment/purity flag. Eleven cover less than half of a fully visible face despite at least 99% sample purity. The largest illustrative failure has 100% purity and 4.86% visible-face coverage. The output reproduced byte for byte.



High confidence in these measured flags, not a calibrated runtime detector or dataset-wide failure rate. The sample is frame-balanced and conditional on existing source charts, uses previously studied frames, and uses reference labels only for evaluation. Exact-face anchor-relative flags can require attribution before calling them a specific extraction fault. No crop was repaired, no placement or material outcome changed, and no weights were trained. This supports automated diagnosis before another large human review.



## Complete-face anchors: proposed strategy



The independent Astra Medium OCR review recommends treating a recognizable complete face as an optional unit/phase proposal, checked on other visible blocks. Do not force foreground-first selection, transfer raw pixel spacing across planes, infer occupancy from a lattice, or commit wall extent/depth before supporting evidence. A useful ruler need not have an exact material ID. The historical ruler already succeeded on its admitted charts, so evaluate recovery of missed/bad cells separately from parity on good cells.



[Three proposed comparisons](review/crop-audit/anchor-strategy.md): a reference-provided face tested on neighbors (not itself), then matched-budget source proposals anywhere versus foreground-first, then disjoint-family reconstruction. The initial proposal preceded the completed diagnostics below. Disjoint-family reconstruction remains untested. This is a proposed evidence interface, not a commitment to a sequential wall/grid architecture.



## December 1: anchors, extent candidates, and independent geometry evidence



Branch: `experiment/face-anchor-neighbors`. [Visual report](https://unrenderer-training-review.vercel.app/face-anchor-neighbors/). These are crop diagnostics on reused development images; no new optimizer steps, checkpoint, material predictions, assembled builds or production changes. Final photographed block-position-plus-ID counts, block-position counts and build extras were **not measured anew**. Face proposals are not blocks placed.



- **Exact anchors expose conditional headroom but are not a safe replacement.** On 36 frames, 26 families, exact reference corners recover 480/538 neighboring full-cube face observations across all offered offsets versus 400/538 from extrapolating source charts. Anchors were reference-selected to include eight undersized failures. At the observed chart's actual per-frame budget (323 proposals), observed source cells qualify 281 faces and exact-grid seam ranking qualifies 209. Preserve existing supported cells. High confidence in these controlled counts; no generalization or source-anchor recognition claim.

- **Face span differs from block shape.** In the 32-frame mixed diagnostic, unit-span slab and stair anchors can calibrate neighboring cubes. Treating sub-unit slab/stair/trapdoor faces as entire units recovers 0/131 neighboring cubes at top 16, versus 73/131 with a reference-supplied nominal unit footprint. The smaller grids can still match repeated partial pieces. This does not measure partial-block identification or state recognition.

- **The tested repeat verifier makes no repair.** Source-selected strongest and near-foreground seeds abstain on all 36 frames; most selected crops were already good and none of their offered alternatives adds a qualifying crop. The strict witness exclusion reduces available context. Two-cell repetition also admits harmonic scales and cannot determine absolute phase for periodic patterns. Reject this recipe as a default change; do not infer a general limit on texture evidence or model learning.

- **Most failures are absent from the finite repair bank.** On 288 source-hash-selected sites, 216 qualify, 50 measured sites fail, and 22 are unassessable under complete-face criteria. A reference chooser among 29 frozen scale/phase/corner-anchored variants repairs only six failures (two of 14 undersized crops). Skip atlas reranking over this bank; a selector cannot recover absent candidates. This is an upper bound for this bank, not a ceiling for learned geometry or alternate proposals.

- **Cached learned geometry helps rank extra oracle crops.** With existing observed cells preserved, source depth/normals qualify 26/36 additional proposals versus seam contrast 18/36 and distance 13/36; at four additions/frame, 77/144 versus 51/144 and 35/144. Geometry yields 59 qualifying faces with no archived source owner anywhere at the four-addition budget. Against seam ranking, 16 frames gain, four regress, 16 tie. Background false proposals drop 57 to 12, but parallel wrong-depth errors rise 21 to 35. Total false proposals remain 67/144. Eight frames have no valid additions, so fixed quotas force mistakes. Retain the verifier as an experimental candidate, not an acceptance rule or architecture change.



The independent Astra Medium OCR reviewer initially prioritized checking whether image evidence could validate new neighbors before investing in a corner detector. The verifier result changes the next recommendation from establishing any useful geometric signal to testing **source-derived versus exact corners at identical sites on fresh development families**, with existing supported crops preserved. If candidate validity collapses without reference corners, improve proposals; if candidates survive but incorrect depths win, improve verification and abstention. Confidence is moderate in conditional ranking value and low in deployment transfer. The selected anchor and corners remain oracle, and observed UV slots can shift physical location when the grid is corrected.



That paired replay then ran within the same round on 16 previously studied development layouts from eight families absent from the original 26. Source geometry finds 15/60 qualified additions versus seam ranking's 14/60; 45 are false. One no-chart case remains in the 16-frame denominator and emits nothing. Across all eligible source candidates there are only 28 qualifying additions; nine layouts have no positive candidate. At the enforced four-per-frame output count, even perfect ranking could find only 19/60, forcing at least 41 false outputs. The measured rule's 45 false outputs are four above that floor. On 14 matched sites, exact corners increase qualified output 11 to 12/56 but newly witnessed owners stay at 11; the per-frame best possible wholly new-owner totals also tie. This shifts priority toward **abstention and finding sites with missing evidence**, not forcing additions or immediately training more precise corners at already-good anchors.



An exploratory saved-score ablation on the same transfer data gives sum/depth-only/normal-only 15/15/13 qualified crops out of 60. Parallel-depth errors are 31/24/42, and other-orientation errors 2/9/0. Separating the cues changes error types without improving the measured total. Do not select a new weighting rule from this already-viewed panel or call these variants independently validated. Retain geometry cues as useful evidence, reject fixed-quota additions as a deployment policy, and leave the current reconstruction baseline unchanged. No extra human labeling is required to establish these failures.



## Overlap review and pixel accounting



[Two matched overlap audits](review/crop-audit/OVERLAP_README.md) reproduce the source crop measurements. The Belfry face has 125/127 retained samples on the intended face and two outside its block; Staggered Windows has 120/120 on its intended face. Both source rectangles closely fit nominal boundaries despite visible occluded corners. Displayed overlap, masked-out pixels, retained contamination, extent and material recognizability are distinct observations. Recessed Loggia 13 was unavailable in the specified archive and was not substituted. Adopt the separate optional **overlapping block / overhang** review flag and **bad crop — cannot judge** choice; this does not implement a crop repair. Existing answers remain unchanged.



## Running and pending



- [Issue 2: all visible faces and full atlas](https://github.com/jeremyepling/unrenderer/issues/2): the documented round is complete. The source-only shape test is now complete and not adopted. Next priority is validating complete source face crops and ranking before another routing comparison. No new fit is running from this round.

- Broader history: see the generated index for the current count of document revisions and local branches. These include depth controls, camera/texture, vote grouping, performance and neighbor-filter work. Discovery is automated; causal conclusions still require receipt review. No claim that this first sweep reviewed every historical result.



## Updating this log



For each completed research question, add or revise: claim, comparable baseline/candidate, split and denominator, code/data/scorer revisions via receipt, counterevidence, confidence with reason, adoption scope/revision, and next disconfirming test. Link the GitHub issue and immutable evidence. Keep a superseded claim with its replacement rather than silently reversing it. Git history preserves revisions.



At the end of an authorized hour-long round, reconcile new findings and relevant earlier counterevidence, refresh the scripted index, and request the independent OCR/data-science review described in the training skill. A routine status answer or formatting change does not trigger a new sweep, fit or reviewer.

