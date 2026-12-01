# Independent OCR assessment

Reviewer: GPT-6.2 Astra, medium reasoning, acting as an independent OCR/computer-vision data scientist. It received the visible-block product objective, saved receipts, code, comparison limits and historical counterevidence. It assessed the initial results before receiving the coordinator's preferred next step. This note summarizes its successive assessments rather than treating the final position as its initial opinion.

## Initial assessment

Exact corners provide conditional local recovery, especially at the deliberately selected undersized anchors. At the observed chart's actual count, however, exact corners plus seam ranking recover 209 qualified faces versus 281 observed ones. Prioritize whether independent image evidence can validate new candidates while preserving existing support, before investing in more precise corner supervision. Partial faces need a face-span interpretation; block shape alone does not tell whether a visible rectangle spans one unit.

## After repeat and finite-bank diagnostics

Both repeat selectors abstain throughout, and their good source seeds offer little room to improve. Repeated patterns admit harmonic spacing and phase ambiguity; this is not evidence that texture cues or learned models cannot work. The 29-candidate bank offers a qualifying repair at only six of 50 failed measured sites. Test candidate availability before paying for a selector. Skip atlas reranking of this bank.

## After reference-anchor verification

Depth and normals improve conditional ranking, from 51 to 77 qualified additions at the same 144 proposals. This justifies a frozen source-anchor replay on different families, not an adopted rule. False background drops, wrong-depth parallel surfaces increase, and 67 proposals still fail. The 0.913 average precision excludes eight frames with no qualifying candidate; it cannot establish cross-frame acceptance or calibrated confidence.

## After source transfer and component ablation

On the family-disjoint development replay, the gain shrinks to 15 versus 14 qualified additions among 60. Exact corner substitution at matched sites adds no entirely new face owner. Of 16 intended layouts, nine have no qualifying addition at the selected site and one of those has no seed. A perfect within-frame ranker could recover only 19/60, so 41 false emissions are forced by the quota itself. The tested geometry ranker's 45 failures are four above that floor. Depth-only and the sum tie at 15; normal-only yields 13 and more parallel-depth errors. Swapping these components is not a solution to the forced-output problem.

The priority moves to abstention and selecting sites where recoverable evidence is missing. Preserve existing observed cells and report proposal opportunity separately from ranking and acceptance. Do not infer a general model ceiling, reject complete faces as rulers, or launch a new learned detector solely from these results. No production architecture, checkpoint or material policy changed in this round.

The final recommendation is a frozen screenshot-only abstention comparison on independently selected development layouts, measuring wholly new photographed faces at the same false-addition budget. Include no-seed and no-opportunity frames. Do not tune score weights on this already-reviewed transfer panel. No additional human judgment is needed to establish the measured quota failure; future visual review should target a specific unresolved source cue.

## Confidence and remaining limits

High confidence in the narrow saved comparisons and quota bound; low confidence in production transfer of these heuristics. The 36-frame anchor panel uses reference-selected sites and exact corners. The 16-layout source panel is disjoint in family from that panel but was used in earlier material research. It is not an untouched test set. The source/exact pair has differing eligible candidate rosters by design, and identical archived UV offsets need not refer to the same physical area after a grid correction. No final build, block-ID or state improvement was measured. Further corner work can still be useful at failed crop sites, a separate stratum from the mostly good seeds chosen for transfer.
