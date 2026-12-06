---
name: unrenderer-training
description: Route unrenderer model fitting, checkpoint scoring, report generation, and analysis of saved training results to appropriately sized workers.
---

# Training and review

The coordinator chooses the experiment, compute budget and acceptance measure. A question about a finished run goes straight to the saved evidence. A request to reproduce scores needs an execution worker only if the matching receipts are missing or the inputs changed.

| Request or event | Assignment |
| --- | --- |
| “Is it done?”, “What was epoch 10’s score?”, or “Where is the report?” | Coordinator reads the existing status or receipt. No new worker or fit. |
| New authorized fit with changed training inputs, objective or settings | One runner executes the specified experiment. Monitoring stays with its owner. |
| Same checkpoint, changed scorer or missing scores | Runner scores the existing weights. A presentation-only change needs only the report generator and saved scores. |
| “Which checkpoint should we use?” or “Why did the build get worse?” | Reviewer compares saved results once the relevant scores exist. A fresh fit requires a separate experimental reason. |
| Training is progressing normally | Collect scripted metrics at planned checkpoints. Start a mid-run review when its answer or Jeremy's visual judgment could change the next authorized experiment. |
| An anomalous result could reflect leakage, faulty labels or a scoring error | Coordinator investigates the specific evidence and may assign an Astra reviewer. Hold affected comparisons when their validity is in question. |
| Publish an already approved report or check an in-game export | Use the authorized publishing workflow or the workspace playtester respectively. Neither task calls for training. |

## Execution

Delegate each bounded execution job to `training_runner` using GPT-6 Luna with low reasoning. Include the checkout and code revision, command or [pilot runbook](../../../experiments/pilot-01/RUN.md), frozen data split, seed, device, training duration, checkpoint schedule and output directory. Give each run one owner. Use the same worker for dependent scoring and static report generation. If another worker owns the running job, collect its result.

For new fits and supported batched neural inference, prefer an available CUDA GPU. Check CUDA availability in the run's Python environment and check GPU occupancy and free memory before launch. Pass the device explicitly (`python -m training.train` defaults to CPU and accepts `--device cuda`). Honor an explicit device or compute budget. For exact replays, use the recorded device because small numerical differences can change rounded block votes. CPU-only registration and report generation can run alongside an independent fit.

Start independent work in parallel when it saves time. While a fit runs, another worker can verify manifests, audit the evaluator, or prepare report tooling from saved artifacts. Give concurrent writers separate files or worktrees and separate run directories. Use one script or worker to collect metrics for each run, then share those receipts. A status check or a small deterministic transform can run directly from the coordinator's script.

For scoring variants on the same frames, reuse frozen RGB-derived outputs such as source charts when the input, producer, weights, preprocessing and runtime fingerprints match. Keep reference labels on the scoring side. When accelerating a reference scorer, replay fixed inputs and compare per-frame placements, IDs, misses and extras before using the new path for a comparison.

The local Python process performs fitting and per-image scoring. Wait on that process and check progress at meaningful intervals or when it fails. Record checkpoint and manifest hashes, output paths and exit status. Use one fit per assigned accelerator by default. Record the actual device, optimizer steps for a fit, and elapsed wall time for the timed stage in each arm's receipt. Give each arm its own timing or utilization output path. For speedup claims, compare the same inputs and work and state whether timing covers the forward pass, transfers, or the whole command. A larger sweep or another seed is a new budget decision.

## Analysis

For a new dataset pilot, identify the latest relevant saved model and pipeline from their linked receipts. Do not silently restart from the first bootstrap model. Keep an RGB-only comparison separate from a hybrid pipeline comparison. When Jeremy accepts historical results on a different dataset, show them as clearly labeled context alongside the new cohort; do not manufacture a matched improvement delta. Realistic V2 is the current pilot-data priority in PROJECT_PLAN.md, with the three scene tiers reported separately.

When asked to test the latest approach, reproduce the complete relevant experimental pipeline, including its geometry, crop, atlas and assembly policies. A newer fit of an older component is an auxiliary control, not a substitute for that comparison. Identify the last supported reference and unpromoted challengers from receipts before launching. If an upstream stage must be regenerated on new images, include that work and its resource estimate; do not silently replace it with a cheaper component-only comparison.

Delegate interpretation to `training_report_reviewer` using GPT-6.2 Sol with medium reasoning when there is a decision to make. Pass the receipt, score JSON, loss curve and fixed review panels. Separate training-set memorization from held-out-family performance. Check position-plus-ID F1, photographed ownership, misses and extras. Give one evidence-based recommendation and identify what the results leave unresolved.

### Make experiment decisions explicit

For product build comparisons, preserve orientation: Jeremy withdrew the earlier whole-build rotation allowance. Use the documented integer translation with a common alignment objective and tie policy. Quarter-turn results are diagnostic sensitivity only. For pruning tests, freeze each frame's baseline translation across arms and report correct blocks lost as well as extras removed. Floating builds and builds on varied ground are both required; report these cohorts separately and disclose differing families, checkpoints or capture conditions. Ground cues must be optional, and surrounding terrain must not be conflated with authored floors, paths or foundations. Reference-assisted masks and camera values are oracle diagnostics, never ordinary prediction. Raw training-head metrics remain in their supervised coordinate frame.

Explain what the test changed, what stayed fixed, and whether any weights were trained. Name the baseline and candidate in everyday language before presenting scores. Give matched before/after counts and denominators; distinguish correct positions from correct materials at those positions and from extras. Explain unfamiliar split names. Show gains and regressions separately and do not pool overlapping panels.

End the comparison with an explicit **Decision**: adopt, retain as a candidate, reject, or await specified evidence. State the scope (next experiment, experiment default, or production) and whether adoption is only recommended or has actually been implemented. A baseline is a comparison reference, not automatically the best method for every condition. When a candidate improves one panel but regresses on another, explain the practical tradeoff and the smallest decisive next test. For conditional use, name the existing trigger, identify proposed triggers as hypotheses, and test them on independent development examples using only information available in the source image. Never imply that a material-only change improves placement or removes extras.

### Report block shape and face coverage

For reconstruction comparisons, report the matched headline counts by reference geometry as well as overall: full cubes, slabs, stairs, doors/trapdoors, fences/gates, panes/thin blocks, other partial shapes, and unresolved. Include denominators and paired gains/losses; say explicitly when a category has no examples or is too small to support a conclusion. Where state changes shape (such as a double slab), use evaluated state geometry when available and disclose dataset-kind versus rendered-shape differences. Do not silently drop failed detections from stage denominators. Extras have no reference block: break them down by predicted shape, with unclassifiable extras retained.

"Decorative" describes use or a dataset tag and can overlap full and partial shapes; a furnace is full-cube geometry, while stairs/fences are partial. Do not present decorative as a third mutually exclusive geometry bin. Report visible state correctness separately from block ID and retain unobservable state/texture aliases as unresolved.

For multi-face experiments, separate blocks with multiple visible faces from blocks with different visible face textures. Measure how many usable faces exist in reference data, how many source inference selects, and how many selected faces/crop pixels belong to the intended block. Ownership purity alone does not establish a complete unit face: audit extent, scale, UV alignment and visible-face coverage when evaluating whole-face texture matching. Separate source occlusion from incorrectly cropped area, and distinguish display padding/masks from pixels actually scored. Inventory frame, unique layout and family coverage, states/axes, face directions and pixels. Labels may select a diagnostic cohort or produce an oracle; they must not silently supply production crops, normals, state, shape or ownership. Name absent block families and atlas/model gaps.

When an upstream crop, candidate, catalog or shape policy changes, preserve the old finding with its scope and rerun its baseline on identical new inputs before transferring its recommendation. Do not compare unrelated cohorts as a progress trend. Log which conclusions need rechecking, and only prioritize reruns whose decisions the change can affect.

### Review longer runs with Jeremy

When Jeremy needs to review screenshots, use the [guided visual review skill](../unrenderer-visual-review/SKILL.md) to prepare a round on the existing review site. The stage and evidence below determine the questions, images and answer options to put in that round.

At the end of a longer experiment round, lead with three counts and their change from the prior comparable baseline: photographed blocks placed at the exact coordinate with the exact ID, photographed blocks placed correctly regardless of ID, and extras. Include the visible-block denominator, split, output count and registration policy. Keep each trend on the same frozen panel and scoring policy. Compare natural and common output counts when available. Give a plain verdict about improved builds, better intermediate evidence, or a failed test. Call out unfinished comparisons and give the next decision.

Ask the runner or report owner to assemble up to 20 distinct development examples, aiming for 15–20 when there are enough informative cases. Reuse saved outputs and deterministic case selection. Include fixed comparison cases plus a mix of gains, failures and regressions across families and relevant conditions. Show the original RGB and paired overlays for available stages, such as observed faces or edges, local rulers or position votes, material alternatives and assembled blocks. Identify unavailable stages and label reference-only overlays. Identify each image by its frame ID. Offer short, specific review prompts about where Jeremy would anchor a ruler, which face he trusts, what distinguishes a shadow from a depth step, or which mistake costs more to fix. Group related prompts so he can review any subset.

Accept circles, rough lines, arrows, and notes on a copy of the original screenshot. A voice note, transcript or text description with the case ID and a visible landmark also works. Preserve the unmarked source and display scale or crop coordinates, so a coarse mark can be mapped back to the original. Record the frame, region, observation and testable implication. Treat this as review feedback and reserve independent examples to test changes inspired by it.

During a longer run, the coordinator should send a focused screenshot and question when Jeremy's answer could change the next experiment or resolve a visually ambiguous result. Pause the dependent decision while the answer is pending. Keep active jobs and independent work running. Use the end-of-round review for questions that can wait.

Return routine implementation fixes to a Sol worker. For consequential uncertainty such as a suspected label leak or a change in learning objective, send the specific question and evidence to the coordinator for deeper analysis. Use GPT-6.2 Astra high for that decision if needed. Reuse completed analysis when a later request only needs report generation or publication.

## Track experiments

Use one [GitHub issue template](../../../.github/ISSUE_TEMPLATE/training-experiment.md) per research question when tracking is requested or the question spans runs. A series of seeds, checkpoints or ablations belongs under that question. The coordinator owns issue creation and updates. Reuse an existing issue for the same question.

Commit the reproducibility receipt, settings, compact scores, and decision under `experiments/<run-id>/`. Include the issue link, code commit, dataset and split hashes, commands or config, seed, budget, scorer revision, checkpoint hash, results, report link and follow-up. Link back to that receipt from the issue. The report reviewer supplies conclusions and caveats from the saved evidence. The runner supplies machine-generated metrics and artifact paths.

Keep raw runs and transient epoch weights in shared artifact storage. Use Hugging Face for deliberately released, reusable dataset snapshots and model checkpoints. Record immutable Hugging Face revisions in the receipt when an artifact is published. Use Vercel for the visual report. An issue, GitHub commit, Hugging Face revision and Vercel report should point to the same run ID.

## Preserve findings across rounds

Use [LEARNINGS.md](../../../experiments/LEARNINGS.md) as the versioned findings and confidence log. Read relevant entries before choosing another experiment; inspect their linked receipts rather than relying on chat memory. Keep measured observations, causal hypotheses, product requirements, and untested ideas distinct. Record counterevidence, panel/split limits, adoption status and the smallest disconfirming test. Never treat repeated use of the same development frames as independent confirmation.

After an authorized hour-long round, update the log from saved receipts and run `python -m evaluation.experiment_inventory --out experiments`. This script inventories committed reports across local branches without fitting or reading dataset examples; it does not evaluate their conclusions. Note uncommitted work or reports not yet reassessed. Check relevant older experiments for contradictions or duplicated work rather than rereading the entire repository each hour.

Request one independent `training_independent_reviewer` using GPT-6.2 Astra, medium reasoning, after that round. Give it the visible-block product objective, new receipts, comparator/split limits, findings log, relevant contradictory results and pending decision. Have it form its assessment before seeing the coordinator's preferred next step. Ask what actually improved, what remains unlearned, whether evidence supports the current decomposition, and what next test best distinguishes alternatives. Record its conclusion and whether it changed the recommendation; preserve disagreements. It reads evidence and returns analysis, without fitting, tuning or publishing. This end-of-hour review does not trigger for routine short commands, status answers or report-only edits, and does not extend the training budget. Finish active tasks at the budget boundary rather than canceling them.

Keep one GitHub issue per research question and link the committed log/receipt revisions. Scripts collect inventory, hashes and numeric deltas; reviewers interpret confidence. Update skills/agents only when the workflow changes, not for every experimental finding. The coordinator owns publication and verifies remote commits.

## Report workstreams and branch changes

Use [STATUS.md](../../../experiments/STATUS.md) and its curated `research-tracks.json` to orient Jeremy when starting/resuming an experiment round and when reporting its outcome. Group work by stable research questions: camera/geometry, placement/assembly, material/atlas, shape/states, model learning, and dataset/evaluation. These are not a prescribed number of models or pipeline stages. Each experiment may belong to several tracks.

Report the relevant workstreams, named experiment and branch, whether weights were trained or saved outputs replayed, what changed since the previous update, measured outcome, and explicit adoption status. Say when another workstream or production behavior did not change. A running script, a successful smoke test and a completed evaluated experiment are different statuses. Keep short side answers concise; link the full map rather than repeating every dormant track.

Update `research-tracks.json` from receipts and run `python -m evaluation.research_status` after a round or a material scope/status change. Pair run status (planned/running/completed/blocked/superseded) with a separate decision (adopted with scope/revision, candidate, rejected, or pending). Link receipts and the issue. Keep baseline controls and superseded experiments discoverable. The script renders Git snapshots; only the publishing owner can verify remote publication. Detailed confidence/counterevidence stays in LEARNINGS.md, and raw data/checkpoints stay in artifact storage.
