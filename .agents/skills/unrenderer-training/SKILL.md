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
| Training is progressing normally | Collect scripted metrics at planned checkpoints. Start a reviewer mid-run only when its answer could change an authorized stop or continuation decision. |
| An anomalous result could reflect leakage, faulty labels or a scoring error | Coordinator investigates the specific evidence and may assign an Astra reviewer. Hold affected comparisons when their validity is in question. |
| Publish an already approved report or check an in-game export | Use the authorized publishing workflow or the workspace playtester respectively. Neither task calls for training. |

## Execution

Delegate each bounded execution job to `training_runner` using GPT-6 Luna with low reasoning. Include the checkout and code revision, command or [pilot runbook](../../../experiments/pilot-01/RUN.md), frozen data split, seed, device, training duration, checkpoint schedule and output directory. Give each run one owner. Use the same worker for dependent scoring and static report generation. If another worker owns the running job, collect its result.

For new fits and supported batched neural inference, prefer an available CUDA GPU. Check CUDA availability in the run's Python environment and check GPU occupancy and free memory before launch. Pass the device explicitly (`python -m training.train` defaults to CPU and accepts `--device cuda`). Honor an explicit device or compute budget. For exact replays, use the recorded device because small numerical differences can change rounded block votes. CPU-only registration and report generation can run alongside an independent fit.

Start independent work in parallel when it saves time. While a fit runs, another worker can verify manifests, audit the evaluator, or prepare report tooling from saved artifacts. Give concurrent writers separate files or worktrees and separate run directories. Use one script or worker to collect metrics for each run, then share those receipts. A status check or a small deterministic transform can run directly from the coordinator's script.

For scoring variants on the same frames, reuse frozen RGB-derived outputs such as source charts when the input, producer, weights, preprocessing and runtime fingerprints match. Keep reference labels on the scoring side. When accelerating a reference scorer, replay fixed inputs and compare per-frame placements, IDs, misses and extras before using the new path for a comparison.

The local Python process performs fitting and per-image scoring. Wait on that process and check progress at meaningful intervals or when it fails. Record checkpoint and manifest hashes, output paths and exit status. Use one fit per assigned accelerator by default. Record the actual device, optimizer steps for a fit, and elapsed wall time for the timed stage in each arm's receipt. Give each arm its own timing or utilization output path. For speedup claims, compare the same inputs and work and state whether timing covers the forward pass, transfers, or the whole command. A larger sweep or another seed is a new budget decision.

## Analysis

Delegate interpretation to `training_report_reviewer` using GPT-6.2 Sol with medium reasoning when there is a decision to make. Pass the receipt, score JSON, loss curve and fixed review panels. Separate training-set memorization from held-out-family performance. Check position-plus-ID F1, photographed ownership, misses and extras. Give one evidence-based recommendation and identify what the results leave unresolved.

Return routine implementation fixes to a Sol worker. For consequential uncertainty such as a suspected label leak or a change in learning objective, send the specific question and evidence to the coordinator for deeper analysis. Use GPT-6.2 Astra high for that decision if needed. Reuse completed analysis when a later request only needs report generation or publication.

## Track experiments

Use one [GitHub issue template](../../../.github/ISSUE_TEMPLATE/training-experiment.md) per research question when tracking is requested or the question spans runs. A series of seeds, checkpoints or ablations belongs under that question. The coordinator owns issue creation and updates. Reuse an existing issue for the same question.

Commit the reproducibility receipt, settings, compact scores, and decision under `experiments/<run-id>/`. Include the issue link, code commit, dataset and split hashes, commands or config, seed, budget, scorer revision, checkpoint hash, results, report link and follow-up. Link back to that receipt from the issue. The report reviewer supplies conclusions and caveats from the saved evidence. The runner supplies machine-generated metrics and artifact paths.

Keep raw runs and transient epoch weights in shared artifact storage. Use Hugging Face for deliberately released, reusable dataset snapshots and model checkpoints. Record immutable Hugging Face revisions in the receipt when an artifact is published. Use Vercel for the visual report. An issue, GitHub commit, Hugging Face revision and Vercel report should point to the same run ID.
