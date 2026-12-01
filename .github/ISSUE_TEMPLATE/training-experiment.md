---
name: Training experiment
about: Track a reconstruction question across one or more comparable runs
---

## Question and decision

State what would change based on the result. Name the workstream(s), stable experiment ID and branch from `experiments/research-tracks.json`; distinguish execution status from adoption and state whether weights will change.

## Comparison

Record the baseline, challenger, frozen split, primary measure, and compute budget.

## Run links

Link the committed receipts, Vercel report, and any released Hugging Face artifacts.

## Finding and follow-up

Record the measured result, caveats, decision, and next question.

## Confidence and decision history

Link the entry in `experiments/LEARNINGS.md`. Separate confidence in the measured result from confidence in its explanation. Record contradictory panels, reused development data, unresolved aliases and oracle/synthetic assistance. State whether the proposal is merely recommended, an experiment default, or deployed, with its implementation revision if adopted. Name the next result that would change the decision. At an hour-round review, link the independent assessment and say whether it changed the recommendation.
