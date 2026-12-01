---
name: unrenderer-visual-review
description: Prepare, publish, and use guided screenshot review rounds on the existing unrenderer Vercel site when Jeremy's visual judgment or preference can change a reconstruction decision.
---

# Guided screenshot review

Use the [existing review site](https://unrenderer-training-review.vercel.app/review/). A new question set is a new round manifest and a small set of evidence images. Reuse the review interface and preserve the URLs for previous rounds.

1. Start with measured results, saved overlays, and a reference comparison. Ask for human review where the visible cues, ambiguity, or a product preference can change the next experiment. Name that decision. The training report reviewer proposes the cases and the coordinator chooses the queue.
2. State the goal in a sentence. Pick a short starting set of priority screenshots and make the rest optional. Use up to 20 distinct development examples when they provide different evidence. Include the unmarked source for judgments that depend on it, with separately labeled crops, predictions, and reference-only overlays. When crop correctness is the question, show its boundary on the native image and distinguish excluded/display-filled pixels from those actually scored. Label an unverified crop as a candidate crop, not an established complete face. Never put sealed or private images in a public round.
3. Make each question specific to a frame and a visible landmark. Use single choice for competing interpretations, multiple choice for cues that can coexist, and an optional comment for location, confidence, or a different answer. Include an uncertainty choice when the screenshot may not resolve the question. A voice note naming the case and landmark also works.
4. Follow the [round manifest and publication contract](../../../experiments/review/README.md). Verify the published round, direct priority-case links, first image, and answer export. Lead with the stable review-site link and how many cases to start with. Explain that drafts stay in the browser until Jeremy copies or downloads and shares them.
5. Record shared responses by round, case, question, and landmark. Retain uncertainty and attach the source revision when recording an experiment hypothesis. Test changes on independent development images. Keep the relevant decision pending when needed and continue independent comparisons.
