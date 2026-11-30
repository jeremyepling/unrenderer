# Image-wide depth calibration

This round follows the [residual replay](../hour-performance/DEPTH_RESIDUAL.md). Its image-wide correction preserved relative depth ordering, while exact placement depended on the development fold and the registration used for scoring.

Base revision `56a58e79338bb767e74a09cc55fbf7dcf680edbd`. Fit on [48 captured views](../../datasets/camera-relative/train.json) from 24 families. Score the same [primary](../../datasets/camera-relative/development.json) and [secondary](../../datasets/camera-relative/secondary.json) development folds, each with 16 views from eight fitting-disjoint families. Both folds have been used in earlier experiments. A later promotion would need a fresh development cohort.

## Decisions for this round

- Compare image-conditioned scalar depth offsets against frozen affine depth and a constant fit on training data. The predicted offset must come from the screenshot. Keep the foreground, pose, center rays, material predictions and decoder fixed.
- Measure exact photographed XYZ and ID, correct placements, missing blocks and extras, alongside median owner depth error and near-pair depth order. Use ordinary registration, equal output counts, and the frozen affine translation as a sensitivity check.
- Run a reference-only offset search to measure whether the current decoder even offers useful scalar corrections. Include the original affine build as an option. Keep the oracle out of the fitted model and of any source-only decision.
- Advance a source-only correction to fresh development data only if exact photographed placements and IDs improve on both folds at comparable extras. Use paired family results to distinguish repeated gains from a single favorable structure.

## First decision

The fitted scalar advances to one frozen transfer check for whole-build reconstruction. On the two calibration development folds, at equal output counts with ordinary translation, exact photographed owner-and-ID counts rose from 32 to 40 and from 47 to 73, while extras fell from 6,930 to 6,834 and from 6,975 to 6,878. At the affine translation the second fold lost ten exact photographed IDs and added 301 extras. Retain affine for fixed-coordinate use.

The reference-only offset search offers more headroom under ordinary translation. With its own common budget and an extras cap per screenshot, it reaches 115 and 122 exact photographed IDs from baselines of 31 and 46. Selecting offsets by true depth error often picks a different offset from selecting for placement. Those are diagnostic results. The offset search and fitted scalar use different candidate sets, so their common-budget counts need their own baselines. [Offset headroom](OFFSET_HEADROOM.md)

The frozen silhouette score chose the largest positive depth correction on 22 of 32 views. Exact photographed owner-and-ID counts fell from 31 to 14 and from 46 to 34 at equal output counts with ordinary translation. Mean within-image discrimination for candidates that gained an ID without adding extras was 0.418 and 0.463 AUC. Drop this scoring rule. [Silhouette comparison](SILHOUETTE.md)
