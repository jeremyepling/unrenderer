# Hybrid alignment sensitivity

All arms use the same 108 V2 validation images from six held-out families. The replay changes only the saved extra-faces hybrid build's translation. The historical policy registers the unfiltered multiplier parent and transfers that translation to the filtered build. The sensitivity test registers the filtered build directly, maximizing coordinate overlap with the same lexicographic tie rule used for both direct RGB controls.

## All tiers

108 images from 6 families. The hybrid translation changed on 50 images.

| Arm | Visible blocks | Correct positions | Correct position and ID | Photographed positions | Photographed position and ID | Extras | Position F1 | Position + ID F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid extra faces, multiplier-parent translation | 59,868 | 14,706 | 1,022 | 58 | 5 | 114,570 | 15.55% | 1.08% |
| Hybrid extra faces, independently registered | 59,868 | 14,920 | 1,118 | 54 | 11 | 114,356 | 15.78% | 1.18% |
| V1 product RGB reader | 59,868 | 14,078 | 532 | 62 | 8 | 89,912 | 17.18% | 0.65% |
| V2 native-detail reader, epoch 10 | 59,868 | 24,164 | 7,025 | 405 | 143 | 65,160 | 32.39% | 9.42% |

## Full-cube construction

36 images from 6 families. The hybrid translation changed on 12 images.

| Arm | Visible blocks | Correct positions | Correct position and ID | Photographed positions | Photographed position and ID | Extras | Position F1 | Position + ID F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid extra faces, multiplier-parent translation | 19,098 | 4,716 | 351 | 13 | 1 | 36,885 | 15.54% | 1.16% |
| Hybrid extra faces, independently registered | 19,098 | 4,742 | 345 | 10 | 1 | 36,859 | 15.62% | 1.14% |
| V1 product RGB reader | 19,098 | 4,398 | 219 | 21 | 4 | 29,703 | 16.53% | 0.82% |
| V2 native-detail reader, epoch 10 | 19,098 | 7,502 | 2,375 | 131 | 46 | 21,596 | 31.13% | 9.86% |

## Structural detail

36 images from 6 families. The hybrid translation changed on 19 images.

| Arm | Visible blocks | Correct positions | Correct position and ID | Photographed positions | Photographed position and ID | Extras | Position F1 | Position + ID F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid extra faces, multiplier-parent translation | 20,272 | 4,944 | 263 | 20 | 1 | 38,315 | 15.56% | 0.83% |
| Hybrid extra faces, independently registered | 20,272 | 5,060 | 364 | 19 | 1 | 38,199 | 15.93% | 1.15% |
| V1 product RGB reader | 20,272 | 4,749 | 160 | 23 | 2 | 29,773 | 17.33% | 0.58% |
| V2 native-detail reader, epoch 10 | 20,272 | 8,172 | 2,376 | 133 | 52 | 21,275 | 32.87% | 9.56% |

## Decorative detail

36 images from 6 families. The hybrid translation changed on 19 images.

| Arm | Visible blocks | Correct positions | Correct position and ID | Photographed positions | Photographed position and ID | Extras | Position F1 | Position + ID F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid extra faces, multiplier-parent translation | 20,498 | 5,046 | 408 | 25 | 3 | 39,370 | 15.55% | 1.26% |
| Hybrid extra faces, independently registered | 20,498 | 5,118 | 409 | 25 | 9 | 39,298 | 15.77% | 1.26% |
| V1 product RGB reader | 20,498 | 4,931 | 153 | 18 | 2 | 30,436 | 17.65% | 0.55% |
| V2 native-detail reader, epoch 10 | 20,498 | 8,490 | 2,274 | 141 | 45 | 22,289 | 33.11% | 8.87% |

Registration uses reference coordinates after prediction. Each independent translation maximizes coordinate overlap per image. These scores measure relative build agreement; they do not measure absolute scene placement or maximize material and photographed-ownership scores.

The re-registered hybrid reaches 54 photographed positions and 11 photographed position-and-ID matches. The V2 native control reaches 405 and 143 respectively under the same alignment rule.

[Per-image shifts, counts, and provenance](alignment-sensitivity.json)
