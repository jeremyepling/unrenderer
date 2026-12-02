# Upright heading sensitivity across V2 validation

An image leaves global Minecraft compass heading ambiguous. The scorer applies the same four upright rotations to each arm and selects by coordinate overlap. The archived builds, learned material IDs and winning image samples remain fixed. Each direct RGB output supplies its own alignment with no adjacency filtering. Hybrid arms use the 57-ID historical head, while V2 native uses its 126-ID vocabulary. Directional block states are outside this comparison. An exporter using this transformation would rotate directional states consistently with the build.

Choose the proper upright rotation and integer translation with maximal parent-coordinate overlap. Tie order is 0, +90, -90, 180 degrees, followed by the original lexicographic translation tie rule. Use that alignment for the unchanged filtered roster, IDs and pixel witnesses.

## All tiers

| Geometry | Alignment | Visible | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras | Chosen turns (0°, +90°, −90°, 180°) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Historical source | Translation | 59,868 | 14,706 | 676 | 58 | 4 | 114,570 | 108, 0, 0, 0 |
| Historical source | Upright turns + translation | 59,868 | 22,400 | 2,159 | 2,329 | 283 | 106,876 | 0, 14, 0, 94 |
| Recorded camera | Translation | 59,868 | 21,856 | 2,113 | 2,699 | 292 | 107,781 | 108, 0, 0, 0 |
| Recorded camera | Upright turns + translation | 59,868 | 21,917 | 2,121 | 2,692 | 292 | 107,720 | 103, 3, 2, 0 |
| First-hit depth | Translation | 59,868 | 21,080 | 1,277 | 76 | 18 | 77,716 | 108, 0, 0, 0 |
| First-hit depth | Upright turns + translation | 59,868 | 43,176 | 3,203 | 9,663 | 929 | 55,620 | 0, 12, 0, 96 |
| Camera + first-hit depth | Translation | 59,868 | 46,840 | 3,836 | 14,660 | 1,323 | 52,012 | 108, 0, 0, 0 |
| Camera + first-hit depth | Upright turns + translation | 59,868 | 46,840 | 3,836 | 14,660 | 1,323 | 52,012 | 108, 0, 0, 0 |
| Owner-center depth | Translation | 59,868 | 22,804 | 1,185 | 104 | 26 | 89,383 | 108, 0, 0, 0 |
| Owner-center depth | Upright turns + translation | 59,868 | 46,214 | 3,768 | 13,509 | 1,229 | 65,973 | 0, 12, 0, 96 |
| Camera + owner-center depth | Translation | 59,868 | 49,209 | 4,248 | 22,249 | 1,667 | 60,817 | 108, 0, 0, 0 |
| Camera + owner-center depth | Upright turns + translation | 59,868 | 49,209 | 4,248 | 22,249 | 1,667 | 60,817 | 108, 0, 0, 0 |
| Camera + exact owner center | Translation | 59,868 | 52,225 | 4,781 | 52,171 | 4,780 | 35,133 | 108, 0, 0, 0 |
| Camera + exact owner center | Upright turns + translation | 59,868 | 52,225 | 4,781 | 52,171 | 4,780 | 35,133 | 108, 0, 0, 0 |
| V1 product RGB reader | Translation | 59,868 | 14,078 | 532 | 62 | 8 | 89,912 | 108, 0, 0, 0 |
| V1 product RGB reader | Upright turns + translation | 59,868 | 18,138 | 668 | 302 | 21 | 85,852 | 0, 0, 16, 92 |
| V2 native-detail reader, epoch 10 | Translation | 59,868 | 24,164 | 7,025 | 405 | 143 | 65,160 | 108, 0, 0, 0 |
| V2 native-detail reader, epoch 10 | Upright turns + translation | 59,868 | 24,205 | 7,091 | 397 | 142 | 65,119 | 102, 3, 3, 0 |

## Full-cube construction

| Geometry | Alignment | Visible | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras | Chosen turns (0°, +90°, −90°, 180°) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Historical source | Translation | 19,098 | 4,716 | 242 | 13 | 2 | 36,885 | 36, 0, 0, 0 |
| Historical source | Upright turns + translation | 19,098 | 7,164 | 782 | 854 | 131 | 34,437 | 0, 6, 0, 30 |
| Recorded camera | Translation | 19,098 | 7,096 | 755 | 1,045 | 140 | 34,756 | 36, 0, 0, 0 |
| Recorded camera | Upright turns + translation | 19,098 | 7,116 | 774 | 1,044 | 140 | 34,736 | 34, 0, 2, 0 |
| First-hit depth | Translation | 19,098 | 6,850 | 431 | 19 | 9 | 25,312 | 36, 0, 0, 0 |
| First-hit depth | Upright turns + translation | 19,098 | 14,246 | 1,215 | 3,031 | 377 | 17,916 | 0, 4, 0, 32 |
| Camera + first-hit depth | Translation | 19,098 | 15,062 | 1,408 | 4,797 | 535 | 17,476 | 36, 0, 0, 0 |
| Camera + first-hit depth | Upright turns + translation | 19,098 | 15,062 | 1,408 | 4,797 | 535 | 17,476 | 36, 0, 0, 0 |
| Owner-center depth | Translation | 19,098 | 7,300 | 485 | 23 | 7 | 29,601 | 36, 0, 0, 0 |
| Owner-center depth | Upright turns + translation | 19,098 | 14,937 | 1,341 | 4,373 | 432 | 21,964 | 0, 4, 0, 32 |
| Camera + owner-center depth | Translation | 19,098 | 15,764 | 1,517 | 8,110 | 687 | 20,805 | 36, 0, 0, 0 |
| Camera + owner-center depth | Upright turns + translation | 19,098 | 15,764 | 1,517 | 8,110 | 687 | 20,805 | 36, 0, 0, 0 |
| Camera + exact owner center | Translation | 19,098 | 16,704 | 1,725 | 16,693 | 1,724 | 11,783 | 36, 0, 0, 0 |
| Camera + exact owner center | Upright turns + translation | 19,098 | 16,704 | 1,725 | 16,693 | 1,724 | 11,783 | 36, 0, 0, 0 |
| V1 product RGB reader | Translation | 19,098 | 4,398 | 219 | 21 | 4 | 29,703 | 36, 0, 0, 0 |
| V1 product RGB reader | Upright turns + translation | 19,098 | 5,619 | 240 | 85 | 4 | 28,482 | 0, 0, 4, 32 |
| V2 native-detail reader, epoch 10 | Translation | 19,098 | 7,502 | 2,375 | 131 | 46 | 21,596 | 36, 0, 0, 0 |
| V2 native-detail reader, epoch 10 | Upright turns + translation | 19,098 | 7,539 | 2,440 | 125 | 43 | 21,559 | 32, 1, 3, 0 |

## Structural detail

| Geometry | Alignment | Visible | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras | Chosen turns (0°, +90°, −90°, 180°) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Historical source | Translation | 20,272 | 4,944 | 202 | 20 | 1 | 38,315 | 36, 0, 0, 0 |
| Historical source | Upright turns + translation | 20,272 | 7,575 | 721 | 805 | 103 | 35,684 | 0, 4, 0, 32 |
| Recorded camera | Translation | 20,272 | 7,300 | 718 | 908 | 96 | 36,124 | 36, 0, 0, 0 |
| Recorded camera | Upright turns + translation | 20,272 | 7,300 | 718 | 908 | 96 | 36,124 | 36, 0, 0, 0 |
| First-hit depth | Translation | 20,272 | 7,110 | 429 | 30 | 8 | 25,810 | 36, 0, 0, 0 |
| First-hit depth | Upright turns + translation | 20,272 | 14,368 | 994 | 3,337 | 291 | 18,552 | 0, 4, 0, 32 |
| Camera + first-hit depth | Translation | 20,272 | 15,847 | 1,252 | 4,925 | 395 | 16,848 | 36, 0, 0, 0 |
| Camera + first-hit depth | Upright turns + translation | 20,272 | 15,847 | 1,252 | 4,925 | 395 | 16,848 | 36, 0, 0, 0 |
| Owner-center depth | Translation | 20,272 | 7,703 | 360 | 45 | 12 | 29,446 | 36, 0, 0, 0 |
| Owner-center depth | Upright turns + translation | 20,272 | 15,508 | 1,201 | 4,715 | 412 | 21,641 | 0, 4, 0, 32 |
| Camera + owner-center depth | Translation | 20,272 | 16,656 | 1,424 | 7,393 | 498 | 19,934 | 36, 0, 0, 0 |
| Camera + owner-center depth | Upright turns + translation | 20,272 | 16,656 | 1,424 | 7,393 | 498 | 19,934 | 36, 0, 0, 0 |
| Camera + exact owner center | Translation | 20,272 | 17,645 | 1,583 | 17,617 | 1,583 | 11,580 | 36, 0, 0, 0 |
| Camera + exact owner center | Upright turns + translation | 20,272 | 17,645 | 1,583 | 17,617 | 1,583 | 11,580 | 36, 0, 0, 0 |
| V1 product RGB reader | Translation | 20,272 | 4,749 | 160 | 23 | 2 | 29,773 | 36, 0, 0, 0 |
| V1 product RGB reader | Upright turns + translation | 20,272 | 6,154 | 242 | 119 | 13 | 28,368 | 0, 0, 6, 30 |
| V2 native-detail reader, epoch 10 | Translation | 20,272 | 8,172 | 2,376 | 133 | 52 | 21,275 | 36, 0, 0, 0 |
| V2 native-detail reader, epoch 10 | Upright turns + translation | 20,272 | 8,174 | 2,374 | 134 | 53 | 21,273 | 35, 1, 0, 0 |

## Decorative detail

| Geometry | Alignment | Visible | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras | Chosen turns (0°, +90°, −90°, 180°) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Historical source | Translation | 20,498 | 5,046 | 232 | 25 | 1 | 39,370 | 36, 0, 0, 0 |
| Historical source | Upright turns + translation | 20,498 | 7,661 | 656 | 670 | 49 | 36,755 | 0, 4, 0, 32 |
| Recorded camera | Translation | 20,498 | 7,460 | 640 | 746 | 56 | 36,901 | 36, 0, 0, 0 |
| Recorded camera | Upright turns + translation | 20,498 | 7,501 | 629 | 740 | 56 | 36,860 | 33, 3, 0, 0 |
| First-hit depth | Translation | 20,498 | 7,120 | 417 | 27 | 1 | 26,594 | 36, 0, 0, 0 |
| First-hit depth | Upright turns + translation | 20,498 | 14,562 | 994 | 3,295 | 261 | 19,152 | 0, 4, 0, 32 |
| Camera + first-hit depth | Translation | 20,498 | 15,931 | 1,176 | 4,938 | 393 | 17,688 | 36, 0, 0, 0 |
| Camera + first-hit depth | Upright turns + translation | 20,498 | 15,931 | 1,176 | 4,938 | 393 | 17,688 | 36, 0, 0, 0 |
| Owner-center depth | Translation | 20,498 | 7,801 | 340 | 36 | 7 | 30,336 | 36, 0, 0, 0 |
| Owner-center depth | Upright turns + translation | 20,498 | 15,769 | 1,226 | 4,421 | 385 | 22,368 | 0, 4, 0, 32 |
| Camera + owner-center depth | Translation | 20,498 | 16,789 | 1,307 | 6,746 | 482 | 20,078 | 36, 0, 0, 0 |
| Camera + owner-center depth | Upright turns + translation | 20,498 | 16,789 | 1,307 | 6,746 | 482 | 20,078 | 36, 0, 0, 0 |
| Camera + exact owner center | Translation | 20,498 | 17,876 | 1,473 | 17,861 | 1,473 | 11,770 | 36, 0, 0, 0 |
| Camera + exact owner center | Upright turns + translation | 20,498 | 17,876 | 1,473 | 17,861 | 1,473 | 11,770 | 36, 0, 0, 0 |
| V1 product RGB reader | Translation | 20,498 | 4,931 | 153 | 18 | 2 | 30,436 | 36, 0, 0, 0 |
| V1 product RGB reader | Upright turns + translation | 20,498 | 6,365 | 186 | 98 | 4 | 29,002 | 0, 0, 6, 30 |
| V2 native-detail reader, epoch 10 | Translation | 20,498 | 8,490 | 2,274 | 141 | 45 | 22,289 | 36, 0, 0, 0 |
| V2 native-detail reader, epoch 10 | Upright turns + translation | 20,498 | 8,492 | 2,277 | 138 | 46 | 22,287 | 35, 1, 0, 0 |

The original geometry report preserves its translation-only numbers. This reference-assisted check measures sensitivity to upright heading under the same rule for each arm.

For the hybrid geometry arms, allowing source heading reduces the recorded-camera advantage from 2,641 to 363 photographed positions. Substituting first-hit depth raises the source from 2,329 to 9,663 photographed positions under the upright rule. Recorded camera with first-hit depth reaches 14,660. The corresponding owner-center-depth counts are 13,509 with source camera and 22,249 with recorded camera. Exact center correspondence reaches 52,171. Camera and depth still matter jointly after the discrete compass correction.

The scorer verified 1,728 saved build files and reproduced the translation-only metrics in every row. It completed in 42.14 seconds on the CPU. The hybrid geometry rows keep the parent alignment to isolate the effect of filtering. Compare the five complete pipelines separately under [emitted-build alignment](YAW_PIPELINE.md).

[Compact results and input fingerprints](yaw-full-summary.json)
