# Realistic V2 training pilot

All held-out comparisons use the same 108 V2 images and their first-hit visible labels. Each output receives the historical coordinate-overlap translation independently. Each checkpoint reads only RGB. V2 readers trained on all three detail tiers together.

The archived RGB reader is the learned baseline from the old dataset's product camera and texture comparison. It used 1,920 updates across 48 V1 images and an explicitly seeded shuffle. The V2 native-detail fit uses the same architecture and supervised targets, with 2,880 updates across 288 V2 images. The comparison reflects changes in training data, vocabulary, shuffle and update budget.

This run compares the learned RGB readers and their independent block vote decoder.

## Held-out families

### All tiers

108 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 product RGB reader | 59868 | 103990 | 14078 | 62 | 532 | 8 | 45790 | 89912 | 17.18% | 0.65% | 35990 | 0 |
| V2 native-detail reader, epoch 10 | 59868 | 89324 | 24164 | 405 | 7025 | 143 | 35704 | 65160 | 32.39% | 9.42% | 17618 | 0 |

### Full-cube construction

36 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 product RGB reader | 19098 | 34101 | 4398 | 21 | 219 | 4 | 14700 | 29703 | 16.53% | 0.82% | 11044 | 0 |
| V2 native-detail reader, epoch 10 | 19098 | 29098 | 7502 | 131 | 2375 | 46 | 11596 | 21596 | 31.13% | 9.86% | 5956 | 0 |

### Structural detail

36 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 product RGB reader | 20272 | 34522 | 4749 | 23 | 160 | 2 | 15523 | 29773 | 17.33% | 0.58% | 12338 | 0 |
| V2 native-detail reader, epoch 10 | 20272 | 29447 | 8172 | 133 | 2376 | 52 | 12100 | 21275 | 32.87% | 9.56% | 5854 | 0 |

### Decorative detail

36 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 product RGB reader | 20498 | 35367 | 4931 | 18 | 153 | 2 | 15567 | 30436 | 17.65% | 0.55% | 12608 | 0 |
| V2 native-detail reader, epoch 10 | 20498 | 30779 | 8490 | 141 | 2274 | 45 | 12008 | 22289 | 33.11% | 8.87% | 5808 | 0 |

### IDs in both checkpoint vocabularies

This subset counts visible reference blocks whose IDs both readers can emit. It uses the same complete builds and translations as the primary comparison.

| Tier | Reader | Visible blocks in both vocabularies | Correct positions | Correct ID at position | Photographed owner and ID |
|---|---|---:|---:|---:|---:|
| All tiers | V1 product RGB reader | 11662 | 2746 | 308 | 0 |
| All tiers | V2 native-detail reader, epoch 10 | 11662 | 4634 | 708 | 27 |
| Full-cube construction | V1 product RGB reader | 3950 | 877 | 126 | 0 |
| Full-cube construction | V2 native-detail reader, epoch 10 | 3950 | 1480 | 271 | 9 |
| Structural detail | V1 product RGB reader | 3850 | 938 | 75 | 0 |
| Structural detail | V2 native-detail reader, epoch 10 | 3850 | 1581 | 227 | 8 |
| Decorative detail | V1 product RGB reader | 3862 | 931 | 107 | 0 |
| Decorative detail | V2 native-detail reader, epoch 10 | 3862 | 1573 | 210 | 10 |

### Intermediate checkpoints

Epoch 1 and 5 are progress checks on the same held-out frames. The epoch 10 comparison was fixed before scoring.

#### All tiers

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 native-detail reader, epoch 1 | 59868 | 26213 | 9316 | 136 | 1400 | 2 | 50552 | 16897 | 21.64% | 3.25% | 17618 | 0 |
| V2 native-detail reader, epoch 5 | 59868 | 61785 | 19048 | 359 | 4846 | 71 | 40820 | 42737 | 31.32% | 7.97% | 17618 | 0 |

#### Full-cube construction

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 native-detail reader, epoch 1 | 19098 | 8010 | 2715 | 32 | 437 | 0 | 16383 | 5295 | 20.03% | 3.22% | 5956 | 0 |
| V2 native-detail reader, epoch 5 | 19098 | 20299 | 5821 | 108 | 1641 | 26 | 13277 | 14478 | 29.55% | 8.33% | 5956 | 0 |

#### Structural detail

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 native-detail reader, epoch 1 | 20272 | 8418 | 3084 | 46 | 477 | 1 | 17188 | 5334 | 21.50% | 3.33% | 5854 | 0 |
| V2 native-detail reader, epoch 5 | 20272 | 20308 | 6452 | 123 | 1599 | 29 | 13820 | 13856 | 31.80% | 7.88% | 5854 | 0 |

#### Decorative detail

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 native-detail reader, epoch 1 | 20498 | 9785 | 3517 | 58 | 486 | 1 | 16981 | 6268 | 23.23% | 3.21% | 5808 | 0 |
| V2 native-detail reader, epoch 5 | 20498 | 21178 | 6775 | 128 | 1606 | 16 | 13723 | 14403 | 32.51% | 7.71% | 5808 | 0 |

### Placement changes and shapes on all tiers

| Comparison | Positions gained / lost | Correct IDs gained / lost | Photographed exact IDs gained / lost | Extras added / removed |
|---|---:|---:|---:|---:|
| V1 product RGB reader → V2 native-detail reader, epoch 10 | 15917 / 5831 | 6978 / 485 | 143 / 8 | 50803 / 75555 |

| Shape | Reader | Visible blocks | Correct positions | Correct ID at position | Photographed owner and ID | Misses | Extras of predicted shape |
|---|---|---:|---:|---:|---:|---:|---:|
| full cubes | V1 product RGB reader | 55932 | 13024 | 532 | 8 | 42908 | 53513 |
| full cubes | V2 native-detail reader, epoch 10 | 55932 | 22506 | 7017 | 143 | 33426 | 50622 |
| slabs | V1 product RGB reader | 2720 | 614 | 0 | 0 | 2106 | 0 |
| slabs | V2 native-detail reader, epoch 10 | 2720 | 854 | 6 | 0 | 1866 | 0 |
| stairs | V1 product RGB reader | 196 | 73 | 0 | 0 | 123 | 0 |
| stairs | V2 native-detail reader, epoch 10 | 196 | 152 | 0 | 0 | 44 | 10582 |
| doors and trapdoors | V1 product RGB reader | 100 | 60 | 0 | 0 | 40 | 0 |
| doors and trapdoors | V2 native-detail reader, epoch 10 | 100 | 86 | 0 | 0 | 14 | 2 |
| fences and gates | V1 product RGB reader | 652 | 214 | 0 | 0 | 438 | 11 |
| fences and gates | V2 native-detail reader, epoch 10 | 652 | 424 | 2 | 0 | 228 | 59 |
| panes and thin blocks | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 0 |
| panes and thin blocks | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| other partial shapes | V1 product RGB reader | 268 | 93 | 0 | 0 | 175 | 0 |
| other partial shapes | V2 native-detail reader, epoch 10 | 268 | 142 | 0 | 0 | 126 | 25 |
| unresolved | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 36388 |
| unresolved | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 3870 |

### Placement changes and shapes on full-cube construction

| Comparison | Positions gained / lost | Correct IDs gained / lost | Photographed exact IDs gained / lost | Extras added / removed |
|---|---:|---:|---:|---:|
| V1 product RGB reader → V2 native-detail reader, epoch 10 | 5029 / 1925 | 2354 / 198 | 46 / 4 | 17146 / 25253 |

| Shape | Reader | Visible blocks | Correct positions | Correct ID at position | Photographed owner and ID | Misses | Extras of predicted shape |
|---|---|---:|---:|---:|---:|---:|---:|
| full cubes | V1 product RGB reader | 19098 | 4398 | 219 | 4 | 14700 | 17787 |
| full cubes | V2 native-detail reader, epoch 10 | 19098 | 7502 | 2375 | 46 | 11596 | 16746 |
| slabs | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 0 |
| slabs | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| stairs | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 0 |
| stairs | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 3539 |
| doors and trapdoors | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 0 |
| doors and trapdoors | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| fences and gates | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 3 |
| fences and gates | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 15 |
| panes and thin blocks | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 0 |
| panes and thin blocks | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| other partial shapes | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 0 |
| other partial shapes | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 6 |
| unresolved | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 11913 |
| unresolved | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 1290 |

### Placement changes and shapes on structural detail

| Comparison | Positions gained / lost | Correct IDs gained / lost | Photographed exact IDs gained / lost | Extras added / removed |
|---|---:|---:|---:|---:|
| V1 product RGB reader → V2 native-detail reader, epoch 10 | 5347 / 1924 | 2366 / 150 | 52 / 2 | 16594 / 25092 |

| Shape | Reader | Visible blocks | Correct positions | Correct ID at position | Photographed owner and ID | Misses | Extras of predicted shape |
|---|---|---:|---:|---:|---:|---:|---:|
| full cubes | V1 product RGB reader | 18432 | 4264 | 160 | 2 | 14168 | 17672 |
| full cubes | V2 native-detail reader, epoch 10 | 18432 | 7422 | 2371 | 52 | 11010 | 16603 |
| slabs | V1 product RGB reader | 1360 | 308 | 0 | 0 | 1052 | 0 |
| slabs | V2 native-detail reader, epoch 10 | 1360 | 425 | 3 | 0 | 935 | 0 |
| stairs | V1 product RGB reader | 98 | 36 | 0 | 0 | 62 | 0 |
| stairs | V2 native-detail reader, epoch 10 | 98 | 77 | 0 | 0 | 21 | 3425 |
| doors and trapdoors | V1 product RGB reader | 50 | 30 | 0 | 0 | 20 | 0 |
| doors and trapdoors | V2 native-detail reader, epoch 10 | 50 | 41 | 0 | 0 | 9 | 1 |
| fences and gates | V1 product RGB reader | 326 | 109 | 0 | 0 | 217 | 3 |
| fences and gates | V2 native-detail reader, epoch 10 | 326 | 201 | 2 | 0 | 125 | 32 |
| panes and thin blocks | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 0 |
| panes and thin blocks | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| other partial shapes | V1 product RGB reader | 6 | 2 | 0 | 0 | 4 | 0 |
| other partial shapes | V2 native-detail reader, epoch 10 | 6 | 6 | 0 | 0 | 0 | 9 |
| unresolved | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 12098 |
| unresolved | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 1205 |

### Placement changes and shapes on decorative detail

| Comparison | Positions gained / lost | Correct IDs gained / lost | Photographed exact IDs gained / lost | Extras added / removed |
|---|---:|---:|---:|---:|
| V1 product RGB reader → V2 native-detail reader, epoch 10 | 5541 / 1982 | 2258 / 137 | 45 / 2 | 17063 / 25210 |

| Shape | Reader | Visible blocks | Correct positions | Correct ID at position | Photographed owner and ID | Misses | Extras of predicted shape |
|---|---|---:|---:|---:|---:|---:|---:|
| full cubes | V1 product RGB reader | 18402 | 4362 | 153 | 2 | 14040 | 18054 |
| full cubes | V2 native-detail reader, epoch 10 | 18402 | 7582 | 2271 | 45 | 10820 | 17273 |
| slabs | V1 product RGB reader | 1360 | 306 | 0 | 0 | 1054 | 0 |
| slabs | V2 native-detail reader, epoch 10 | 1360 | 429 | 3 | 0 | 931 | 0 |
| stairs | V1 product RGB reader | 98 | 37 | 0 | 0 | 61 | 0 |
| stairs | V2 native-detail reader, epoch 10 | 98 | 75 | 0 | 0 | 23 | 3618 |
| doors and trapdoors | V1 product RGB reader | 50 | 30 | 0 | 0 | 20 | 0 |
| doors and trapdoors | V2 native-detail reader, epoch 10 | 50 | 45 | 0 | 0 | 5 | 1 |
| fences and gates | V1 product RGB reader | 326 | 105 | 0 | 0 | 221 | 5 |
| fences and gates | V2 native-detail reader, epoch 10 | 326 | 223 | 0 | 0 | 103 | 12 |
| panes and thin blocks | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 0 |
| panes and thin blocks | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| other partial shapes | V1 product RGB reader | 262 | 91 | 0 | 0 | 171 | 0 |
| other partial shapes | V2 native-detail reader, epoch 10 | 262 | 136 | 0 | 0 | 126 | 10 |
| unresolved | V1 product RGB reader | 0 | 0 | 0 | 0 | 0 | 12377 |
| unresolved | V2 native-detail reader, epoch 10 | 0 | 0 | 0 | 0 | 0 | 1375 |

## Training-image memorization

Six RGB-hash-selected images from distinct training families per tier. The V2 readers saw these images during fitting.

### All tiers

18 images from 12 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 product RGB reader | 10020 | 16453 | 2357 | 9 | 59 | 2 | 7663 | 14096 | 17.81% | 0.45% | 7345 | 0 |
| V2 native-detail reader, epoch 10 | 10020 | 14202 | 4186 | 104 | 1874 | 73 | 5834 | 10016 | 34.56% | 15.47% | 0 | 0 |

### Full-cube construction

6 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 product RGB reader | 3527 | 4941 | 771 | 2 | 24 | 0 | 2756 | 4170 | 18.21% | 0.57% | 2501 | 0 |
| V2 native-detail reader, epoch 10 | 3527 | 4313 | 1348 | 36 | 668 | 28 | 2179 | 2965 | 34.39% | 17.04% | 0 | 0 |

### Structural detail

6 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 product RGB reader | 3267 | 5899 | 785 | 2 | 31 | 0 | 2482 | 5114 | 17.13% | 0.68% | 2352 | 0 |
| V2 native-detail reader, epoch 10 | 3267 | 5029 | 1408 | 39 | 615 | 24 | 1859 | 3621 | 33.94% | 14.83% | 0 | 0 |

### Decorative detail

6 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 product RGB reader | 3226 | 5613 | 801 | 5 | 4 | 2 | 2425 | 4812 | 18.12% | 0.09% | 2492 | 0 |
| V2 native-detail reader, epoch 10 | 3226 | 4860 | 1430 | 29 | 591 | 21 | 1796 | 3430 | 35.37% | 14.62% | 0 | 0 |

## Historical V1 product results

The archived rows use 36 old images and 10,087 visible reference blocks. The hybrid used fixed filtered output counts and the camera build's translation. Treat these as historical context across cohorts and evaluate the matched V2 results above for the effect of the new fit.

| V1 method | Correct positions | Correct ID at position | Photographed owner and ID | Extras |
|---|---:|---:|---:|---:|
| [V1 product RGB reader](https://github.com/jeremyepling/unrenderer/blob/9309a7c/experiments/product-camera-texture/README.md) | 3154 | 548 | 40 | 16465 |
| [V1 camera, adjacency, pattern/color and additional photographed faces](https://github.com/jeremyepling/unrenderer/blob/b5fd9f1/experiments/product-pattern-and-openings/README.md) | 5847 | 2876 | 800 | 12464 |

The latest face-anchor result measured correctly recovered local face crops. Depth and normals qualified 15 of 60 candidate additions versus 14 of 60 for RGB seams. Its metric covers a different reconstruction stage. [Face crop transfer report](https://github.com/jeremyepling/unrenderer/blob/4497af1/experiments/face-anchor-neighbors/TRANSFER.md)

A photographed position requires the winning sample to belong to the registered block. OOV counts visible blocks with IDs absent from the checkpoint vocabulary. The three construction tiers describe scene versions. Shape groups use evaluated native state and geometry. Generic labels use audited Java 26.3 model shapes when available. Extras use a shape only when the observed reference IDs unambiguously support it. The readers predict block IDs. Slab extras and IDs without a supported shape are unresolved.

On 6 reader-and-image checks, the cached CPU predictor and exact overlap registration reproduced the established CPU path. 6 also had identical CPU and CUDA decoded positions, IDs and winning evidence pixels. See the receipt for build hashes and differences.

## Fixed examples

Two images per tier were selected by RGB SHA-256 before scoring, one image per selected family in each tier.

- Full-cube construction / quartz-modern-villa-t0-angle-front-noon [V1 product RGB reader](quartz-modern-villa-t0-angle-front-noon-0.png) · [V2 native-detail reader, epoch 10](quartz-modern-villa-t0-angle-front-noon-1.png)
- Full-cube construction / sandstone-courtyard-home-t0-angle-front-noon [V1 product RGB reader](sandstone-courtyard-home-t0-angle-front-noon-0.png) · [V2 native-detail reader, epoch 10](sandstone-courtyard-home-t0-angle-front-noon-1.png)
- Structural detail / sandstone-courtyard-home-t1-review-noon [V1 product RGB reader](sandstone-courtyard-home-t1-review-noon-0.png) · [V2 native-detail reader, epoch 10](sandstone-courtyard-home-t1-review-noon-1.png)
- Structural detail / spruce-stables-t1-angle-front-afternoon [V1 product RGB reader](spruce-stables-t1-angle-front-afternoon-0.png) · [V2 native-detail reader, epoch 10](spruce-stables-t1-angle-front-afternoon-1.png)
- Decorative detail / spruce-stables-t2-review-afternoon [V1 product RGB reader](spruce-stables-t2-review-afternoon-0.png) · [V2 native-detail reader, epoch 10](spruce-stables-t2-review-afternoon-1.png)
- Decorative detail / spruce-library-t2-pan-right-afternoon [V1 product RGB reader](spruce-library-t2-pan-right-afternoon-0.png) · [V2 native-detail reader, epoch 10](spruce-library-t2-pan-right-afternoon-1.png)

[Per-frame scores, paired changes and reproducibility receipt](scores.json)
