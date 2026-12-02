# Camera and texture reconstruction on realistic V2

The V1 hybrid uses frozen camera and RGB material heads, predicted depth and normals, and charts found in the supplied screenshot. The three material policies use the same geometry and winning image samples. The grayscale guard and the same-crop broad atlas change names only.

Each hybrid image uses the maximum-overlap translation of its unfiltered multiplier build. The V2 native checkpoint uses its own independently registered build. A photographed position requires the winning source sample to depict that exact registered block. The historical hybrid material catalog contains 57 block IDs.

The experimental broad atlas lets 1,191 IDs compete through the original reduced retrieval beam. It ranks the same admitted crops and uses open RGB patch matching for the same fallback cases. It does not enumerate all sprites or search for additional faces.

Shared-vocabulary rows use the intersection of the 57-ID historical catalog and the V2 native checkpoint vocabulary. Broad-atlas OOV counts use its own catalog.

## All tiers

108 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 native-detail reader, epoch 10 | 59868 | 89324 | 24164 | 405 | 7025 | 143 | 35704 | 65160 | 32.39% | 9.42% | 17618 | 0 |
| V1 hybrid multiplier, before filtering | 59868 | 161546 | 16170 | 63 | 731 | 4 | 43698 | 145376 | 14.61% | 0.66% | 35990 | 0 |
| V1 hybrid, extra faces | 59868 | 129276 | 14706 | 58 | 1022 | 5 | 45162 | 114570 | 15.55% | 1.08% | 35990 | 0 |
| V1 hybrid, extra faces + grayscale guard | 59868 | 129276 | 14706 | 58 | 1016 | 6 | 45162 | 114570 | 15.55% | 1.07% | 35990 | 0 |
| V1 hybrid, same-crop broad atlas | 59868 | 129276 | 14706 | 58 | 273 | 1 | 45162 | 114570 | 15.55% | 0.29% | 0 | 0 |

Source charts 422, multiplier accepted 36 times, original chart crops 8585, alternate crops 1178, and patch fallback 119513.

## Full-cube construction

36 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 native-detail reader, epoch 10 | 19098 | 29098 | 7502 | 131 | 2375 | 46 | 11596 | 21596 | 31.13% | 9.86% | 5956 | 0 |
| V1 hybrid multiplier, before filtering | 19098 | 51986 | 5107 | 14 | 255 | 2 | 13991 | 46879 | 14.37% | 0.72% | 11044 | 0 |
| V1 hybrid, extra faces | 19098 | 41601 | 4716 | 13 | 351 | 1 | 14382 | 36885 | 15.54% | 1.16% | 11044 | 0 |
| V1 hybrid, extra faces + grayscale guard | 19098 | 41601 | 4716 | 13 | 347 | 1 | 14382 | 36885 | 15.54% | 1.14% | 11044 | 0 |
| V1 hybrid, same-crop broad atlas | 19098 | 41601 | 4716 | 13 | 96 | 0 | 14382 | 36885 | 15.54% | 0.32% | 0 | 0 |

Source charts 196, multiplier accepted 11 times, original chart crops 3350, alternate crops 467, and patch fallback 37784.

## Structural detail

36 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 native-detail reader, epoch 10 | 20272 | 29447 | 8172 | 133 | 2376 | 52 | 12100 | 21275 | 32.87% | 9.56% | 5854 | 0 |
| V1 hybrid multiplier, before filtering | 20272 | 54058 | 5474 | 22 | 223 | 1 | 14798 | 48584 | 14.73% | 0.60% | 12338 | 0 |
| V1 hybrid, extra faces | 20272 | 43259 | 4944 | 20 | 263 | 1 | 15328 | 38315 | 15.56% | 0.83% | 12338 | 0 |
| V1 hybrid, extra faces + grayscale guard | 20272 | 43259 | 4944 | 20 | 270 | 2 | 15328 | 38315 | 15.56% | 0.85% | 12338 | 0 |
| V1 hybrid, same-crop broad atlas | 20272 | 43259 | 4944 | 20 | 49 | 1 | 15328 | 38315 | 15.56% | 0.15% | 0 | 0 |

Source charts 126, multiplier accepted 12 times, original chart crops 2657, alternate crops 316, and patch fallback 40286.

## Decorative detail

36 images from 6 families.

| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 native-detail reader, epoch 10 | 20498 | 30779 | 8490 | 141 | 2274 | 45 | 12008 | 22289 | 33.11% | 8.87% | 5808 | 0 |
| V1 hybrid multiplier, before filtering | 20498 | 55502 | 5589 | 27 | 253 | 1 | 14909 | 49913 | 14.71% | 0.67% | 12608 | 0 |
| V1 hybrid, extra faces | 20498 | 44416 | 5046 | 25 | 408 | 3 | 15452 | 39370 | 15.55% | 1.26% | 12608 | 0 |
| V1 hybrid, extra faces + grayscale guard | 20498 | 44416 | 5046 | 25 | 399 | 3 | 15452 | 39370 | 15.55% | 1.23% | 12608 | 0 |
| V1 hybrid, same-crop broad atlas | 20498 | 44416 | 5046 | 25 | 128 | 0 | 15452 | 39370 | 15.55% | 0.39% | 0 | 0 |

Source charts 100, multiplier accepted 13 times, original chart crops 2578, alternate crops 395, and patch fallback 41443.

[Machine-readable tier, shape, and paired scores](hybrid-summary.json)
