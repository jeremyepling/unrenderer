# Upright yaw alignment sensitivity

Minecraft compass heading is ambiguous from a standalone image. The primary geometry comparison uses translation only. This six-image reference-assisted sensitivity check allows four upright rotations about Y and then the same integer translation. It preserves all emitted blocks, IDs, order and winning image samples. The rotation and translation maximize parent-build coordinate overlap, then remain fixed through filtering. Ties prefer 0°, +90°, −90°, then 180°.

## All tiers

| Policy | Visible | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras | Chosen rotation counts (0°, +90°, −90°, 180°) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Source, translation | 3,311 | 829 | 43 | 5 | 0 | 5,366 | 6, 0, 0, 0 |
| Source, upright turns + translation | 3,311 | 1,190 | 80 | 167 | 12 | 5,005 | 0, 1, 0, 5 |
| Recorded camera, translation | 3,311 | 1,180 | 99 | 188 | 21 | 5,011 | 6, 0, 0, 0 |
| Recorded camera, upright turns + translation | 3,311 | 1,195 | 98 | 186 | 21 | 4,996 | 5, 1, 0, 0 |

## Full-cube construction

| Policy | Visible | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras | Chosen rotation counts (0°, +90°, −90°, 180°) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Source, translation | 1,325 | 312 | 0 | 2 | 0 | 1,703 | 2, 0, 0, 0 |
| Source, upright turns + translation | 1,325 | 432 | 15 | 59 | 4 | 1,583 | 0, 0, 0, 2 |
| Recorded camera, translation | 1,325 | 440 | 52 | 58 | 10 | 1,604 | 2, 0, 0, 0 |
| Recorded camera, upright turns + translation | 1,325 | 440 | 52 | 58 | 10 | 1,604 | 2, 0, 0, 0 |

## Structural detail

| Policy | Visible | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras | Chosen rotation counts (0°, +90°, −90°, 180°) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Source, translation | 1,211 | 296 | 14 | 0 | 0 | 1,422 | 2, 0, 0, 0 |
| Source, upright turns + translation | 1,211 | 469 | 34 | 102 | 8 | 1,249 | 0, 1, 0, 1 |
| Recorded camera, translation | 1,211 | 471 | 39 | 102 | 8 | 1,253 | 2, 0, 0, 0 |
| Recorded camera, upright turns + translation | 1,211 | 471 | 39 | 102 | 8 | 1,253 | 2, 0, 0, 0 |

## Decorative detail

| Policy | Visible | Correct positions | Position + ID | Photographed positions | Photographed position + ID | Extras | Chosen rotation counts (0°, +90°, −90°, 180°) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Source, translation | 775 | 221 | 29 | 3 | 0 | 2,241 | 2, 0, 0, 0 |
| Source, upright turns + translation | 775 | 289 | 31 | 6 | 0 | 2,173 | 0, 0, 0, 2 |
| Recorded camera, translation | 775 | 269 | 8 | 28 | 3 | 2,154 | 2, 0, 0, 0 |
| Recorded camera, upright turns + translation | 775 | 284 | 7 | 26 | 3 | 2,139 | 1, 1, 0, 0 |

The source's photographed placements change from 5 to 167 when it receives these upright turns. The recorded-camera build reaches 188 under translation and 186 with the same upright freedom. This is a reference alignment sensitivity check on the fixed panel. It addresses discrete compass ambiguity without supplying camera roll, pitch, metric depth or center correspondences to prediction.

[Per-image candidates and frozen build hashes](yaw-sensitivity.json)
