# Visible-block progress on a fixed panel

Each table uses the same 16 previously held-out screenshots from the native dataset. A photographed position requires a block at the exact relative integer coordinate whose winning patch depicts that block. A named placement additionally requires the exact Minecraft block ID. Extras are output coordinates with no matching visible reference block. One translation applies to each complete build. Tables show natural output counts.

## Primary development fold

4,565 visible reference blocks across eight families.

| Frozen method | Right place and ID | Right place | Extras |
| --- | ---: | ---: | ---: |
| Native RGB | 14 | 55 | 7,153 |
| Camera-relative RGB | 33 | 137 | 7,614 |
| RGB pose and affine depth | 35 | 257 | 9,207 |
| Normal-refined pose and affine depth | 55 | 422 | 8,804 |

## Secondary development fold

5,498 visible reference blocks across eight families.

| Frozen method | Right place and ID | Right place | Extras |
| --- | ---: | ---: | ---: |
| Native RGB | 9 | 43 | 7,504 |
| Camera-relative RGB | 28 | 222 | 7,576 |
| RGB pose and affine depth | 52 | 264 | 8,454 |
| Normal-refined pose and affine depth | 70 | 390 | 8,111 |

These comparisons describe performance on the two familiar development folds. At the original affine translation, the normal-refined arm's named counts fall from 55 to 16 and from 70 to 13. The earlier independent transfer also failed to show a named gain. Keep the panel fixed for tracking and use independent families to assess transfer.

## Withheld native scale panel

24 previously unused layouts in 12 families held out from fitting. Earlier studies used other layouts from these families. These scores use equal output counts and one whole-build translation per arm.

| Frozen method | Right place and ID | Right place | Extras |
| --- | ---: | ---: | ---: |
| Wide pose and affine depth | 121 | 453 | 9,897 |
| Texture-derived intercept | 157 | 676 | 9,699 |
| Texture-derived multiplier | 148 | 734 | 9,432 |

The scale gate accepted 13 views. Eleven abstentions replayed the affine build exactly. At affine's fixed translation, exact photographed IDs were 121, 115 and 109, respectively. The method adds useful scale evidence for reconstruction that can choose a whole-build translation. These results do not establish better fixed placement or transfer to previously unstudied families at longer distances. [Native scale report](NATIVE_SCALE.md)

## See which step lost the answer

![Two screenshots and the reference-scored candidate and build overlays](candidate-owner-panels.png)

The first panel shows the original RGB. The next panels show photographed blocks for which at least one fixed specialist proposes the exact coordinate, blocks also carrying a correct material among the same patch's top three, and photographed blocks retained by the affine build. The colors are a label-assisted audit of screenshot-derived candidates. All candidate builds are fixed before the scorer reads reference labels.

[Open the 16-image review set with clean screenshots and builder prompts](review/README.md).
