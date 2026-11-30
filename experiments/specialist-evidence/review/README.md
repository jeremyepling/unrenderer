# Mark up 16 reconstruction examples

Review any subset. For a quick pass, start with **R05** for a grid anchor, **R04** for darkness versus depth, **R02** for material, or **R15** for an error the assembled build should avoid. Open the panel, then mark a copy of the linked **clean RGB**. A rough circle, ruler line, arrow or short note is enough. Put the case ID in the filename or reply, such as `R05 roof-step.jpg`.

Every clean RGB is an unmarked 1440 × 900 copy. The dashed box on a panel gives a starting region, and the tables list its corners in the original image. The origin is the top-left pixel. Marks anywhere on the source are welcome. The [frame manifest](manifest.json) ties each case to its full frame ID, split, original RGB hash and score.

You can also send a voice note or text description with the case ID and a landmark. For example, name the bottom-left joint or the first upright from the left. [R01 builder feedback](R01-feedback.md) · [R02 builder feedback](R02-feedback.md)

![R02 shows the observed RGB, bank geometry, joint geometry and material candidates, and what survived affine decoding.](R02-panels.jpg)

The geometry and joint candidates use all six frozen geometry arms at one affine score-time translation. Aqua marks photographed owners with a patch offering their correct XYZ. Gold requires the same patch to offer the correct XYZ and an ID in its first three. Green shows actual affine winners with the exact photographed owner and top-1 ID. Magenta dots show the supporting input patches of affine winners that scored as extra, with a total on each panel. These are reference-scored overlays. The saved run has no actual 3D extra projection or explicit edge or ruler output.

## Where to anchor geometry

These marks would help choose what to measure from a screenshot when the source bank misses an exact position. Show one line or corner you would trust and where you would stop carrying it across a depth step.

| Case | Focus box in native pixels | Builder prompt |
| --- | --- | --- |
| **R01** Screen wall · [panel](R01-panels.jpg) · [clean RGB](R01-source.jpg) | `(659, 221)` to `(999, 481)` | Draw the line that best sets the spacing of the front white uprights. Mark the point where the uprights meet the horizontal beam if that join is more useful than either edge alone. |
| **R05** Offset span · [panel](R05-panels.jpg) · [clean RGB](R05-source.jpg) | `(399, 120)` to `(739, 380)` | Mark where the near roof beam meets the central pier. Show where a ruler from that beam should stop before the lower beam to the left. |
| **R06** Open belfry · [panel](R06-panels.jpg) · [clean RGB](R06-source.jpg) | `(521, 422)` to `(861, 682)` | Circle one real exposed end on the brown vertical stack or one gap you would preserve. Which edge best fixes the depth of the green wall behind it? |
| **R07** Log cabin stoop · [panel](R07-panels.jpg) · [clean RGB](R07-source.jpg) | `(545, 542)` to `(885, 802)` | Draw a short line along the stair edge you would use to count treads. Mark the contact that pins the stoop to the recessed doorway. |
| **R08** Hip roof · [panel](R08-panels.jpg) · [clean RGB](R08-source.jpg) | `(818, 66)` to `(1158, 326)` | Mark one roof tier you can count reliably and the break where you would move the count to the next tier. |

## Which face carries the material

These marks would help design a face selector that recognizes a block on the same geometry. Circle one clear patch you would sample. If another face is a better clue, an arrow to it is enough.

| Case | Focus box in native pixels | Builder prompt |
| --- | --- | --- |
| **R02** Split doorway · [panel](R02-panels.jpg) · [clean RGB](R02-source.jpg) | `(789, 325)` to `(1129, 585)` | Circle the clearest material patch on the right back wall or its exposed edge. If the thin right sliver reads as a different surface, trace the boundary. |
| **R11** Staggered monuments · [panel](R11-panels.jpg) · [clean RGB](R11-source.jpg) | `(841, 213)` to `(1181, 473)` | Compare the right post’s cap with its shaft. Circle the face that best identifies the block and note which other face, if any, should share that ID. |
| **R12** Market court · [panel](R12-panels.jpg) · [clean RGB](R12-source.jpg) | `(580, 532)` to `(920, 792)` | Choose one exposed timber end or side that gives the clearest texture clue. Show which neighboring dark patches belong to a separate piece. |
| **R13** Zigzag wall · [panel](R13-panels.jpg) · [clean RGB](R13-source.jpg) | `(389, 204)` to `(729, 464)` | Trace the corner where the wall turns. Circle a face that best tells whether the same material continues around it. |
| **R14** Staggered pavilions · [panel](R14-panels.jpg) · [clean RGB](R14-source.jpg) | `(422, 326)` to `(762, 586)` | In the left bay, mark the timber or wall patch you would trust most for naming the block. If the roof or corner trim is more diagnostic, point to that face. |

## Which depth breaks depend on a shadow

These marks would help distinguish an independently visible depth change from a lighting change. The gain and regression are saved counts for the whole frame. The marked regions show the reference-scored bank or affine evidence for discussion.

| Case | Focus box in native pixels | Builder prompt |
| --- | --- | --- |
| **R03** Corner pavilion, verifier gained eight exact owner IDs · [panel](R03-panels.jpg) · [clean RGB](R03-source.jpg) | `(903, 249)` to `(1243, 509)` | Trace the join where the right panel meets the front post. Which visible contact tells you whether the right panel sits behind or beside the post? |
| **R04** Recessed loggia, verifier lost three exact owner IDs · [panel](R04-panels.jpg) · [clean RGB](R04-source.jpg) | `(656, 303)` to `(996, 563)` | Trace one genuine edge of a recess and circle one dark area caused mainly by lighting. Which edge should separate the center pier from the farther wall? |

## Which visible relationship should the build preserve

Use these cases to identify a protection rule before comparing material ranks or swapping occupied cells. Mark the small relationship you expect to survive an otherwise plausible reconstruction.

| Case | Focus box in native pixels | Builder prompt |
| --- | --- | --- |
| **R09** Cross gable · [panel](R09-panels.jpg) · [clean RGB](R09-source.jpg) | `(327, 87)` to `(667, 347)` | Mark the green roof edge or the open notch beside it that should survive a change in the generated roof. How would you tell a missing tier from an intentional opening? |
| **R10** Offset piers · [panel](R10-panels.jpg) · [clean RGB](R10-source.jpg) | `(499, 99)` to `(839, 359)` | Mark the contact between the front pier and the backing face that a build must preserve. Show where the two piers should read as separate faces. |
| **R15** Cantilever balcony · [panel](R15-panels.jpg) · [clean RGB](R15-source.jpg) | `(752, 474)` to `(1092, 734)` | Draw the underside edge you would keep above the right bay. If an extra block would close the gap there, circle the part of the opening that must stay visible. |
| **R16** Covered bridge · [panel](R16-panels.jpg) · [clean RGB](R16-source.jpg) | `(480, 388)` to `(820, 648)` | Trace one continuous support and mark the adjoining air gap. Which visible segment would you keep fixed if the candidate rows disagree? |

## Record feedback

An annotated copy and a sentence are enough. Record the case ID, region, what you see, and what an algorithm should test. For example, `R05, beam/pier join, the lower beam sits behind the tall one, carry the grid only along the upper beam`. Keep these views as review evidence and test changes inspired by the marks on different examples.

The portfolio selects the two fixed comparison frames plus one view per remaining family. It draws on eight primary and eight secondary families, using both near-frontal and left views and the saved scores for gains, regressions, low and high geometry coverage, shortlist yield, and decoded retention. It is a diagnostic selection. No new fitting or prediction was run.

The raw PNGs remain in the fixture library at `D:/MinecraftDatasets/visible-block-training-v1/frames/<frame ID>/rgb.png`. To reproduce the cards from the private audit artifacts, run the saved portfolio renderer in the project’s PyTorch environment.

```powershell
$env:PYTHONPATH = 'src;.'
$torch = '../../minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
& $torch -m evaluation.specialist_review_portfolio --root D:/MinecraftDatasets/visible-block-training-v1 --audit runs/candidate-audit-01 --verifier runs/candidate-verifier-01/scores.json --out runs/candidate-portfolio-replay
```
