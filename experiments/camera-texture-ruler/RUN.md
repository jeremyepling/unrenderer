# Wider camera search and a source texture ruler

The preceding [Front 100 transfer](../front100-pretrained-transfer/RUN.md) improved camera orientation with MoGe, but 23 of 24 refinements hit a pitch limit. More than 81% of true visible block centers were beyond the learned depth calibration's far end. Supplying both true rotation and true center depth raised correctly placed photographed owners from 105 to 10,089. This hour tests two screenshot-only changes to those measured bottlenecks.

## Frozen comparison

- Use [24 new archived layouts](../../datasets/front100-ruler/full-noon.json), two per family among 12 nonsealed Front 100 train and validation families. Select the lowest salted frame-ID hashes after excluding all layouts in the previous Front 100 panel and the eight earlier targeted nonsealed cases. These are new layouts within repeated archive families. They are outside the original reader fitting families and do not constitute new-family confirmation relative to the last Front 100 round.
- The baseline uses the same frozen MoGe orientation search, depth model and affine conversion as the prior experiment. The wider bank keeps every old orientation, adds yaw offsets from −30° to +30° and absolute pitch from −12° to +44°, and retains the original score, profiles and minimum evidence margin. The ruler tests projected one-block texture geometry as a metric depth anchor in camera coordinates. A ruler abstention keeps the exact incumbent depth field.
- Run baseline, wider pose alone, ruler alone and both. Pose selection and the ruler depth field are computed independently from source evidence. All four arms share the V2 foreground, confidence and material logits and V4 camera-space center rays. The decoder and registration policy are unchanged. The score permits an arbitrary whole-build translation and also compares a common source-ranked output count with each arm's unfiltered translation fixed.
- First measure actual photographed blocks placed and named at their own coordinates. Report ordinary and common-count results, misses, extras, camera error, depth error and gains or losses by family. Count every geometry abstention in its arm. Record acceptance and error on the accepted subset separately. Keep source-only results distinct from all reference diagnostics.

Snapshot SHA-256 `83b91b130c77d0d22c34562108e367ef18fcf807d81ad8442a9836235251149a`.

The hour uses archived RGB, saved model checkpoints and local CPU inference. It does not access sealed examples or open Minecraft.

Older ruler trials show why the gate matters. A whole-sprite atlas could strongly match a grid at twice the correct pitch with zero exact face IDs, and a forced ruler recovered scored coordinates without recovering the corresponding photographed owners. The present test measures absolute metric error, acceptance, and decoded photographic ownership separately. [Archived boundary and harmonic measurements](https://github.com/jeremyepling/minecraft-image-reconstruction/blob/experiment/floating-boundary-atlas-rulers/benchmark/reviews/floating-boundary-atlas-rulers/README.md)

## Checkpoint 1: widen the pose search

Measured on the 24 new layouts with the original affine depth. The wider bank supplied the selected pose in 23 images, and 23 images had lower rotation error. Median geodesic error fell from **14.70° to 3.48°** and mean error from 15.41° to 3.84°. Mean absolute yaw error fell from 9.32° to 2.86° and pitch error from 10.13° to 2.01°. These are comparisons with archived reference poses after screenshot-only selection.

| Scoring | Pose | Visible coordinate hits | Missing coordinates | Extras | Photographed owners placed | Photographed owners placed with the right ID |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Legacy | 3,383 | 39,634 | 11,233 | 145 | 10 |
| Ordinary | Wide | 4,179 | 38,838 | 9,772 | 206 | 15 |
| Equal outputs per image | Legacy | 3,300 | 39,717 | 10,596 | 144 | 10 |
| Equal outputs per image | Wide | 4,175 | 38,842 | 9,721 | 206 | 15 |

There are 43,017 visible reference coordinates. Ordinary position F1 rose from 11.74% to 14.67%. Ordinary coordinate intersections kept 1,860 previous hits, lost 1,523 and gained 2,319. Photographic ownership requires the source pixels that actually depict an owner to place that same block. By that criterion, the wide arm kept 42 previously placed owners, lost 103 and gained 164. It kept two of ten photographed correctly typed owners, lost eight and gained thirteen. Every family emitted fewer ordinary extras, but only six families gained photographed owner placements, five lost them, and one was even. Removing skybridge changes the pooled correctly typed gain from +5 to −1. The two validation families jointly moved from seven to six correctly placed owners and from three to two correctly typed owners.

The legacy depth field covered 40,498 photographed owners. Mean absolute center-depth error was **41.72 blocks**, signed error was −41.49 blocks and 124 owners were within half a block. Improving orientation made the geometry control more useful for testing depth and did not establish an improvement in exact typed reconstruction across families. [Per-frame scores](pose-only.json) · [unchanged source-cache provenance](cache.receipt.json)

The independent Astra Medium checkpoint favored a narrow two-scalar reference replay while source charts finished. It asked whether a scalar restores nearby ordering and reduces far-range error, whether the same owner improvements survive a common prediction budget, and whether benefits hold across families. It also favored checking whether reference targets can round-trip on the four fitting images before concluding that weak fitting was a capacity or optimizer problem. [Pilot fit audit](PILOT_FIT.md) · [Strategic assessment](STRATEGY.md)
