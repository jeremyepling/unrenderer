# Wider camera search and a source texture ruler

The preceding [Front 100 transfer](../front100-pretrained-transfer/RUN.md) improved camera orientation with MoGe, but 23 of 24 refinements hit a pitch limit. More than 81% of true visible block centers were beyond the learned depth calibration's far end. Supplying both true rotation and true center depth raised correctly placed photographed owners from 105 to 10,089. This hour tests two screenshot-only changes to those measured bottlenecks.

## Frozen comparison

- Use [24 new archived layouts](../../datasets/front100-ruler/full-noon.json), two per family among 12 nonsealed Front 100 train and validation families. Select the lowest salted frame-ID hashes after excluding all layouts in the previous Front 100 panel and the eight earlier targeted nonsealed cases. These are new layouts within repeated archive families. They are outside the original reader fitting families and do not constitute new-family confirmation relative to the last Front 100 round.
- The baseline uses the same frozen MoGe orientation search, depth model and affine conversion as the prior experiment. The wider bank keeps every old orientation, adds yaw offsets from −30° to +30° and absolute pitch from −12° to +44°, and retains the original score, profiles and minimum evidence margin. The ruler tests projected one-block texture geometry as a metric depth anchor in camera coordinates. A ruler abstention keeps the exact incumbent depth field.
- Run baseline, wider pose alone, ruler alone and both. Pose selection and the ruler depth field are computed independently from source evidence. All four arms share the V2 foreground, confidence and material logits and V4 camera-space center rays. The decoder and registration policy are unchanged. The score permits an arbitrary whole-build translation and also compares a common source-ranked output count with each arm's unfiltered translation fixed.
- First measure actual photographed blocks placed and named at their own coordinates. Report ordinary and common-count results, misses, extras, camera error, depth error and gains or losses by family. Count every geometry abstention in its arm. Record acceptance and error on the accepted subset separately. Keep source-only results distinct from all reference diagnostics.

Snapshot SHA-256 `83b91b130c77d0d22c34562108e367ef18fcf807d81ad8442a9836235251149a`.

The hour uses archived RGB, saved model checkpoints and local CPU inference. It does not access sealed examples or open Minecraft.
