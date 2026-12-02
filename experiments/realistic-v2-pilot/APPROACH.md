# Which approach is being compared?

The latest reconstruction experiments go beyond the native RGB reader. The reader is a small learned component and a useful control. Re-training it on V2 does not reproduce the later camera, texture, and assembly improvements.

## Native RGB control

```text
Screenshot → learned material / coordinate / ownership outputs
           → choose one winning vote per integer position → blocks
```

The completed V2 fit changes the training data, vocabulary and optimizer exposure for this component. Its result measures that component, not the complete hybrid approach. “RGB” names its image input; it does not mean that the other approach ignores the screenshot's colors.

## Later camera-and-texture approach

```text
Screenshot ─┬→ saved camera / depth / normal predictions ─┐
            ├→ texture-supported surface grids / rulers ├→ candidate positions
            └→ saved material / foreground predictions ─┘
                                                        ↓
                                      support and neighbor-based selection
                                                        ↓
                                  chart crops, including an additional face
                                                        ↓
                                      pattern-and-color atlas matching
                                                        ↓
                                                      blocks
```

These are learned and deterministic components cooperating. The historical implementation has assumptions and limitations; this diagram describes what the replay actually runs, not a claim that its decomposition is optimal.

The two main V2 hybrid arms use the same source geometry, candidate positions, selected crops and catalog. The reference uses pattern then color, with a qualified additional face when the original chart crop is absent. The challenger adds the previously tested grayscale/edge rule for low-contrast crops. It can change material IDs; it cannot remove extra positions or repair geometry in this comparison.

Recent all-face, shape-routing and crop-repair branches are experiments, not a succession of automatically adopted replacements. Their evidence and promotion status are recorded in [the adoption audit](HYBRID_REVIEW.md). In particular, a positive diagnostic with ground-truth corners is not a deployed crop detector.

## What the V2 comparison can answer

- Whether the later hybrid transfers to realistic builds, using its saved weights and policies.
- Whether its grayscale challenger helps on the same new images and positions.
- How both compare with the RGB controls on exactly the same V2 views, with registration conventions disclosed.
- Whether failures concentrate in full-block construction, structural detail, or decorative detail—and in particular actual block shapes within those scenes.

The historical hybrid only allows 57 material IDs. Its missing vocabulary must remain visible in the results. A broad-atlas diagnostic, if run, is a separately named challenger rather than a silent alteration to the historical method. No outcome on six held-out layouts alone establishes readiness for unrestricted production use.

[Experiment issue](https://github.com/jeremyepling/unrenderer/issues/3) · [RGB training receipt](RUN.md) · [Frozen hybrid protocol](HYBRID_REVIEW.md)
