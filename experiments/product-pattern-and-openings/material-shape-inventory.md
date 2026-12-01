# Use block shape to guide material and state matching

The pinned Java 26.3 client has 1,288 blockstate IDs. The open atlas matcher covers 1,191 of them through block model textures. Of those, 392 always have a partial model envelope and 104 can be either a full cube or partial depending on state. A single full-cube assumption therefore leaves out several common and often visually distinct possibilities. [Inventory and receipts](material-shape-inventory.json)

| Model envelope | Open atlas IDs | IDs outside the open atlas |
| --- | ---: | ---: |
| Full cube for all resolved states | 432 | 0 |
| Partial for all resolved states | 392 | 1 |
| Both full and partial states | 104 | 0 |
| Unresolved | 263 | 96 |

The inventory reads vanilla variant rules, inherited model elements and model turns. For multipart rules, it compares the envelope of unconditional parts with the union of all possible parts. There are 104 mapped multipart IDs and 33 mapped IDs with at least one tint-marked sprite. A partial envelope can describe a stair, a thin sheet, a narrow post or a connected shape. The classification describes client model coordinates. It does not measure the rendered contours, collision shape, lighting or texture alpha. Missing geometry and slanted or rescaled elements remain unresolved. Chest and water, for example, have particle texture declarations with no model boxes and are outside the open atlas.

## Synthetic model checks

The checks compare exact projected vanilla model envelopes at 16 by 16 texel centers. Each pair uses the same material appearance where appropriate. The target mask has an IoU of 1.00 against its own model by construction. The scores show how well the competing shape could explain each available view.

| Target and competing explanation | First-view alternative IoU | Second-view alternative IoU |
| --- | ---: | ---: |
| Oak half slab versus full cube | 1.00 | 0.50 |
| Straight oak stair versus full cube | 1.00 | 0.75 |
| Lower versus upper oak slab | 1.00 | 0.00 |
| Closed versus open oak door | 0.10 | 0.19 |
| Closed versus open oak trapdoor | 0.10 | 0.19 |
| Oak fence with maximum connections versus full cube | 0.25 | 0.53 |
| Glass pane with maximum connections versus glass cube | 0.23 | 1.00 |

The second view resolves the slab and stair ties. One view of a pane can still look like a full cube. The fence and pane examples use an upper envelope from all multipart rules. These checks establish where the model geometry can provide evidence. An image-driven shape detector or reranker and in-game reconstruction scores remain untested.

## Reference-assisted full-cube replay

The confirmation and alternate-light panels contain only full-cube references. The diagnostic assumes that shape in advance and reranks the same all-face scores after excluding the 392 IDs with provably partial model envelopes. It keeps all 799 full, mixed and unresolved IDs eligible, including double slabs. The unchanged open RGB ranking supplies the material when there is no chart crop. The assumption applies to the entire panel, including unsupported guessed placements. This checks the potential of shape filtering given the correct panel-wide assumption. It cannot estimate whether a screenshot detector would route individual blocks reliably.

| Panel | Photographed exact IDs, open all faces → full-cube replay | Exact IDs at correct coordinates | Position-plus-ID F1 |
| --- | ---: | ---: | ---: |
| Confirmation, 16 views | 90 → 122 of 513 | 272 → 341 of 2,111 | 4.08% → 5.11% |
| Alternate light, 8 views | 59 → 77 of 354 | 178 → 266 of 1,296 | 5.48% → 8.19% |

There were no paired exact-ID losses on either panel. That is expected under this oracle because it never excludes the true full-cube ID; it provides no evidence that a screenshot-derived gate would be safe. The previous closed extra-face policy still named more photographed blocks exactly, at 172 and 152 respectively. The diagnostic leaves the fixed placements and extras intact. Setup uses reference counts to establish the all-full condition. Inference reads RGB and source chart data, while grading reads the first-hit and block-label payloads. [Oracle replay script](material_cube_oracle.py) and [execution receipts](material-shape-oracle-results.json). CUDA source wall time was 20.712 seconds across both panels; CPU grading was 1.046 seconds.

## Screenshot experiment plan

1. Measure shape evidence on the current dedicated development captures. Compare a full cube with lower and upper slabs, stairs, thin planes and connected posts using visible silhouettes, face size relative to the local block grid, and repeated edge and depth evidence. Mark a face as unavailable when the crop is too small or occluded. A full-square region by itself keeps both full and partial hypotheses eligible.
2. On the same fixed placements, compare open all-face material matching with a shape-only diagnostic and a soft shape-plus-material reranker. The reranker can propose a block and state from a supported face, then check its predicted masks and textures on the other available faces. Score each candidate over its own compatible textured surfaces. Keep unresolved shapes and weakly supported alternatives eligible, and retain state ties.
3. Check full-cube false switches, exact material IDs and state properties alongside coordinate and extra counts. Measure the supported side of each prediction against first-hit ownership on the scoring side. Report whether a fixed-placement error came from missing visual evidence or from the matcher picking the wrong candidate. Check performance on families disjoint from the development choices before considering placement changes.

The five all-face material panels contain only full-cube references. The current dedicated dataset has 804 visible partial blocks across 16 camera-relative development views and 927 across 16 family-disjoint secondary validation views. Staggered Pavilions and Hip Roof contain useful slab, stair and trapdoor cases. Covered Bridge contains fences and a fence gate. Recessed Loggia contains several partial types in validation. The additional 16 pilot validation views contain 405 partial blocks and overlap the secondary panel’s families, so they cannot provide an independent family holdout. None of these manifests has a visible pane. The archived Floating Front 100 Decorative Noon release has 86 nonsealed views and 2,438 partial-block examples. It is an optional historical comparison. These availability counts read reference-derived capture receipt metadata. The inventory did not open the label payloads. [Current development manifest](../../datasets/camera-relative/development.json) · [Current secondary manifest](../../datasets/camera-relative/secondary.json) · [Pilot validation manifest](../../datasets/pilot-01/validation.json)

## Reproduce

Use the Torch Python environment, with `PYTHONPATH=.;src`, from the experiment checkout. `$old` in this command is `C:/code/minecraft/unrenderer/runs/product-pattern-and-openings-36`.

```powershell
python experiments/product-pattern-and-openings/material_shape_inventory.py `
  --client "$env:USERPROFILE/.gradle/caches/neoformruntime/artifacts/minecraft_26.3_client.jar" `
  --material "$old/material" `
  --panels "$old/material" "$old/material-fresh" "$old/flat-confirm-material" "$old/material-transfer-angle" "$old/material-transfer-lighting" `
  --producer-root D:/MinecraftDatasets/visible-block-training-v1 `
  --historical-release C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/releases/floating-front-100-v1 `
  --output experiments/product-pattern-and-openings/material-shape-inventory.json
```

For the reference-assisted replay, pass the same material run, previous combined predictions, geometry-score reference and panel name used by the [all-face comparison](material-all-visible-faces.md). Choose a fresh `$out` directory for each panel.

```powershell
$oracle = 'experiments/product-pattern-and-openings/material_cube_oracle.py'
$inventory = 'experiments/product-pattern-and-openings/material-shape-inventory.json'
$client = "$env:USERPROFILE/.gradle/caches/neoformruntime/artifacts/minecraft_26.3_client.jar"
python $oracle source --inventory $inventory --run $run --combined $combined --client $client --device cuda --out $out
python $oracle grade --inventory $inventory --run $run --out $out --reference $reference
```

## Independent assessment

The outside GPT-6.2 Astra Medium reviewer concluded that the oracle result strengthens the priority of a source-only soft shape test: known partial-only candidates displaced correct IDs in at least 50 frame-block observations across the two panels. It does not distinguish lexical ties from strictly better wrong texture scores. Confidence is high in this conditional diagnostic and low in projected product gain. No partial truth was at risk, so compare unrestricted, hard and soft routing on genuinely mixed decorative scenes and explicitly count true IDs excluded by a gate before adoption. The coordinator agrees; the recommendation changes from a plausible shape idea to a prioritized controlled experiment, not a deployed detector.
