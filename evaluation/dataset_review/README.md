# Local dataset review desk

Run from the source checkout with Python 3.11 or newer. The server uses the standard library, binds to loopback, and reads the local producer store. Each browser page requests only the screenshots it displays.

```powershell
python -m evaluation.dataset_review
```

On Windows, you can also double-click [Start-Review.cmd](Start-Review.cmd). Open `http://127.0.0.1:8765/`. Leave the command running while reviewing. Ctrl+C stops it. Run the same command to return. Use `--root`, `--state-dir`, and `--port` to override the defaults. For a different dataset release or replacement RGB revision, use a separate state directory. The desk keys judgments to the dataset path, frozen recipe and capture-plan digests, and individual frame ID.

## Your three decisions

| Question | What to look for |
| --- | --- |
| Would someone share this view to recreate this build? | **Likely** for familiar builds and credible unusual designs a player might actually share. **Unusual** for views you seldom expect. **Unsure** when the intended use is unclear. |
| How much depth can you read from this screenshot? | **Countable** when visible cues support the important setbacks. **Partial** when you can order surfaces but some distances need a guess. **Ambiguous** when substantially different placements look equally plausible. |
| Where would this example help? | **Product** for representative player requests, including plausible hard ones. **Stress** for a capability you want to challenge deliberately. **Revisit** to defer a judgment or flag a case for discussion. |

A brief comment like “white wall is behind the pillar, setback unclear” captures more than a hardness score. Comments are optional. A complete review has all three decisions. Each camera, lighting, and material variant has its own judgment. A single review never silently labels sibling images.

Start with a mixed page and judge it as a player. Then use suggested groups to scan repeated patterns. The group is a navigation aid. Your choices supply the review labels. Include credible smooth builds even if their depth is hard to measure. Use per-family counts when interpreting thousands of related screenshots.

## Resume and handoff

The server saves judgments in SQLite. On this PC the default file is `C:/code/minecraft/unrenderer/runs/dataset-review/review.sqlite3`, outside the dataset and shared across checkout launches. Keep that file when moving the work to a new machine. Use a single editing tab during a session. The export downloads reviewed and partially reviewed records as JSON Lines, including the frame metadata, group and reason, your choices, comment, completion status, timestamp and recipe and capture-plan digests. You can export a partial review at any time. Give the analyst the exported file or its local path. It contains references to the source screenshots and no image files.

Use judgments to select candidate product and stress panels, summarize the coverage of different families, and find cases for discussion. Any change to training sampling or benchmark composition is a separate decision. Keep template families together when constructing a split.

## How suggestions work

The catalog checks each capture-plan entry against the recipe’s frozen family split before resolving its RGB path. Only train and validation are browsable. It orders families and layouts in rotation to limit consecutive near-duplicates.

For the pinned v1 recipe, the app measures face-connected components in each layout variant and the fraction of its 3D bounding box occupied by blocks. A small component contains up to eight cells. “Elevated” means the whole component lies above the lowest occupied layer. “Sparse” flags a connected layout with at most 16% box fill. Groups are mutually exclusive in the order shown below. These are properties of the source layout, shared across its views. A small elevated part can be hidden from a particular camera. A valid arch or open porch can have low fill.

| Suggested group | Screenshots in the current local release |
| --- | ---: |
| Small elevated components | 4,860 |
| Small detached components | 108 |
| Disconnected parts | 3,864 |
| Sparse geometry | 1,416 |
| Other geometry | 12,792 |

The release has 23,040 reviewable frames across 960 layouts and 40 families. To calibrate the rubric, try the first five mixed pages (40 different families), then examine one suggested group. Use the family and split filters for more focused review. The counts describe this generated dataset and say nothing about how often players share those shapes.
