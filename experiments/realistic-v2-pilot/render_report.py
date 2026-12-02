"""Render the frozen V2 comparison without training or selecting examples by outcome."""
import argparse
from html import escape
import json
from pathlib import Path
import shutil


def hybrid_section(here, raw):
    if raw is None:
        return ''
    data = json.loads((raw / 'summary.json').read_text(encoding='utf-8'))
    shutil.copyfile(raw / 'summary.json', here / 'hybrid-summary.json')
    (here / 'HYBRID_RESULTS.md').write_text((raw / 'README.md').read_text(encoding='utf-8').replace('(summary.json)', '(hybrid-summary.json)'), encoding='utf-8')
    decision = json.loads((here / 'hybrid-decision.json').read_text(encoding='utf-8'))
    cards = []
    for tier, cohort in data['summary'].items():
        rows = []
        for arm, values in cohort['arms'].items():
            if 'before filtering' in arm:
                continue
            display_arm = arm.replace('V1 hybrid,', 'Camera/texture,').replace('V2 native RGB reader', 'V2-trained RGB control')
            rows.append('<tr><th>' + escape(display_arm) + '</th>' + ''.join(
                f'<td>{values[key]:,}</td>' for key in ('own', 'own_id', 'extras', 'out_of_vocabulary')) + '</tr>')
        diag = data['source_diagnostics'][tier]
        cards.append(f'<h3>{escape(tier)}</h3><p>{cohort["frames"]} images; '
                     f'{next(iter(cohort["arms"].values()))["visible"]:,} visible block observations.</p>'
                     '<div class="scroll"><table><thead><tr><th>Approach</th><th>Photographed placement</th>'
                     '<th>Placement + material</th><th>Extras</th><th>IDs outside catalog</th></tr></thead>'
                     f'<tbody>{"".join(rows)}</tbody></table></div>'
                     f'<p>Source evidence: {diag["charts"]:,} charts; ruler applied on '
                     f'{diag["multiplier_applied"]} images; {diag["zero_chart_frames"]} images had no charts.</p>')
    pictures = []
    shape_rows = []
    shape_arms = {name: values for name, values in data['summary']['All tiers']['arms'].items()
                  if 'before filtering' not in name}
    for shape in next(iter(shape_arms.values()))['shapes']:
        for arm, values in shape_arms.items():
            counts = values['shapes'][shape]
            shape_rows.append(f'<tr><th>{escape(shape)}</th><td>{escape(arm)}</td>' + ''.join(
                f'<td>{counts.get(key, 0):,}</td>' for key in ('visible', 'own', 'own_id', 'extras')) + '</tr>')
    shape_table = ('<details><summary>Actual block-shape results across the three scene tiers</summary>'
                   '<p>Scene tier and block shape are different. Decorative scenes also contain full cubes. '
                   'Extras have no reference match and are grouped by predicted ID where unambiguous. Block states are not scored.</p>'
                   '<div class="scroll"><table><thead><tr><th>Shape</th><th>Approach</th><th>Visible</th>'
                   '<th>Photographed placement</th><th>Placement + material</th><th>Extras</th></tr></thead><tbody>'
                   + ''.join(shape_rows) + '</tbody></table></div></details>')
    for entry in data['examples']:
        name = entry['id']
        pair = []
        for arm, label in (('extra-faces', 'Camera/texture + additional faces'),
                           ('extra-faces-gray-guard', 'Same geometry + grayscale challenger')):
            filename = f'{name}-{arm}.png'
            shutil.copyfile(raw / filename, here / 'images' / filename)
            pair.append(f'<figure><figcaption>{label}</figcaption><a href="images/{filename}" target="_blank" rel="noopener">'
                        f'<img loading="lazy" src="images/{filename}" alt="{escape(label)}: photographed ownership overlay"></a></figure>')
        pictures.append(f'<article><h3>{escape(name)}</h3><div class="pair">{"".join(pair)}</div></article>')
    return ('<section id="hybrid"><h2>The latest camera-and-texture approach on V2</h2>'
            '<p>The native RGB reader is a component control. These rows run the later reconstruction approach: '
            'saved camera/depth/normal predictions, screenshot-derived texture grids, support and neighbor selection, '
            'then atlas material matching. No weights were trained for this replay.</p>'
            f'<div class="notice"><strong>Decision: {escape(decision["decision"])}</strong><p>{escape(decision["reason"])}</p></div>'
            '<p>The extra-face baseline and grayscale challenger share positions, crop admissions and a 57-ID catalog. '
            'The broader atlas is a separate experimental control with 1,191 IDs and a reduced retrieval beam; '
            'it uses the same crop locations but broader material choices, including patch fallback. It is not exhaustive all-face search.</p>'
            '<p>Hybrid rows share the unfiltered hybrid’s coordinate-overlap translation; the native RGB control has its own. '
            'All use the same 108 V2 images, six held-out families and visible target denominator. '
            'Registration uses reference labels for evaluation only. Material-only changes cannot repair placements.</p>'
            + ''.join(cards) + shape_table + '<h3>What this tells us</h3><ul>'
            + ''.join(f'<li>{escape(item)}</li>' for item in decision['findings']) + '</ul>'
            '<p><a href="APPROACH.md">Explain the approaches</a> · <a href="HYBRID_RESULTS.md">Full hybrid results</a> · '
            '<a href="hybrid-summary.json">Tier, shape and paired scores</a> · <a href="HYBRID_REVIEW.md">Independent audit</a> · '
            '<a href="alignment-sensitivity.md">Same-alignment check</a> · <a href="HYBRID_RUN.md">Replay commands</a></p>'
            '<h3>Same fixed examples, hybrid before and after</h3><p>Source and reference ownership overlays, '
            'not rendered reconstructed builds. Colors are explained below; these examples were selected by source hash.</p>'
            + ''.join(pictures) + '</section>')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--hybrid', type=Path)
    args = parser.parse_args()
    here = Path(__file__).parent
    data = json.loads((here / 'evaluation-summary.json').read_text(encoding='utf-8'))
    summary = data['validation']['summary']
    tiers = ('Full-cube construction', 'Structural detail', 'Decorative detail')
    old, new = tuple(summary['All tiers']['arms'])
    a, b = (summary['All tiers']['arms'][key] for key in (old, new))
    def number(v): return f'{v:,}'
    def change(x, y): return f'{number(x)} <span aria-label="to">→</span> <strong>{number(y)}</strong>'
    rows = []
    for tier in tiers:
        item = summary[tier]
        before, after = (item['arms'][key] for key in (old, new))
        rows.append('<tr><th>' + escape(tier) + '</th><td>' + number(after['visible']) + '</td>' +
                    ''.join('<td>' + change(before[key], after[key]) + '</td>'
                            for key in ('own', 'own_id', 'extras')) + '</tr>')
    shape_rows = []
    for shape, values in b['shapes'].items():
        shape_rows.append(f'<tr><th>{escape(shape)}</th><td>{number(values.get("visible", 0))}</td>'
                          f'<td>{number(values.get("own", 0))}</td><td>{number(values.get("own_id", 0))}</td>'
                          f'<td>{number(values.get("extras", 0))}</td></tr>')
    pictures = []
    images = here / 'images'
    images.mkdir(exist_ok=True)
    for name in data['validation']['examples']:
        pair = []
        for index, label in enumerate(('Latest saved V1 RGB model', 'V2-trained native RGB model')):
            file = f'{name}-{index}.png'
            shutil.copyfile(args.raw / file, images / file)
            pair.append(f'<figure><figcaption>{label}</figcaption><a href="images/{file}" target="_blank" rel="noopener">'
                        f'<img loading="lazy" src="images/{file}" alt="{escape(label)}: source and photographed ownership overlay"></a></figure>')
        pictures.append(f'<article><h3>{escape(name)}</h3><div class="pair">{"".join(pair)}</div></article>')
    shutil.copyfile(args.raw / 'README.md', here / 'RESULTS.md')
    hybrid = hybrid_section(here, args.hybrid)
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>unrenderer · realistic V2 pilot</title><style>
:root{{color-scheme:dark;font-family:system-ui,sans-serif;background:#101820;color:#e8eef5}}body{{margin:0}}main{{max-width:1320px;margin:auto;padding:36px 24px}}h1{{font-size:clamp(2rem,4vw,3.5rem);line-height:1.08}}h2{{margin-top:42px}}p,li{{line-height:1.6;color:#c2cfdb}}a{{color:#93d7fa}}.lead{{max-width:950px}}.cards,.pair{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}}.card,article{{background:#17232e;padding:20px;border:1px solid #334658;border-radius:12px}}.card strong{{font-size:1.8rem;display:block}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;text-align:left}}th,td{{padding:14px 12px;border-bottom:1px solid #344452;white-space:nowrap}}th:first-child{{white-space:normal}}td span{{color:#96a7b7}}.pair{{grid-template-columns:1fr 1fr}}figure{{margin:0}}figcaption{{padding:12px 0}}img{{max-width:100%;height:auto}}article{{margin:18px 0}}article h3{{overflow-wrap:anywhere}}.notice{{border-left:4px solid #f6be67;padding:8px 18px;background:#222933}}small{{color:#afc0ce}}@media(max-width:800px){{.cards,.pair{{grid-template-columns:1fr}}main{{padding:24px 14px}}}}
</style></head><body><main>
<p><a href="../">All reports</a> · <a href="../review/">Screenshot review</a> · <a href="https://github.com/jeremyepling/unrenderer/issues/3">Experiment tracking</a></p>
<h1>Realistic V2 pilot</h1>
{hybrid}
<h2>Auxiliary test: re-training the RGB component</h2>
<p class="lead">The V2-trained native RGB reader improves every scene tier compared with the latest saved RGB model on the same realistic screenshots. It still produces many unsupported blocks and does not replace the camera/texture pipeline.</p>
<div class="notice"><strong>Decision: use V2 as the next RGB-only experimental comparator.</strong><p>Keep this realistic dataset as the development priority. No production pipeline or broad training scale-up is approved by these results.</p></div>
<h2>RGB component control: photographed blocks</h2>
<p>108 validation screenshots from six held-out build families. Each tier has 36 screenshots. Counts pool visible block observations across views and lighting; they are not counts of independent buildings. Arrows mean latest saved V1 RGB model → V2-trained RGB model.</p>
<div class="cards"><div class="card">Correct photographed placement<strong>{change(a['own'], b['own'])}</strong></div><div class="card">Also the right material<strong>{change(a['own_id'], b['own_id'])}</strong></div><div class="card">Extra blocks · lower is better<strong>{change(a['extras'], b['extras'])}</strong></div></div>
<div class="scroll"><table><thead><tr><th>Scene tier</th><th>Visible blocks</th><th>Photographed placement</th><th>Placement + material</th><th>Extras</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>“Photographed” requires the winning image sample to belong to the block placed at that location. Plain coordinate overlap is less strict: {change(a['correct'], b['correct'])} positions, with {change(a['correct_id'], b['correct_id'])} matching IDs. Only {number(b['own_id'])} of those {number(b['correct_id'])} typed hits are backed by the correct photographed owner. The report leads with the stricter counts.</p>
<h2>What changed in training</h2>
<p>Both models use the same native-detail architecture, 1440 × 900 RGB input, 360 × 225 prediction grid, and material / relative-coordinate / ownership-affinity objectives. The old model used 48 images and 1,920 updates. V2 used all 288 training images across 16 families, jointly across the three tiers, for 10 epochs and 2,880 updates on CUDA. The fit took about 71 seconds including verification and data preparation—not a measure of GPU kernel-active time.</p>
<p>Data, vocabulary, shuffle and update budget differ. The models can name 57 versus 126 materials. On V2, {number(a['out_of_vocabulary'])} versus {number(b['out_of_vocabulary'])} visible targets have IDs outside their respective vocabularies. Those targets remain in the primary denominator. On the shared-vocabulary subset, photographed position-plus-ID matches improve from 0 to 27, so vocabulary expansion is not the only measured difference.</p>
<h2>Latest old-dataset results: context, not a paired comparison</h2>
<p>The old panel had 36 full-cube views and 10,087 visible blocks. Only 11 views were family-disjoint from the fit; V2's six validation families are all disjoint. The camera/texture method adds geometry, adjacency and atlas processing absent from the RGB-only rows above.</p>
<div class="scroll"><table><thead><tr><th>Old V1 method</th><th>Photographed placement</th><th>Placement + material</th><th>Extras</th></tr></thead><tbody><tr><th>Saved RGB reader</th><td>122</td><td>40</td><td>16,465</td></tr><tr><th>Camera + adjacency + pattern/color + additional faces</th><td>1,408</td><td>800</td><td>12,464</td></tr></tbody></table></div>
<p>The 800 old-dataset matches are historical context, not an interchangeable baseline for 143 V2 RGB matches. The complete hybrid replay, when included above, is the matched V2 comparison. <a href="https://github.com/jeremyepling/unrenderer/blob/b5fd9f1/experiments/product-pattern-and-openings/README.md">Historical pipeline receipt</a>.</p>
<h2>Actual block shapes inside all three tiers</h2>
<p>A decorative scene can contain full cubes. These are geometry groups, separate from scene tier. Extras are classified from predicted IDs where unambiguous; the model does not predict block states. Unknown shape/state remains unresolved.</p>
<div class="scroll"><table><thead><tr><th>Geometry</th><th>Visible targets</th><th>Photographed placement</th><th>Placement + material</th><th>ID-estimated extras</th></tr></thead><tbody>{''.join(shape_rows)}</tbody></table></div>
<h2>What still fails</h2>
<ul><li>Only 143 of 59,868 visible targets have both a correct photographed placement and exact material. About 73% of emitted blocks are extras.</li><li>All photographed exact-material successes are full cubes. Partial-shape targets have eight coordinate-plus-ID matches, but zero supported by their own photographed pixels.</li><li>The sandstone courtyard loses exact-ID matches even though its geometry scores improve; its material-vocabulary coverage worsens. The modern loft still has zero photographed exact-material matches.</li><li>Epoch 5 → 10 adds 72 photographed exact-material matches and 22,423 extras. Longer fitting is not automatically a better build.</li></ul>
<h2>Fixed examples</h2><p>Two validation examples per tier were selected by source hash before seeing scores. Each panel contains the source and an ownership overlay. Green: correct photographed placement and material; yellow: correct photographed placement, wrong material; blue: coordinate hit supported by another image sample; red: missing. Extras are counted above rather than shown as voxel builds. Click an image to enlarge.</p>
{''.join(pictures)}
<h2>Receipts and review</h2><p><a href="RUN.md">Run configuration and decision</a> · <a href="RESULTS.md">Full results</a> · <a href="evaluation-summary.json">Machine-readable summary</a> · <a href="DATA_REVIEW.md">Independent dataset and results review</a></p>
<p>No sealed examples, native recapture or production predictor changes. Checkpoints remain in the shared local run store; no model release is claimed.</p>
</main></body></html>'''
    (here / 'index.html').write_text(html, encoding='utf-8')
    print(f'Rendered {len(rows)} tiers and {len(pictures)} fixed paired examples')


if __name__ == '__main__':
    main()
