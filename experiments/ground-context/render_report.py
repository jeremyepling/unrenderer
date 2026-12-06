"""Render the frozen ground-context receipt without running inference."""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = {'baseline': 'Saved hybrid baseline', 'source_filter': 'Clear-sky filter (image only)',
         'source_isolated': 'Isolated-cell filter (prediction only)',
         'oracle_target_support': 'Perfect target-support mask (reference assisted)'}


def esc(value):
    return html.escape(str(value))


def main():
    data = json.loads((ROOT / 'scores.json').read_text(encoding='utf-8'))
    sections = []
    for name, cohort in data['cohorts'].items():
        rows = []
        for arm, score in cohort['arms'].items():
            paired = score.get('paired', {}).get('lost', {})
            cells = [NAMES.get(arm, arm), score.get('own_id', '—'), score.get('own', '—'),
                     score.get('correct', '—'), score.get('extras', '—'),
                     paired.get('extras', 0), paired.get('correct', 0),
                     paired.get('own', 0), paired.get('own_id', 0)]
            rows.append('<tr>' + ''.join(f'<td>{esc(v)}</td>' for v in cells) + '</tr>')
        sections.append(f'<section><h2>{esc(cohort.get("label", name))}</h2><p>{esc(cohort.get("frames", ""))} images; '
                        f'{esc(cohort.get("visible", ""))} visible block observations.</p>'
                        '<div class="scroll"><table><thead><tr><th>Experiment</th><th>Photographed + right material</th>'
                        '<th>Photographed placements</th><th>All correct coordinates</th><th>Extras</th>'
                        '<th>Extras removed</th><th>Correct coordinates lost</th><th>Photographed placements lost</th>'
                        '<th>Photographed + material lost</th></tr></thead>'
                        '<tbody>' + ''.join(rows) + '</tbody></table></div></section>')
        for split, part in cohort.get('breakdown', {}).items():
            lines = []
            for arm, score in part['arms'].items():
                lost = score['paired']['lost']
                cells = [NAMES.get(arm, arm), score['own_id'], score['own'], score['extras'],
                         lost.get('correct', 0), lost.get('own', 0)]
                lines.append('<tr>' + ''.join(f'<td>{esc(v)}</td>' for v in cells) + '</tr>')
            sections.append(f'<details><summary>{esc(cohort.get("label", name))}: {esc(split)} — '
                            f'{part["frames"]} images, {part["visible"]:,} targets</summary><div class="scroll"><table>'
                            '<tr><th>Arm</th><th>Photographed + ID</th><th>Photographed placement</th><th>Extras</th>'
                            '<th>Correct coordinates lost</th><th>Photographed lost</th></tr>' + ''.join(lines) + '</table></div></details>')
        if cohort.get('geometry'):
            lines = []
            for arm, score in cohort['geometry'].items():
                cells = [arm, score['own_id'], score['own'], score['extras']]
                lines.append('<tr>' + ''.join(f'<td>{esc(v)}</td>' for v in cells) + '</tr>')
            sections.append('<details><summary>Recorded camera/depth diagnostics — ' + esc(cohort.get('label', name)) +
                            '</summary><p>Reaggregated saved experiments, not new training or a ground detector. '
                            'Frozen learned material head differs from the texture baseline above. Each geometry arm uses '
                            'its original parent translation because its coordinate origin changes. No rotation search.</p>'
                            '<div class="scroll"><table><tr><th>Reference-assisted input</th><th>Photographed + ID</th>'
                            '<th>Photographed placement</th><th>Extras</th></tr>' + ''.join(lines) + '</table></div></details>')
    figures = []
    for image in sorted((ROOT / 'images').glob('*')):
        if image.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp'}:
            continue
        figures.append(f'<figure><a href="images/{esc(image.name)}"><img loading="lazy" src="images/{esc(image.name)}" '
                       f'alt="{esc(image.stem)}"></a><figcaption>{esc(image.stem)}</figcaption></figure>')
    conclusion = (ROOT / 'VERDICT.txt').read_text(encoding='utf-8') if (ROOT / 'VERDICT.txt').exists() else 'Analysis pending.'
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>unrenderer — floating and grounded builds</title><style>
body{margin:0;background:#10151c;color:#e7edf6;font:17px/1.6 system-ui}main{max-width:1350px;margin:auto;padding:32px}
a{color:#9ecaff}h1{font-size:clamp(28px,4vw,46px);line-height:1.15}h2{margin-top:0}section,.notice{background:#1a2330;padding:24px;border-radius:12px;margin:24px 0}
.notice{border-left:5px solid #e6b75c}.scroll{overflow:auto}table{border-collapse:collapse;width:100%}td,th{text-align:right;padding:12px;border-bottom:1px solid #394555}td:first-child,th:first-child{text-align:left}th{font-size:14px}img{width:100%;height:auto}figure{margin:24px 0}pre{white-space:pre-wrap;font:inherit}details{margin:20px 0}footer{color:#abb8ca}
</style><main><a href="/">All experiment reports</a><h1>Can we remove extras without losing the build?</h1>
<p>Floating builds, grounded exteriors, and interiors with floors. Saved hybrid predictions; no new training.</p>
<div class="notice"><strong>Scoring contract:</strong> no rotation. Each pruning comparison keeps the baseline's integer translation, block IDs, and image witnesses fixed. Reference-assisted masks are diagnostic only.</div>
<section><h2>Decision</h2><pre>''' + esc(conclusion) + '''</pre></section>
<p><strong>Photographed placement</strong> means the block is at the correct coordinate and its saved winning image sample actually belongs to that block. “All correct coordinates” also includes coincidental coordinate matches. Both losses matter and are reported separately.</p>
''' + ''.join(sections) + '''<section><h2>What this can establish</h2>
<p>Comparisons within each cohort are paired. Differences between floating and grounded cohorts are not a controlled test of adding ground: construction families, camera distributions and training exposure differ. Authored ground, floors, paths and foundations remain valid targets.</p>
<p>A reference mask supplies recorded first-visible ownership. It is not a trained terrain separator. Clear-sky rejection and isolated-cell removal are source-only controls; neither is a complete ground understanding system. Recorded camera and depth substitutions are separately labeled diagnostics, not evidence that a horizon detector works.</p>
<p>Open the full receipt for per-tier, shape, split and paired removal details.</p></section>
<h2>Examples</h2><p>The first three panels show source RGB and simplified textured builds before/after pruning. They are selected high-removal examples, not representative averages. The remaining overlays mark winning source samples: teal = retained photographed placement; orange = removed extra; gold = removed correct coordinate; violet = removed photographed placement. Reference masks use labels. Click any image for full resolution.</p>''' + ''.join(figures) + '''<footer><p><a href="README.md">Protocol and findings</a> · <a href="REVIEW.md">Independent project review</a> · <a href="scores.json">Machine-readable scores</a> · <a href="https://github.com/jeremyepling/unrenderer/issues/3">Experiment issue</a></p></footer></main></html>'''
    (ROOT / 'index.html').write_bytes(page.encode('utf-8'))


if __name__ == '__main__':
    main()
