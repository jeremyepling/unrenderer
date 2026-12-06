"""Render unchanged and pruned saved builds; reference camera is visualization only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSPACE = Path('C:/code/minecraft')
PRODUCT = WORKSPACE / 'unrenderer-worktrees/product-pattern-and-openings'
sys.path[:0] = [str(PRODUCT), str(PRODUCT / 'experiments/product-pattern-and-openings')]
import material_build_review as render

ROOT = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    receipt = read(args.run / 'scores.json')
    selected = [x for x in receipt['examples'] if x['selection'] == 'Most extras removed by the target-support oracle']
    render.VIEW_SIZE = (600, 375)
    textures = render.Textures(WORKSPACE / 'workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas')
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 19)
    title = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 24)
    folder = ROOT / 'images'
    folder.mkdir(exist_ok=True)
    notes = []
    arms = ('baseline', 'source_filter', 'oracle_target_support')
    for row in selected:
        witness_path = args.run / row['witness_file']
        witness = read(witness_path)
        camera = read(Path(row['rgb']).parent / 'labels.json')['camera']
        front = -np.asarray(camera['world_to_camera_rotation'])[2]
        models = [{tuple(a + b for a, b in zip(block['xyz'], row['shift'])): block['block_id']
                   for block in witness['builds'][arm]['blocks']} for arm in arms]
        sheet = Image.new('RGB', (2400, 535), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), row['id'] + ' | ' + row['scope'], font=title, fill='black')
        draw.text((12, 43), 'Same camera direction and scale in all build panels. No rotation correction. Reference-assisted mask is not deployable.', font=font, fill='black')
        captions = ('Actual screenshot', 'Saved hybrid', 'Image-only clear-sky filter', 'Perfect target mask (oracle)')
        for i, label in enumerate(captions):
            draw.text((i * 600 + 12, 78), label, font=font, fill='black')
        source = Image.open(row['rgb']).convert('RGB')
        source.thumbnail((600, 375))
        sheet.paste(source, ((600 - source.width) // 2, 110 + (375 - source.height) // 2))
        for i, picture in enumerate(render.scenes(models, front, textures)):
            sheet.paste(picture, ((i + 1) * 600, 110))
            score = row['arms'][arms[i]]
            draw.text(((i + 1) * 600 + 8, 487), f"Extras {score['extras']:,} | photographed {score['own']:,} | correct coords {score['correct']:,}", font=font, fill='black')
        draw.text((12, 512), 'Simplified atlas-textured cubes; no native lighting or partial-block state geometry. Illustrative high-removal examples, not averages.', font=font, fill='black')
        filename = 'build-' + row['id'] + '.jpg'
        sheet.save(folder / filename, quality=92)
        notes.append(dict(id=row['id'], scope=row['scope'], file='images/' + filename,
                          selection=row['selection'], witness_sha256=hashlib.sha256(witness_path.read_bytes()).hexdigest(),
                          rotation=0, shift=row['shift'], arms=row['arms']))
    (ROOT / 'visuals.json').write_bytes((json.dumps(notes, indent=2) + '\n').encode('utf-8'))
    print(f'Rendered {len(notes)} build panels')


if __name__ == '__main__':
    main()
