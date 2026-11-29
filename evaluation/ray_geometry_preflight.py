"""Check camera back-projection on first-visible development evidence, with no model."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version

from training.dataset import digest, frame


SIZE = (360, 225)
INWARD = 1e-4
DEPTH_STEPS = (0, 0.25, 0.5, 1, 2, 4)
YAW_OFFSETS = (0.5, 1, 2, 5)
PIXEL_STEPS = (4, 8, 16)


def counts(owner, exact, residual):
    return dict(samples=int(owner.size), exact_samples=int(exact.sum()),
                sampled_owners=int(np.unique(owner).size),
                exact_owners=int(np.unique(owner[exact]).size),
                max_plane_residual_blocks=float(residual.max(initial=0)))


def center_depth_sensitivity(xyz, owner, first, rotation, intrinsic, eye):
    # Fixed true projections, camera axes and owner centres isolate depth binning.
    centers = xyz[first] + 0.5
    camera = (centers - eye) @ rotation.T
    projected = camera @ intrinsic.T
    pixels = projected / projected[:, 2:3]
    rays = pixels @ np.linalg.inv(intrinsic).T
    anchor = np.argmin(first)  # First sampled visible owner in raster order.
    expected = centers - centers[anchor]
    result = {}

    def count(key, recovered):
        relative = np.rint(recovered - recovered[anchor])
        exact = np.all(relative == expected, axis=1)
        result[key] = dict(sampled_owners=len(owner), exact_relative_owners=int(exact.sum()))

    for step in DEPTH_STEPS:
        depths = camera[:, 2]
        if step:
            depths = np.rint(depths / step) * step
        recovered = (rays * depths[:, None]) @ rotation
        count(str(step), recovered)
    for step in YAW_OFFSETS:
        angle = np.deg2rad(step)
        cosine, sine = np.cos(angle), np.sin(angle)
        yaw = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
        count(f"yaw-degrees:{step}", camera @ rotation @ yaw)
    for step in PIXEL_STEPS:
        quantized = pixels.copy()
        quantized[:, :2] = np.rint(quantized[:, :2] / step) * step
        adjusted_rays = quantized @ np.linalg.inv(intrinsic).T
        count(f"pixel-step:{step}", (adjusted_rays * camera[:, 2:3]) @ rotation)
    return result


def evaluate(root, entry, split):
    rgb, owners, visible = frame(root, entry, split)
    labels = json.loads((rgb.parent / 'labels.json').read_text())
    camera = labels['camera']
    if (camera['image_size'] != [4 * n for n in SIZE] or
            camera['camera_axes'] != ['right', 'down', 'forward'] or
            camera['pixel_center_offset'] != [0.5, 0.5] or
            camera['depth_unit'] != 'blocks along camera forward'):
        raise ValueError(f'Unrecognized camera convention on {entry["id"]}')
    sampled = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(SIZE, Image.Resampling.NEAREST))
    if not np.array_equal(sampled, owners[2::4, 2::4]):
        raise ValueError('PIL targets differ from the native pixel centers')
    rotation = np.array(camera['world_to_camera_rotation'])
    intrinsic = np.array(camera['K'])
    eye = np.array(camera['eye_world'])
    j, i = np.nonzero(sampled)
    native_y, native_x = 4 * j + 2, 4 * i + 2
    with np.load(rgb.parent / 'labels.npz', allow_pickle=False) as data:
        depth = data['depth_z'][native_y, native_x].astype(np.float64)
    if not (np.isfinite(depth) & (depth > 0)).all():
        raise ValueError('Invalid depth for a labeled foreground sample')
    p = np.column_stack((native_x + 0.5, native_y + 0.5, np.ones(depth.size)))
    hits = eye + ((p @ np.linalg.inv(intrinsic).T) * depth[:, None]) @ rotation
    faces = {f['id']: f for f in labels['faces']}
    face_ids, inverse = np.unique(sampled[j, i], return_inverse=True)
    blocks = [visible[int(fid)] for fid in face_ids]
    xyz = np.array([b['xyz_world'] for b in blocks])[inverse]
    block_ids = np.array([b['id'] for b in blocks])[inverse]
    full = np.array([b.get('geometry_kind', 'full_cube') == 'full_cube' for b in blocks])[inverse]
    normals = np.array([faces[int(f)]['normal_world'] for f in face_ids])[inverse]
    if not np.allclose(np.linalg.norm(normals, axis=1), 1, rtol=0, atol=1e-5):
        raise ValueError('Non-unit or nonfinite labeled normal')
    corners = np.array([faces[int(f)]['corners_world'][0] for f in face_ids])[inverse]
    residual = np.abs(np.sum((hits - corners) * normals, axis=1))
    exact = np.all(np.floor(hits - INWARD * normals) == xyz, axis=1)
    groups = {}
    for label, mask in [('full_cube', full), ('decorative', ~full)]:
        groups[label] = counts(block_ids[mask], exact[mask], residual[mask])
        groups[label]['visible_owners'] = len({b['id'] for b in visible.values()
                                               if (b.get('geometry_kind', 'full_cube') == 'full_cube')
                                               == (label == 'full_cube')})
    unique, first = np.unique(block_ids, return_index=True)
    return dict(**entry, surface=groups,
                center_depth=center_depth_sensitivity(xyz, unique, first, rotation, intrinsic, eye))


def cohort(root, snapshot, split):
    entries = json.loads(snapshot.read_text())['frames']
    frames = [evaluate(root, entry, split) for entry in entries]
    surface = {}
    for label in ('full_cube', 'decorative'):
        rows = [f['surface'][label] for f in frames]
        surface[label] = {k: (max if k == 'max_plane_residual_blocks' else sum)(r[k] for r in rows)
                          for k in rows[0]}
    center_depth = {arm: {key: sum(f['center_depth'][arm][key] for f in frames)
                          for key in ('sampled_owners', 'exact_relative_owners')}
                    for arm in frames[0]['center_depth']}
    return dict(snapshot=str(snapshot), snapshot_sha256=digest(snapshot), frames=frames,
                surface=surface, center_depth=center_depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('root', 'tiny-train', 'validation', 'out'):
        parser.add_argument('--' + option, type=Path, required=True)
    args = parser.parse_args()
    result = dict(diagnostic='Reference foreground, forward surface depth, pose, intrinsics and normals.',
                  center_control='Reference owner-centre pixels and camera. Perturb depth, yaw or pixels '
                                 'independently, subtract first sampled centre, round, no fitted translation.',
                  evidence_size=SIZE, inward_step_blocks=INWARD, numpy=np.__version__, pillow=pillow_version,
                  dataset_root=str(args.root), source_sha256=digest(Path(__file__)),
                  reader_sha256=digest(Path(__file__).resolve().parents[1] / 'training' / 'dataset.py'),
                  tiny_train=cohort(args.root, args.tiny_train, 'train'),
                  validation=cohort(args.root, args.validation, 'validation'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    for split in ('tiny_train', 'validation'):
        print(split, json.dumps(result[split]['surface']), json.dumps(result[split]['center_depth']))


if __name__ == '__main__':
    main()
