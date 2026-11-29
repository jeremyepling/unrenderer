"""Experimental connected-component decoder for native-reader votes."""
from collections import defaultdict

import numpy as np


def group_votes(ids, confidence, xyz, affinity, materials, *, limit_position_step):
    height, width = ids.shape
    parent = list(range(height * width))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    foreground = ids > 0
    horizontal = (affinity[0, :, :-1] >= 0) & foreground[:, :-1] & foreground[:, 1:]
    vertical = (affinity[1, :-1, :] >= 0) & foreground[:-1, :] & foreground[1:, :]
    if limit_position_step:
        horizontal &= np.max(np.abs(xyz[:, 1:] - xyz[:, :-1]), axis=2) <= 1
        vertical &= np.max(np.abs(xyz[1:, :] - xyz[:-1, :]), axis=2) <= 1
    for edges, offset in ((horizontal, 1), (vertical, width)):
        for y, x in np.argwhere(edges).tolist():
            i = y * width + x
            parent[root(i + offset)] = root(i)

    groups = defaultdict(dict)
    positions = np.rint(xyz).astype(int)
    for y, x in np.argwhere(foreground).tolist():
        votes = groups[root(y * width + x)]
        key = (tuple(positions[y, x]), int(ids[y, x]))
        score = float(confidence[y, x])
        total, strongest, evidence = votes.get(key, (0, -1, None))
        if score > strongest:
            strongest, evidence = score, [x, y]
        votes[key] = (total + score, strongest, evidence)

    placed = {}
    for votes in groups.values():
        point, material = max(votes, key=lambda key: votes[key][:2])
        support, score, evidence = votes[point, material]
        if point not in placed or support > placed[point][0]:
            placed[point] = (support, dict(xyz=[int(n) for n in point],
                                           block_id=materials[material - 1],
                                           evidence_xy=evidence, material_score=score))
    return [block for _, block in placed.values()]
