"""Experimental connected-component decoder for native-reader votes."""
from collections import defaultdict

import numpy as np


def group_votes(ids, confidence, xyz, affinity, materials, *, limit_position_step):
    components = vote_components(ids, xyz, affinity, limit_position_step=limit_position_step)
    return place_winners(component_winners(components, ids, confidence, xyz, materials))


def vote_components(ids, xyz, affinity, *, limit_position_step):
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

    groups = defaultdict(list)
    for y, x in np.argwhere(foreground).tolist():
        groups[root(y * width + x)].append((y, x))
    return list(groups.values())


def component_winners(components, ids, confidence, xyz, materials):
    positions = np.rint(xyz).astype(int)
    for pixels in components:
        votes = {}
        for y, x in pixels:
            key = (tuple(positions[y, x]), int(ids[y, x]))
            score = float(confidence[y, x])
            total, strongest, evidence = votes.get(key, (0, -1, None))
            if score > strongest:
                strongest, evidence = score, [x, y]
            votes[key] = (total + score, strongest, evidence)
        point, material = max(votes, key=lambda key: votes[key][:2])
        support, score, evidence = votes[point, material]
        yield support, dict(xyz=[int(n) for n in point], block_id=materials[material - 1],
                            evidence_xy=evidence, material_score=score)


def place_winners(winners):
    placed = {}
    for support, block in winners:
        point = tuple(block["xyz"])
        if point not in placed or support > placed[point][0]:
            placed[point] = (support, block)
    return [block for _, block in placed.values()]
