"""Score chart crops against flat and state-coherent vanilla face catalogs."""

from collections import defaultdict
from functools import lru_cache
import json
from zipfile import ZipFile

import numpy as np
import torch

from material_rank import CONTRAST_FLOOR, EDGE_WEIGHT, LUMA, PATTERN_WEIGHT, TEXTURED_THRESHOLD, neighbor_indices


DIRECTIONS = {"west": (-1, 0, 0), "east": (1, 0, 0), "down": (0, -1, 0),
              "up": (0, 1, 0), "north": (0, 0, -1), "south": (0, 0, 1)}
SIDES = list(DIRECTIONS.values())
RELATIVE_THRESHOLD = TEXTURED_THRESHOLD / .60
GRAY_FINALISTS = 5


def turn(vector, axis, degrees):
    """Rotate a model normal by the vanilla blockstate convention."""
    if degrees % 90:
        raise ValueError(f"Unsupported non-quarter model rotation: {degrees}")
    x, y, z = vector
    for _ in range((degrees // 90) % 4):
        x, y, z = (x, z, -y) if axis == "x" else (-z, y, x)
    return x, y, z


def resolve_states(client, sprite_index):
    """Read every complete single-cube variant and retain the six sprites as one tuple."""
    with ZipFile(client) as jar:
        names = set(jar.namelist())

        @lru_cache(maxsize=None)
        def model(name):
            namespace, _, path = name.rpartition(":")
            file = f"assets/{namespace or 'minecraft'}/models/{path}.json"
            if file not in names:
                return {}, []
            data = json.loads(jar.read(file))
            textures, elements = model(data["parent"]) if "parent" in data else ({}, [])
            return {**textures, **data.get("textures", {})}, data.get("elements", elements)

        def sprite(face, textures):
            value = face.get("texture")
            seen = set()
            while True:
                if isinstance(value, dict):
                    value = value.get("sprite")
                if not isinstance(value, str) or not value.startswith("#"):
                    break
                if value in seen:
                    return None
                seen.add(value)
                value = textures.get(value[1:])
            if not isinstance(value, str) or face.get("tintindex", -1) >= 0:
                return None
            return sprite_index.get(value if ":" in value else "minecraft:" + value)

        result = {}
        for path in sorted(names):
            if not path.startswith("assets/minecraft/blockstates/") or not path.endswith(".json"):
                continue
            data = json.loads(jar.read(path))
            if "variants" not in data or "multipart" in data:
                continue
            states = set()
            variants = [entry for value in data["variants"].values()
                        for entry in (value if isinstance(value, list) else [value])]
            for entry in variants:
                textures, elements = model(entry["model"])
                if len(elements) != 1:
                    break
                element = elements[0]
                faces = element.get("faces", {})
                if (element["from"] != [0, 0, 0] or element["to"] != [16, 16, 16]
                        or "rotation" in element or faces.keys() != DIRECTIONS.keys()
                        or any(face.get("uv", [0, 0, 16, 16]) != [0, 0, 16, 16] for face in faces.values())):
                    break
                sprites = {direction: sprite(face, textures) for direction, face in faces.items()}
                if None in sprites.values():
                    break
                # The recovered grid can be yaw-ambiguous. Use one common yaw for all sides of a state.
                for yaw in range(0, 360, 90):
                    state = [-1] * 6
                    for direction, value in sprites.items():
                        rotated = turn(turn(DIRECTIONS[direction], "x", entry.get("x", 0)),
                                       "y", entry.get("y", 0) + yaw)
                        state[SIDES.index(rotated)] = value
                    states.add(tuple(state))
            else:
                if states:
                    result["minecraft:" + path.rsplit("/", 1)[1][:-5]] = sorted(states)
        return result


class FaceBank:
    def __init__(self, atlas, client, device):
        flat = defaultdict(list)
        for index in atlas.open:
            for name in atlas.base.catalogs["atlas_open"][index]:
                flat[name].append(int(index))
        opaque = (atlas.base.templates[:, 0, :, 3] == 1).all(-1)
        models = resolve_states(client, {name: index for index, name in enumerate(atlas.assets) if opaque[index]})
        ids = atlas.open.tolist()
        index = {original: local for local, original in enumerate(ids)}
        self.names = sorted(flat)
        self.lookup = {name: i for i, name in enumerate(self.names)}
        self.closed = np.array([name in atlas.base.support["atlas_closed"] for name in self.names])
        self.sprites = [np.asarray([index[i] for i in flat[name]], dtype=np.intp) for name in self.names]
        self.edge_names = np.repeat(np.arange(len(self.names)), [len(a) for a in self.sprites])
        self.edge_sprites = np.concatenate(self.sprites)
        states = [(i, [index[sprite] for sprite in row]) for i, name in enumerate(self.names)
                  for row in models.get(name, ())]
        self.state_names = np.asarray([i for i, _ in states], dtype=np.intp)
        self.state_sprites = np.asarray([row for _, row in states], dtype=np.intp)
        self.modeled_names = np.unique(self.state_names)
        self.fallback = ~np.isin(np.arange(len(self.names)), self.modeled_names)
        self.num_sprites = len(ids)
        self.assets = [atlas.assets[i] for i in ids]
        self.closed_sprites = len(atlas.closed)
        self.device = device
        self.template_gray = torch.as_tensor(atlas.gray[ids], device=device)
        self.template_chroma = torch.as_tensor(atlas.chroma[ids], device=device)
        self.alpha = torch.as_tensor(atlas.base.templates[ids, :, :, 3], device=device)
        self.synthetic_check(atlas, ids, models)

    def facts(self):
        return dict(closed_ids=int(self.closed.sum()), closed_sprites=self.closed_sprites,
                    expanded_ids=len(self.names), expanded_sprites=self.num_sprites,
                    closed_coherent_ids=int(self.closed[self.modeled_names].sum()),
                    expanded_coherent_ids=len(self.modeled_names), coherent_models=len(self.state_names),
                    fallback_count=int(self.fallback.sum()))

    def synthetic_check(self, atlas, ids, models):
        bark, end = [atlas.assets.index("minecraft:block/" + name) for name in ("oak_log", "oak_log_top")]
        expected = {tuple(end if axis == side // 2 else bark for side in range(6)) for axis in range(3)}
        if set(models["minecraft:oak_log"]) != expected:
            raise ValueError("The source oak axis states did not resolve to three coherent bark/end maps")
        if any(tuple([bark] * 6) == state for state in models["minecraft:oak_log"]):
            raise ValueError("Oak Log cannot have bark on all faces")
        mask = np.ones(atlas.gray.shape[-1], dtype=bool)
        rgb = atlas.base.templates[[end, bark], 0, :, :3]
        scores = self.crop_batch(rgb, mask)[2]
        oak = self.lookup["minecraft:oak_log"]
        for row, sprite in enumerate((end, bark)):
            if scores[row, ids.index(sprite)] > 1e-5:
                raise ValueError("Synthetic oak end and bark did not match their exact atlas templates")
        faces = [SIDES.index(DIRECTIONS[key]) for key in ("up", "east")]
        valid = self.state_costs(scores, faces, self.face_costs(scores), verify=True)[oak]
        conflict = scores[[0, 0]]
        invalid = self.state_costs(conflict, faces, self.face_costs(conflict), verify=True)[oak]
        if valid > 1e-5 or invalid <= valid + .001:
            raise ValueError("Two oak end-grain crops on orthogonal faces must contradict one oak axis state")
        furnace_front = atlas.assets.index("minecraft:block/furnace_front")
        east = SIDES.index(turn(DIRECTIONS["north"], "y", 90))
        if east != SIDES.index(DIRECTIONS["east"]) or not any(
                state[east] == furnace_front for state in models["minecraft:furnace"]):
            raise ValueError("Vanilla east-facing furnace did not resolve its front texture")

    def crop_batch(self, samples, mask):
        """Reuse the legacy pattern/chroma terms for every retrieved sprite and eight UV variants."""
        device = self.device
        samples = torch.as_tensor(samples, device=device)
        gray = samples @ torch.as_tensor(LUMA, device=device)
        chroma = torch.stack((samples[..., 0] - samples[..., 1], samples[..., 2] - samples[..., 1]), -1)
        chroma /= gray[..., None] + .10
        selected = torch.as_tensor(np.flatnonzero(mask), device=device)
        alpha = self.alpha.index_select(-1, selected)[None]
        t_gray = self.template_gray.index_select(-1, selected)[None]
        t_chroma = self.template_chroma.index_select(-2, selected)[None]
        gray = gray[:, None, None, :]
        weights = alpha.sum(-1).clamp_min(1e-8)
        q_mean = (gray * alpha).sum(-1) / weights
        t_mean = (t_gray * alpha).sum(-1) / weights
        q_delta = gray - q_mean[..., None]
        t_delta = t_gray - t_mean[..., None]
        q_std = ((q_delta.square() * alpha).sum(-1) / weights).sqrt()
        t_std = ((t_delta.square() * alpha).sum(-1) / weights).sqrt()
        q_norm = q_delta / q_std.clamp_min(CONTRAST_FLOOR)[..., None]
        t_norm = t_delta / t_std.clamp_min(CONTRAST_FLOOR)[..., None]
        left, right = (torch.as_tensor(x, dtype=torch.long, device=device) for x in neighbor_indices(mask))
        edge_weights = alpha[..., left] * alpha[..., right]
        q_edge = (q_norm[..., left] - q_norm[..., right]).abs()
        t_edge = (t_norm[..., left] - t_norm[..., right]).abs()
        edge = ((q_edge - t_edge).square() * edge_weights).sum(-1) / edge_weights.sum(-1).clamp_min(1e-8)
        penalty = .50 * (1 - alpha.mean(-1))
        pattern = (PATTERN_WEIGHT * ((q_norm - t_norm).square() * alpha).sum(-1) / weights
                   + EDGE_WEIGHT * edge + .10 * ((q_std + CONTRAST_FLOOR) / (t_std + CONTRAST_FLOOR)).log().square()
                   + penalty)
        difference = chroma[:, None, None] - t_chroma
        color = (difference.square().sum(-1) * alpha).sum(-1) / weights
        color += .25 * ((difference * alpha[..., None]).sum(-2) / weights[..., None]).square().sum(-1)
        color += .04 * ((q_mean + .10) / (t_mean + .10)).log().square() + .20 * penalty
        patterned, variant = pattern.min(-1)
        same_uv_color = color.gather(-1, variant[..., None])[..., 0]
        raw_gray = gray[:, 0, 0]
        absolute = raw_gray.std(-1, correction=0)
        relative = absolute / (raw_gray.mean(-1) + .10)
        normal = torch.where(absolute[:, None] >= TEXTURED_THRESHOLD,
                             patterned + 4 * same_uv_color, color.min(-1).values)
        result = torch.stack((patterned, same_uv_color, normal)).cpu().numpy()
        return *result, absolute.cpu().numpy(), relative.cpu().numpy()

    def score_crops(self, crops, rgb):
        by_mask = defaultdict(list)
        for key, (xy, mask, _, _) in crops.items():
            by_mask[mask.tobytes()].append((key, xy, mask))
        result = {}
        for group in by_mask.values():
            batch = 4 if self.device == 'cuda' else 1
            for offset in range(0, len(group), batch):
                chunk = group[offset:offset + batch]
                mask = chunk[0][2]
                pixels = [rgb[xy[mask, 1], xy[mask, 0]] for _, xy, _ in chunk]
                p, c, normal, absolute, relative = self.crop_batch(np.asarray(pixels), mask)
                for i, (key, _, _) in enumerate(chunk):
                    result[key] = (p[i], c[i], normal[i], float(absolute[i]), float(relative[i]))
        return result

    def face_costs(self, scores):
        """Marginalize each side's candidate texture, keeping a score for every block ID."""
        out = np.full((len(scores), len(self.names)), np.inf, dtype=np.float32)
        for row, evidence in zip(out, scores, strict=True):
            np.minimum.at(row, self.edge_names, evidence[self.edge_sprites])
        return out

    def state_costs(self, scores, faces, flat, *, verify=False):
        out = flat.mean(0)
        known = np.asarray(faces) >= 0
        if not known.any():
            return out
        face_scores = scores[known]
        state_matches = face_scores[np.arange(len(face_scores)), self.state_sprites[:, np.asarray(faces)[known]]]
        if verify:
            # First-face ties keep every state whose predicted texture best fits that face.
            proposals = np.full(len(self.names), np.inf, dtype=np.float32)
            np.minimum.at(proposals, self.state_names, state_matches[:, 0])
            keep = state_matches[:, 0] <= proposals[self.state_names] + 1e-6
        else:
            keep = np.ones(len(self.state_names), dtype=bool)
        out[self.modeled_names] = np.inf
        missing = flat[~known].sum(0)
        joint = (state_matches[keep].sum(-1) + missing[self.state_names[keep]]) / len(faces)
        np.minimum.at(out, self.state_names[keep], joint)
        return out

    def ranks(self, faces, values):
        gray, color, normal = [np.array([row[i] for row in values]) for i in range(3)]
        absolute = [row[3] for row in values]
        low = np.array([row[4] < RELATIVE_THRESHOLD for row in values])
        def best(cost):
            return self.names[int(cost.argmin())]

        per_face = self.face_costs(normal)
        flat = per_face.mean(0)
        opened = self.state_costs(normal, faces, per_face)
        gray_by_face = self.face_costs(gray)
        gray_cost = gray_by_face.mean(0)
        base = best(flat)
        relative = best(np.where(low[:, None], gray_by_face, per_face).mean(0))
        gray_name = best(gray_cost)
        corroboration = base
        if any(value < TEXTURED_THRESHOLD for value in absolute) and gray_name != base:
            winners = set()
            gray_idx, base_idx = self.lookup[gray_name], self.lookup[base]
            for face, face_gray in zip(faces, gray_by_face, strict=True):
                if face >= 0 and face_gray[gray_idx] < face_gray[base_idx]:
                    winners.add(face // 2)
            if len(winners) >= 2:
                corroboration = gray_name
        shortlist = np.sort(gray_cost)[GRAY_FINALISTS - 1]
        chroma = base
        if any(value < TEXTURED_THRESHOLD for value in absolute):
            candidates = gray_cost <= shortlist
            colors = np.full_like(gray_by_face, np.inf)
            edges = candidates[self.edge_names]
            names, sprites = self.edge_names[edges], self.edge_sprites[edges]
            for index, row in enumerate(colors):
                fit = gray[index, sprites] <= gray_by_face[index, names] + 1e-6
                np.minimum.at(row, names[fit], color[index, sprites[fit]])
            chroma = best(colors.mean(0))
        verified = best(opened)
        proposed = False
        strongest = np.sort(per_face[0])
        distinct_sprites = np.sort(normal[0])
        next_sprite = distinct_sprites[distinct_sprites > distinct_sprites[0] + 1e-6]
        if (faces[0] >= 0 and len({side // 2 for side in faces if side >= 0}) >= 2
                and len(next_sprite) and next_sprite[0] > 1.10 * distinct_sprites[0] + 1e-6):
            hypothesis = self.state_costs(normal, faces, per_face, verify=True)
            keep = per_face[0] <= strongest[GRAY_FINALISTS - 1]
            verified = best(np.where(keep, hypothesis, np.inf))
            proposed = True
        return (dict(open_single=best(per_face[0]), open_all=base, open_state=best(opened),
                     open_state_verified=verified, closed_all=best(np.where(self.closed, flat, np.inf)),
                     relative_gray=relative, corroborated_gray=corroboration, gray_then_color=chroma), proposed)

    def matching_sprites(self, material, faces, values):
        """Return each chosen source sprite under the same joint state cost as the expanded arm."""
        material_index = self.lookup[material]
        normal = np.asarray([row[2] for row in values])
        known = np.asarray(faces) >= 0
        coherent = self.state_sprites[self.state_names == material_index][:, np.asarray(faces)[known]]
        catalog = self.sprites[material_index]
        picks = catalog[normal[:, catalog].argmin(-1)]
        if len(coherent):
            picks[known] = coherent[normal[known][np.arange(known.sum()), coherent].mean(-1).argmin()]
        return [self.assets[i] for i in picks]
