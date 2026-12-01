"""Factorized atlas ranking with an exact spatial-RGB control and shared candidate beam."""

import json

import numpy as np
from PIL import Image

from evaluation.material_atlas_probe import (GRID, SHORTLIST, TOP_K, describe, exposure_error,
                                              load_atlas)


LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
CONTRAST_FLOOR = .018
TEXTURED_THRESHOLD = .035
PATTERN_WEIGHT = .75
EDGE_WEIGHT = .25
PATTERN_RERANK_SPRITES = 12
BEAM = 64
GRID_POINT_COUNT = GRID**2
FULL = np.ones(GRID_POINT_COUNT, dtype=bool)
LOCAL = np.zeros((GRID, GRID), dtype=bool)
LOCAL[GRID // 4:3 * GRID // 4, GRID // 4:3 * GRID // 4] = True
LOCAL = LOCAL.ravel()


def weighted_mean(values, weights):
    return np.sum(values * weights, axis=-1) / np.maximum(weights.sum(-1), 1e-8)


def opponent(rgb, gray):
    return np.stack((rgb[..., 0] - rgb[..., 1], rgb[..., 2] - rgb[..., 1]), axis=-1) / (gray[..., None] + .10)


def neighbor_indices(mask):
    positions = np.full(GRID_POINT_COUNT, -1, dtype=np.int16)
    positions[mask] = np.arange(mask.sum())
    square = positions.reshape(GRID, GRID)
    a = np.r_[square[:, :-1].ravel(), square[:-1, :].ravel()]
    b = np.r_[square[:, 1:].ravel(), square[1:, :].ravel()]
    use = (a >= 0) & (b >= 0)
    return a[use], b[use]


def flat_signature(rgb, gray, alpha):
    mean = weighted_mean(gray, alpha)
    contrast = np.sqrt(weighted_mean((gray - mean[..., None])**2, alpha))
    colors = opponent(rgb, gray)
    chroma = np.stack([weighted_mean(colors[..., i], alpha) for i in range(2)], axis=-1)
    return mean, contrast, chroma


def structural_signature(gray, alpha, mask):
    left, right = neighbor_indices(mask)
    weights = alpha[left] * alpha[right]
    contrast = np.sqrt(weighted_mean((gray - weighted_mean(gray, alpha))**2, alpha))
    edge = np.sqrt(weighted_mean((gray[left] - gray[right])**2, weights))
    return np.log(np.array([contrast, edge]) + CONTRAST_FLOOR)


def spatial_rgb(samples, color, alpha, rough):
    signal = np.einsum("cvs,s->cv", alpha, (samples**2).sum(axis=1))
    correlation = np.einsum("cvs,cvsp,sp->cv", alpha, color, samples)
    energy = np.einsum("cvs,cvsp,cvsp->cv", alpha, color, color)
    channels = np.maximum(3 * alpha.sum(axis=-1), 1e-8)
    return (exposure_error(signal, correlation, energy, channels) + .10 * (1 - alpha.mean(-1))
            + .25 * rough[:, None])


class PatternAtlas:
    def __init__(self, directory, vocabulary):
        self.base = load_atlas(directory, set(vocabulary))
        self.assets = []
        info = json.loads((directory / "atlas.json").read_text(encoding="utf-8"))
        with Image.open(directory / info["atlas"]) as image:
            for row in sorted(info["textures"], key=lambda item: item["id"]):
                if row["face_blocks"]:
                    x, y, w, h = row["rect"]
                    sprite = image.crop((x, y, x + w, y + h)).convert("RGBA")
                    resized = sprite.resize((GRID, GRID), Image.Resampling.BOX)
                    if (np.asarray(resized)[..., 3] >= 128).any():
                        self.assets.append(row["id"])
        if len(self.assets) != len(self.base.templates):
            raise ValueError("Atlas texture and asset indices differ")
        color = self.base.templates[..., :3]
        self.gray = color @ LUMA
        self.chroma = opponent(color, self.gray)
        alpha = self.base.templates[..., 3]
        gray = self.gray[:, 0]
        self.mean, _, self.chroma_mean = flat_signature(color[:, 0], gray, alpha[:, 0])
        self.structure = np.array([structural_signature(row, mask, FULL) for row, mask in zip(gray, alpha[:, 0])])
        self.closed = self.base.eligible["atlas_closed"]
        self.open = self.base.eligible["atlas_open"]

    def combine(self, errors, indices, catalog):
        mapping = self.base.catalogs[catalog]
        variant = errors.argmin(axis=1)
        values = errors[np.arange(len(variant)), variant]
        ordered = np.lexsort((indices, values))
        options = {}
        for i in ordered:
            for block in sorted(mapping[indices[i]]):
                if block not in options:
                    options[block] = [int(indices[i]), int(variant[i]), float(values[i])]
            if len(options) >= TOP_K:
                break
        sorted_names = sorted(options, key=lambda block: (options[block][2], block))[:TOP_K]
        # Include sprites tied at the cutoff so lexical ID still matches the pinned atlas.
        if sorted_names:
            cutoff = options[sorted_names[-1]][2]
            for i in ordered[values[ordered] == cutoff]:
                for block in mapping[indices[i]]:
                    options.setdefault(block, [int(indices[i]), int(variant[i]), float(values[i])])
            sorted_names = sorted(options, key=lambda block: (options[block][2], block))[:TOP_K]
        return {"top": sorted_names, "sprite": [options[name][:2] for name in sorted_names],
                "cost": [options[name][2] for name in sorted_names]}

    def ranks(self, pixels, samples, mask, *, verify=False):
        if len(samples) < 6:
            raise ValueError("Pattern comparison requires at least six shared grid samples")
        descriptor = describe(pixels)
        rough_rgb = exposure_error((descriptor**2).sum(), self.base.descriptors @ descriptor,
                                   self.base.energy, len(descriptor))
        legacy_open = self.open[np.argsort(rough_rgb[self.open], kind="stable")[:SHORTLIST]]
        legacy_closed = self.closed[np.argsort(rough_rgb[self.closed], kind="stable")[:SHORTLIST]]
        gray = samples @ LUMA
        chroma = opponent(samples, gray)
        structure = structural_signature(gray, np.ones(len(gray), dtype=np.float32), mask)
        rough_pattern = ((self.structure - structure)**2).sum(-1)
        rough_color = ((self.chroma_mean - chroma.mean(0))**2).sum(-1)
        rough_color += .04 * np.log((gray.mean() + .10) / (self.mean + .10))**2
        extra = [self.open[np.argsort(cue[self.open], kind="stable")[:BEAM]] for cue in (rough_pattern, rough_color)]
        indices = np.unique(np.r_[self.closed, legacy_open, *extra])
        templates = self.base.templates[indices][:, :, mask]
        alpha = templates[..., 3]
        alpha_cost = .50 * (1 - alpha.mean(-1))
        rgb = spatial_rgb(samples, templates[..., :3], alpha, rough_rgb[indices])
        patterns, colors = self.factor_errors(indices, mask, alpha, gray, chroma)
        patterns += alpha_cost
        colors += .20 * alpha_cost
        textured = gray.std() >= TEXTURED_THRESHOLD
        arms = {"closed": (legacy_closed, self.closed), "open": (legacy_open, indices)}
        result = {"luma_std": float(gray.std()), "matches": {}}
        for catalog, (legacy_ids, shared_ids) in arms.items():
            legacy = np.searchsorted(indices, legacy_ids)
            shared = np.searchsorted(indices, shared_ids)
            atlas_name = "atlas_" + catalog
            pattern_min = patterns[shared].min(axis=1)
            # The beam is formed from sprite pattern scores. Color is considered after that choice.
            order = np.argsort(pattern_min, kind="stable")[:PATTERN_RERANK_SPRITES]
            finalists = shared[order] if textured else shared
            if textured:
                # Require the orientation that supplied the best pattern for each finalist.
                p_variant = patterns[finalists].argmin(axis=1)
                r = np.arange(len(finalists))
                mixed = np.full((len(finalists), 8), np.inf, dtype=np.float32)
                mixed[r, p_variant] = patterns[finalists][r, p_variant] + 4 * colors[finalists][r, p_variant]
            else:
                mixed = colors[finalists]
            values = {
                "rgb_pinned": self.combine(rgb[legacy], legacy_ids, atlas_name),
                "rgb_common": self.combine(rgb[shared], shared_ids, atlas_name),
                "pattern": self.combine(patterns[shared], shared_ids, atlas_name),
                "chroma": self.combine(colors[shared], shared_ids, atlas_name),
                "pattern_then_chroma": self.combine(mixed, indices[finalists], atlas_name),
            }
            result["matches"][catalog] = values
        if verify:
            baseline, _ = self.base.rank_with_scores(pixels, samples, mask)
            if any(result["matches"][name]["rgb_pinned"]["top"] != baseline["atlas_" + name] for name in arms):
                raise ValueError("Spatial RGB control did not replay Atlas.rank_with_scores")
        return result

    def factor_errors(self, indices, mask, alpha, gray, chroma):
        t_gray = self.gray[indices][:, :, mask]
        q_mean = weighted_mean(gray, alpha)
        t_mean = weighted_mean(t_gray, alpha)
        q_delta = gray - q_mean[..., None]
        t_delta = t_gray - t_mean[..., None]
        q_std = np.sqrt(weighted_mean(q_delta**2, alpha))
        t_std = np.sqrt(weighted_mean(t_delta**2, alpha))
        q_norm = q_delta / np.maximum(q_std[..., None], CONTRAST_FLOOR)
        t_norm = t_delta / np.maximum(t_std[..., None], CONTRAST_FLOOR)
        pattern = weighted_mean((q_norm - t_norm)**2, alpha)
        left, right = neighbor_indices(mask)
        edge_weights = alpha[..., left] * alpha[..., right]
        q_edges = np.abs(q_norm[..., left] - q_norm[..., right])
        t_edges = np.abs(t_norm[..., left] - t_norm[..., right])
        edges = weighted_mean((q_edges - t_edges)**2, edge_weights)
        contrast = np.log((q_std + CONTRAST_FLOOR) / (t_std + CONTRAST_FLOOR))**2
        structure = PATTERN_WEIGHT * pattern + EDGE_WEIGHT * edges + .10 * contrast
        t_chroma = self.chroma[indices][:, :, mask]
        difference = chroma - t_chroma
        color = weighted_mean((difference**2).sum(-1), alpha)
        color += .25 * sum(weighted_mean(difference[..., axis], alpha)**2 for axis in range(2))
        color += .04 * np.log((q_mean + .10) / (t_mean + .10))**2
        return structure, color
