"""Fit and verify a full vanilla sprite period on photographed chart support."""

from collections import Counter, defaultdict
from functools import lru_cache
import json

import numpy as np
from PIL import Image


BINS = 32
SAMPLES = 29
PITCHES = (0.5, 2 / 3, 0.75, 0.85, 0.925, 0.975, 1., 1.025, 1.075, 1.15, 1.25, 4 / 3, 1.5, 2.)
MIN_CELLS = 3  # Per spatial fold, for one shared sprite.
MAX_CELLS = 80
MIN_FIT = 0.45
MIN_VERIFY = 0.40
MIN_SCALE_MARGIN = 0.08
MIN_PHASE_MARGIN = 0.04
SCALE_MARGIN_RADIUS = 0.075  # Treat nearby scale samples as the same peak.
PHASE_MARGIN_RADIUS = 3  # Evaluate aliases at least 3/32 of a sprite away.
GRAY_WEIGHT = 0.8


def project(uv, h):
    image = np.asarray(uv) @ h[:, :2].T + h[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return image[..., :2] / image[..., 2, None]


def gray(rgb):
    return np.asarray(rgb, dtype=np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def features(tile):
    """Per-cell standardized luminance and unsigned edge strength."""
    edge_x = np.roll(tile, -1, axis=-1) - np.roll(tile, 1, axis=-1)
    edge_y = np.roll(tile, -1, axis=-2) - np.roll(tile, 1, axis=-2)
    edge = np.hypot(edge_x, edge_y)
    values = np.stack([tile, edge], axis=-3)
    mean = values.mean(axis=(-1, -2), keepdims=True)
    std = values.std(axis=(-1, -2), keepdims=True)
    return (values - mean) / np.maximum(std, 1.5)


class Atlas:
    def __init__(self, folder):
        metadata = json.loads((folder / "atlas.json").read_bytes())
        self.image = Image.open(folder / metadata["atlas"])
        self.sprites = {row["id"].split("/")[-1]: row for row in metadata["textures"]
                        if row["mapping"] == "model_face"}
        self.by_block = defaultdict(list)
        for name, row in self.sprites.items():
            for block in row["face_blocks"]:
                self.by_block[block.removeprefix("minecraft:")].append(name)

    def hint(self, cell):
        name = cell.get("texture", "").split("/")[-1].removeprefix("minecraft:")
        if name in self.sprites:
            return name
        block = cell.get("block_id", "").removeprefix("minecraft:")
        if block in self.sprites:
            return block
        choices = self.by_block.get(block, [])
        return choices[0] if len(choices) == 1 else None

    @lru_cache(maxsize=128)
    def template(self, name):
        x, y, w, h = self.sprites[name]["rect"]
        tile = np.asarray(self.image.crop((x, y, x + w, y + h)).resize((BINS, BINS), Image.Resampling.BOX))
        tile = np.flipud(gray(tile[..., :3]))  # Image y down, chart v up.
        if tile.std() < 2:
            return None
        variants = np.stack([np.rot90(image, turns) for image in (tile, np.fliplr(tile)) for turns in range(4)])
        values = features(variants)
        return np.fft.rfft2(values, axes=(-2, -1)).conj(), np.fft.rfft2(values**2, axes=(-2, -1)).conj()


def eligible_cells(chart, atlas):
    by_hint = defaultdict(list)
    for cell in chart["cells"]:
        if cell.get("fallback") or cell.get("confidence", 0) < 0.65:
            continue
        if cell.get("observed_fraction", cell.get("mask_coverage", 0)) < 0.88:
            continue
        if hint := atlas.hint(cell):
            by_hint[hint].append((cell["u"], cell["v"]))
    usable = []
    for hint, coordinates in by_hint.items():
        folds = [sorted(uv for uv in coordinates if ((uv[0] // 2 + uv[1] // 2) % 2) == fold) for fold in (0, 1)]
        if min(map(len, folds)) >= MIN_CELLS and atlas.template(hint) is not None:
            usable.append((hint, folds))
    if not usable:
        return None, None
    hint, folds = min(usable, key=lambda item: (-sum(map(len, item[1])), item[0]))
    return hint, folds


def rectify(source, cells, h):
    if len(cells) > MAX_CELLS:
        cells = [cells[index] for index in np.linspace(0, len(cells) - 1, MAX_CELLS, dtype=int)]
    interior = (np.arange(SAMPLES) + 0.5) / SAMPLES
    offsets = np.stack(np.meshgrid(interior, interior), axis=-1)
    uv = np.asarray(cells)[:, None, None, :] + offsets
    xy = project(uv, h) - 0.5  # Array index zero is the center of source pixel zero.
    size = np.asarray(source.shape[::-1])
    valid = (np.isfinite(xy) & (xy >= 0) & (xy < size - 1)).all(axis=(1, 2, 3))
    xy, uv = xy[valid], uv[valid]
    if len(xy) < MIN_CELLS:
        return None
    lower = np.floor(xy).astype(int)
    x, y = np.moveaxis(lower, -1, 0)
    fx, fy = np.moveaxis(xy - lower, -1, 0)
    tiles = (source[y, x] * (1 - fx) * (1 - fy) + source[y, x + 1] * fx * (1 - fy)
             + source[y + 1, x] * (1 - fx) * fy + source[y + 1, x + 1] * fx * fy)
    normalized = features(tiles)[:, :, 1:-1, 1:-1]
    u, v = np.moveaxis(uv[:, 1:-1, 1:-1], -1, 0).reshape(2, -1)
    return u, v, np.moveaxis(normalized, 1, 0).reshape(2, -1)


def pitch_scores(fold, pitch, template):
    u, v, values = fold
    cell = (np.floor(u * BINS / pitch).astype(int) % BINS
            + BINS * (np.floor(v * BINS / pitch).astype(int) % BINS))
    counts = np.bincount(cell, minlength=BINS**2).reshape(BINS, BINS)
    folded = np.stack([np.bincount(cell, weights=channel, minlength=BINS**2) for channel in values])
    folded = folded.reshape(2, BINS, BINS)
    freq_count = np.fft.rfft2(counts)[None, None]
    freq_image = np.fft.rfft2(folded, axes=(-2, -1))[None]
    freq_tile, freq_squared = template
    sum_tile = np.fft.irfft2(freq_count * freq_tile, axes=(-2, -1))
    sum_squared = np.fft.irfft2(freq_count * freq_squared, axes=(-2, -1))
    dot = np.fft.irfft2(freq_image * freq_tile, axes=(-2, -1))
    sum_image = values.sum(axis=1)[None, :, None, None]
    n = len(cell)
    covariance = dot - sum_image * sum_tile / n
    variance_image = (values**2).sum(axis=1)[None, :, None, None] - sum_image**2 / n
    variance_tile = np.maximum(0, sum_squared - sum_tile**2 / n)
    scores = covariance / np.maximum(np.sqrt(np.maximum(0, variance_image) * variance_tile), 1e-6)
    return GRAY_WEIGHT * scores[:, 0] + (1 - GRAY_WEIGHT) * scores[:, 1]


def fit_pattern(chart, source, atlas):
    hint, cells = eligible_cells(chart, atlas)
    if hint is None:
        return dict(reason="no single textured sprite supports both spatial folds", offers=[])
    h = np.asarray(chart["H"], dtype=np.float64)
    fit, verify = [rectify(source, fold, h) for fold in cells]
    if fit is None or verify is None:
        return dict(reason="insufficient in-bounds cells", sprite=hint, offers=[])
    template = atlas.template(hint)
    offers = []
    for pitch in PITCHES:
        scores = pitch_scores(fit, pitch, template)
        orientation, dy, dx = np.unravel_index(np.argmax(scores), scores.shape)
        verified = pitch_scores(verify, pitch, template)
        xdist = np.abs((np.arange(BINS) - dx + BINS // 2) % BINS - BINS // 2)
        ydist = np.abs((np.arange(BINS) - dy + BINS // 2) % BINS - BINS // 2)
        far = np.maximum(xdist[None, :], ydist[:, None]) >= PHASE_MARGIN_RADIUS
        offers.append(dict(pitch=pitch, phase_uv=[float(dx * pitch / BINS), float(dy * pitch / BINS)],
                           orientation=int(orientation), fit=float(scores[orientation, dy, dx]),
                           verify=float(verified[orientation, dy, dx]),
                           phase_margin=float(verified[orientation, dy, dx] - verified[:, far].max())))
    best = max(offers, key=lambda offer: offer["fit"])
    # The second fold can reject the selected fit but does not choose a different one.
    other_pitches = [offer["verify"] for offer in offers if abs(offer["pitch"] / best["pitch"] - 1) >= SCALE_MARGIN_RADIUS]
    scale_margin = best["verify"] - max(other_pitches)
    if best["fit"] < MIN_FIT or best["verify"] < MIN_VERIFY:
        reason = "weak grayscale and edge agreement"
    elif scale_margin < MIN_SCALE_MARGIN:
        reason = "ambiguous whole-sprite pitch"
    elif best["phase_margin"] < MIN_PHASE_MARGIN:
        reason = "ambiguous phase on the same sprite"
    else:
        reason = "verified"
    return dict(reason=reason, sprite=hint, fit_cells=len(cells[0]), verify_cells=len(cells[1]), best=best,
                scale_margin=scale_margin, offers=offers)


def adjusted_chart(chart, offer):
    """Carry original observed support to candidate cells without inventing support."""
    pitch = offer["pitch"]
    phase = np.asarray(offer["phase_uv"])
    transform = np.array([[pitch, 0, phase[0]], [0, pitch, phase[1]], [0, 0, 1]])
    h = np.asarray(chart["H"]) @ transform
    old = {(cell["u"], cell["v"]): cell for cell in chart["cells"] if not cell.get("fallback")
           and cell.get("confidence", 0) >= .6
           and cell.get("observed_fraction", cell.get("mask_coverage", 0)) >= .75}
    if not old:
        return dict(chart, H=h.tolist(), cells=[])
    lo = np.floor((np.min(list(old), axis=0) - phase) / pitch).astype(int)
    hi = np.ceil((np.max(list(old), axis=0) + 1 - phase) / pitch).astype(int)
    interior = (np.arange(5) + .5) / 5
    offsets = np.stack(np.meshgrid(interior, interior), axis=-1).reshape(-1, 2)
    cells = []
    for v in range(lo[1], hi[1]):
        for u in range(lo[0], hi[0]):
            recipients = np.floor((np.array([u, v]) + offsets) * pitch + phase).astype(int)
            witnesses = [old[tuple(point)] for point in recipients if tuple(point) in old]
            coverage = len(witnesses) / len(offsets)
            if coverage >= .8:
                cells.append(dict(u=u, v=v, confidence=float(np.mean([cell["confidence"] for cell in witnesses])),
                                  observed_fraction=coverage, fallback=False))
    return dict(chart, H=h.tolist(), cells=cells)
