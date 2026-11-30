"""Extend the frozen MoGe upright orientation bank without changing its source loss."""

from itertools import product

import numpy as np

from evaluation.camera_relative_pilot import pose_angles
from evaluation.pretrained_normal_pose import (
    LOSS_TIE_TOLERANCE, MIN_LOSS_IMPROVEMENT, MIN_NORMAL_SAMPLES, NORMAL_STRIDE,
    PITCH_OFFSETS, YAW_OFFSETS, axis_loss, upright_rotation,
)


WIDE_YAW_OFFSETS = tuple(range(-30, 31, 6))
WIDE_ABSOLUTE_PITCHES = tuple(range(-12, 45, 4))
PITCH_LIMIT = 89


def orientation_candidates(pitch):
    yield 0, pitch, "rgb"
    for dy, dp in product(YAW_OFFSETS, PITCH_OFFSETS):
        if (dy, dp) != (0, 0) and abs(pitch + dp) < PITCH_LIMIT:
            yield dy, pitch + dp, "legacy"
    for dy, absolute_pitch in product(WIDE_YAW_OFFSETS, WIDE_ABSOLUTE_PITCHES):
        yield dy, absolute_pitch, "wide"


def choose_wide_rotation(rotation, normals, valid):
    """Use only frozen RGB pose and valid MoGe normals to choose an upright orientation."""
    lengths = np.linalg.norm(normals, axis=-1)
    keep = valid & np.isfinite(normals).all(-1) & (lengths > 1e-8)
    samples = (normals[keep] / lengths[keep, None])[::NORMAL_STRIDE].astype(np.float64)
    yaw, pitch = map(float, pose_angles(rotation))
    if len(samples) < MIN_NORMAL_SAMPLES:
        return rotation, dict(sampled_patches=len(samples), proposed_offset_degrees=[0, 0],
                              applied_offset_degrees=[0, 0], applied_yaw_pitch_degrees=[yaw, pitch],
                              selected_bank="rgb", reason="insufficient valid normal samples")

    original_loss = axis_loss(samples, rotation)
    candidates = []
    seen = set()
    for dy, candidate_pitch, bank in orientation_candidates(pitch):
        key = dy, round(candidate_pitch, 10)
        if key in seen:
            continue
        seen.add(key)
        candidate = rotation if bank == "rgb" else upright_rotation(yaw + dy, candidate_pitch)
        loss = original_loss if bank == "rgb" else axis_loss(samples, candidate)
        candidates.append((loss, dy, candidate_pitch - pitch, bank, candidate))
    optimum = min(row[0] for row in candidates)
    tied = [row for row in candidates if row[0] <= optimum + LOSS_TIE_TOLERANCE]
    best, dy, dp, bank, proposed = min(tied, key=lambda row: (row[1] ** 2 + row[2] ** 2, row[1], row[2]))
    apply = bank != "rgb" and original_loss - best >= MIN_LOSS_IMPROVEMENT
    selected = proposed if apply else rotation
    return selected, dict(
        sampled_patches=len(samples), tested_orientations=len(candidates), proposed_offset_degrees=[dy, dp],
        applied_offset_degrees=[dy, dp] if apply else [0, 0],
        applied_yaw_pitch_degrees=pose_angles(selected), proposed_bank=bank, selected_bank=bank if apply else "rgb",
        original_axis_loss=original_loss, best_axis_loss=best, selected_axis_loss=best if apply else original_loss,
        reason="applied" if apply else "below minimum improvement or original orientation won",
    )


def self_test():
    from evaluation.pretrained_normal_pose import choose_rotation

    baseline = upright_rotation(-11, 5)
    truth = upright_rotation(13, 28)
    normals = np.resize(truth.T, (12, 24, 3))
    valid = np.ones(normals.shape[:2], dtype=bool)
    selected, audit = choose_wide_rotation(baseline, normals, valid)
    np.testing.assert_allclose(selected, truth, atol=1e-12)
    np.testing.assert_allclose(audit["applied_offset_degrees"], [24, 23], atol=1e-12)
    assert audit["selected_bank"] == "wide"
    assert audit["best_axis_loss"] < choose_rotation(baseline, normals, valid)[1]["best_axis_loss"]

    old_truth = upright_rotation(-5, 9)
    old_normals = np.resize(old_truth.T, normals.shape)
    selected, legacy_choice = choose_wide_rotation(baseline, old_normals, valid)
    np.testing.assert_allclose(selected, old_truth, atol=1e-12)
    assert legacy_choice["selected_bank"] == "legacy"

    aligned = np.resize(baseline.T, normals.shape)
    selected, unchanged = choose_wide_rotation(baseline, aligned, valid)
    assert selected is baseline and unchanged["applied_offset_degrees"] == [0, 0]
    assert choose_wide_rotation(baseline, aligned, np.zeros_like(valid))[0] is baseline
    assert len(WIDE_YAW_OFFSETS) == 11 and len(WIDE_ABSOLUTE_PITCHES) == 15


if __name__ == "__main__":
    self_test()
    print("Wide normal pose signs, wider recovery, retained legacy candidate and exact zero replay passed")
