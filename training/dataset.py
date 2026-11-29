"""Only this training/evaluation boundary reads producer labels."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame(root, entry, split):
    name = entry["id"]
    if split not in ("train", "validation") or Path(name).name != name or name in (".", ".."):
        raise ValueError("Expected a development frame ID and split")
    folder = root / "frames" / name
    receipt = folder / "frame.json"
    if digest(receipt) != entry["frame_sha256"]:
        raise ValueError("Frame receipt changed")
    record = json.loads(receipt.read_text())
    if record["id"] != name or record["split"] != split:
        raise ValueError("Frame identity or split mismatch")
    for file in ("rgb.png", "labels.json", "labels.npz"):
        if digest(folder / file) != record["files"][file]:
            raise ValueError(f"Capture changed: {file}")
    with np.load(folder / "labels.npz", allow_pickle=False) as data:
        owners = data["face_id"].copy()
    with Image.open(folder / "rgb.png") as rgb:
        if rgb.size != owners.shape[::-1]:
            raise ValueError("RGB and owner map differ in size")
    labels = json.loads((folder / "labels.json").read_text())
    faces = {f["id"]: f["block"] for f in labels["faces"]}
    blocks = {b["id"]: b for b in labels["blocks"]}
    visible = {int(fid): blocks[faces[int(fid)]] for fid in np.unique(owners) if fid > 0}
    return folder / "rgb.png", owners, visible


def targets(owners, visible, size, vocabulary):
    small = Image.fromarray(owners.astype(np.int32)).resize(size, Image.Resampling.NEAREST)
    ids = np.asarray(small)
    classes = np.zeros(ids.shape, dtype=np.int64)
    xyz = np.zeros((3, *ids.shape), dtype=np.float32)
    origin = np.min([b["xyz_world"] for b in visible.values()], axis=0)
    for fid in np.unique(ids[ids > 0]):
        block = visible[int(fid)]
        mask = ids == fid
        classes[mask] = vocabulary[block["block_id"]]
        xyz[:, mask] = (block["xyz_world"] - origin)[:, None]
    return classes, xyz
