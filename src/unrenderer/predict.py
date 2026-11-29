import argparse
import json
from pathlib import Path

import torch

from .model import Reader, image_tensor
from .native import NativeReader, native_rgb
from .group_votes import group_votes

DECODERS = ("independent", "affinity", "affinity-xyz")


@torch.inference_mode()
def predict(image, checkpoint, *, decoder="independent"):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if decoder not in DECODERS or (decoder != "independent" and saved["version"] not in (2, 3)):
        raise ValueError("Vote grouping requires a native reader checkpoint and a supported decoder")
    coordinate_sizes = saved["coordinate_sizes"] if saved["version"] == 3 else None
    if saved["version"] in (2, 3):
        model = NativeReader(len(saved["materials"]), coordinate_sizes)
        rgb = native_rgb(image)
        if (rgb.shape[-1], rgb.shape[-2]) != tuple(4*n for n in saved["size"]):
            raise ValueError("Native pilot checkpoint requires its original image dimensions")
    elif saved["version"] == 1:
        model = Reader(len(saved["materials"]))
        rgb = image_tensor(image, tuple(saved["size"]))
    else:
        raise ValueError("Unsupported checkpoint")
    model.load_state_dict(saved["weights"])
    outputs = model.eval()(rgb[None])
    logits, xyz = outputs[:2]
    if coordinate_sizes is not None:
        xyz = torch.stack([axis.argmax(1) for axis in xyz.split(coordinate_sizes, dim=1)], dim=1)
    confidence, ids = logits[0].softmax(0).max(0)
    if decoder != "independent":
        blocks = group_votes(ids.numpy(), confidence.numpy(), xyz[0].permute(1, 2, 0).numpy(),
                             outputs[2][0].numpy(), saved["materials"],
                             limit_position_step=decoder == "affinity-xyz")
        return dict(version=1, evidence_size=saved["size"], blocks=blocks)
    points = xyz[0].round().int().permute(1, 2, 0).tolist()
    materials = ids.tolist()
    scores = confidence.tolist()
    builds = {}
    for y, x in (ids > 0).nonzero().tolist():
        point = tuple(points[y][x])
        score = scores[y][x]
        if point not in builds or score > builds[point]["material_score"]:
            builds[point] = dict(xyz=point, block_id=saved["materials"][materials[y][x]-1],
                                 evidence_xy=[x, y], material_score=score)
    return dict(version=1, evidence_size=saved["size"], blocks=list(builds.values()))


def main():
    parser = argparse.ArgumentParser()
    for arg in ("image", "checkpoint", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--decoder", choices=DECODERS, default="independent")
    args = parser.parse_args()
    with args.out.open("x") as output:
        json.dump(predict(args.image, args.checkpoint, decoder=args.decoder), output)


if __name__ == "__main__":
    main()
