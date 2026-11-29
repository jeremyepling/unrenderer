import argparse
import json
from pathlib import Path

import torch

from .model import Reader, image_tensor
from .native import NativeReader, native_rgb


@torch.inference_mode()
def predict(image, checkpoint):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["version"] == 2:
        model = NativeReader(len(saved["materials"]))
        rgb = native_rgb(image)
        if (rgb.shape[-1], rgb.shape[-2]) != tuple(4*n for n in saved["size"]):
            raise ValueError("Native pilot checkpoint requires its original image dimensions")
    elif saved["version"] == 1:
        model = Reader(len(saved["materials"]))
        rgb = image_tensor(image, tuple(saved["size"]))
    else:
        raise ValueError("Unsupported checkpoint")
    model.load_state_dict(saved["weights"])
    logits, xyz = model.eval()(rgb[None])[:2]
    confidence, ids = logits[0].softmax(0).max(0)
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
    args = parser.parse_args()
    with args.out.open("x") as output:
        json.dump(predict(args.image, args.checkpoint), output)


if __name__ == "__main__":
    main()
