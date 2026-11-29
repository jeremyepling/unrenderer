import argparse
import json
from pathlib import Path

import torch

from .model import Reader, image_tensor


@torch.inference_mode()
def predict(image, checkpoint):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["version"] != 1:
        raise ValueError("Unsupported checkpoint")
    model = Reader(len(saved["materials"]))
    model.load_state_dict(saved["weights"])
    logits, xyz = model.eval()(image_tensor(image, tuple(saved["size"]))[None])
    confidence, ids = logits[0].softmax(0).max(0)
    builds = {}
    for y, x in (ids > 0).nonzero().tolist():
        point = tuple(xyz[0, :, y, x].round().int().tolist())
        score = confidence[y, x].item()
        if point not in builds or score > builds[point]["material_score"]:
            builds[point] = dict(xyz=point, block_id=saved["materials"][ids[y, x].item()-1],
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
