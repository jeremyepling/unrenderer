"""Measure CUDA model forward timing and replay parity on frozen source builds."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product-neighbor-filter"))
from neighbor_filter import (CAMERA_RUN, COHORT, DATASET_ROOT, MULTIPLIER, PREVIOUS_RUN,
                             filtered_builds, frozen_entries, load_source_model, pinned_artifacts, replay,
                             verify_replay)
from training.dataset import digest


class TransferBoundary:
    def __init__(self, network, device):
        self.network = deepcopy(network).to(device).eval()
        self.device = device
        self.network_seconds = self.boundary_seconds = 0

    def __call__(self, tensor):
        start = perf_counter()
        source = tensor.to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        begin_network = perf_counter()
        predictions = self.network(source)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.network_seconds += perf_counter() - begin_network
        result = tuple(value.cpu() for value in predictions)
        self.boundary_seconds += perf_counter() - start
        return result


def identity(build):
    return {tuple(row["xyz"]): (row["block_id"], tuple(row["evidence_xy"])) for row in build["blocks"]}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--all", action="store_true", help="Use the complete locked 36-frame panel")
    parser.add_argument("--compare-filter", action="store_true", help="Also check the adjacency filtered outputs")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the run environment")
    free, total = torch.cuda.mem_get_info()
    if free < 4 * (1 << 30):
        raise RuntimeError("Need 4 GiB of free memory for the bounded timing probe")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    artifacts = pinned_artifacts(PREVIOUS_RUN, COHORT, CAMERA_RUN)
    entries = frozen_entries(PREVIOUS_RUN, COHORT)
    indexes = range(len(entries)) if args.all else (0, 5, 10, 15, 20, 25, 30, 35)
    selection = [entries[i] for i in indexes]
    model, reader, weights, rays, calibration = load_source_model(CAMERA_RUN)
    builds = {}
    selections = {}
    timing = {}
    for device in ("cpu", "cuda"):
        m, r = TransferBoundary(model, device), TransferBoundary(reader, device)
        live = (m, r, weights, rays, calibration)
        cache = PREVIOUS_RUN / "charts"
        # Allow both implementations one warm-up input before timed measurements.
        name, sha, meta = selection[0]
        replay(DATASET_ROOT / "frames" / name / "rgb.png", sha, meta, cache, live)
        m.boundary_seconds = m.network_seconds = r.boundary_seconds = r.network_seconds = 0
        clock = perf_counter()
        builds[device] = {}
        selections[device] = {}
        filter_elapsed = 0
        for name, sha, meta in selection:
            rgb = DATASET_ROOT / "frames" / name / "rgb.png"
            build, *fields, _ = replay(rgb, sha, meta, cache, live)
            if device == "cpu":
                verify_replay(PREVIOUS_RUN / "builds" / MULTIPLIER / (name + ".json"), build)
            builds[device][name] = build
            if args.compare_filter:
                filter_start = perf_counter()
                selections[device][name] = identity(filtered_builds(build, *fields, rgb)[0]["adjacency"][0])
                filter_elapsed += perf_counter() - filter_start
        timing[device] = dict(replay_seconds=perf_counter()-clock-filter_elapsed, material_forward=m.network_seconds,
                              camera_forward=r.network_seconds, network_and_transfers=m.boundary_seconds+r.boundary_seconds,
                              filter_seconds=filter_elapsed)
    rows = []
    for name in builds["cpu"]:
        cpu, gpu = builds["cpu"][name], builds["cuda"][name]
        a,b = identity(cpu),identity(gpu)
        cpu_scores = {tuple(block["xyz"]): block["material_score"] for block in cpu["blocks"]}
        gpu_scores = {tuple(block["xyz"]): block["material_score"] for block in gpu["blocks"]}
        rows.append(dict(id=name, cpu_outputs=len(a), cuda_outputs=len(b),
                         changed_coordinates=len(a.keys() ^ b.keys()),
                         changed_ids=sum(a[p][0]!=b[p][0] for p in a.keys()&b.keys()),
                         changed_evidence=sum(a[p][1]!=b[p][1] for p in a.keys()&b.keys()),
                         max_confidence_difference=max(abs(cpu_scores[p]-gpu_scores[p]) for p in a.keys()&b.keys()),
                         adjacency_matches=(selections["cpu"][name] == selections["cuda"][name]
                                            if args.compare_filter else None),
                         same_json=cpu == gpu))
    result = dict(timing=timing, gpu=torch.cuda.get_device_name(), free_bytes_before=free, total_bytes=total,
                  torch=str(torch.__version__), cpu_threads=1, tf32=False, code_sha256=digest(Path(__file__)),
                  input_hashes=artifacts, warmup_frames_per_device=1, rows=rows,
                  scope="Only the two small PyTorch readers run on CUDA. Cached maps, image decoding, NumPy chart "
                        "gate and placement remain on CPU. This checks runtime and placement parity without labels.")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(timing=timing,rows=rows),indent=2),flush=True)


if __name__=="__main__":
    main()
