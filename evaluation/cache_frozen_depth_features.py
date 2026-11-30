"""Expose a frozen Depth Anything V2 Small encoder tensor and cache it for a fixed probe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from evaluation.cache_pretrained_normals import source_receipts
from evaluation.pretrained_normal_audit import DEPTH_SHA256
from training.dataset import digest


ENCODER_FEATURE = "/blocks.11/Add_1_output_0"
PATCH_SIZE = 14
CHANNELS = 384
COHORTS = {
    "e9a61164ddc1024ca535bfb65849b75fe7f6fe95353e6db813e5dfd693986c75": ("train", "train", 48),
    "9675952400e72361f7d10cf5732316dcf13dc6f60151903f5413aa78844cc69e": ("primary", "train", 16),
    "e413583f535ea2d907784b5e52d40a354c2876486d2cfc51e8f57fc3439e459d": ("secondary", "validation", 16),
}


def read_varint(data, offset):
    value, shift = 0, 0
    while shift < 70:
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
        shift += 7
    raise ValueError("Invalid ONNX protobuf varint")


def varint(value):
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def bytes_field(number, payload):
    return varint(number * 8 + 2) + varint(len(payload)) + payload


def wire_fields(data):
    offset = 0
    while offset < len(data):
        start = offset
        tag, offset = read_varint(data, offset)
        number, wire_type = divmod(tag, 8)
        if wire_type == 2:
            length, offset = read_varint(data, offset)
            end = offset + length
        elif wire_type == 0:
            _, end = read_varint(data, offset)
        elif wire_type in (1, 5):
            end = offset + (8 if wire_type == 1 else 4)
        else:
            raise ValueError("Unsupported wire type in frozen ONNX model")
        if end > len(data):
            raise ValueError("Truncated ONNX protobuf")
        yield number, wire_type, start, offset, end
        offset = end


def add_encoder_output(model_path, output_path):
    # Append a GraphProto.output ValueInfoProto within ModelProto.graph. Preserve all
    # existing graph bytes and attributes, including quantized weights, byte for byte.
    model = model_path.read_bytes()
    (_, _, start, graph_start, graph_end), = [
        field for field in wire_fields(model) if field[:2] == (7, 2)]
    tensor_shape = b"".join(bytes_field(1, dim) for dim in (
        b"\x08" + varint(1), bytes_field(2, b"tokens"), b"\x08" + varint(CHANNELS)))
    tensor_type = b"\x08\x01" + bytes_field(2, tensor_shape)
    value = bytes_field(1, ENCODER_FEATURE.encode()) + bytes_field(2, bytes_field(1, tensor_type))
    new_graph = model[graph_start:graph_end] + bytes_field(12, value)
    with output_path.open("xb") as handle:
        handle.write(model[:start])
        handle.write(bytes_field(7, new_graph))
        handle.write(model[graph_end:])


def load_session(path, threads):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def prepare_sources(args):
    cohorts = {}
    for path in args.snapshot:
        snapshot_sha = digest(path)
        if snapshot_sha not in COHORTS:
            raise ValueError("Use only the frozen camera-relative development manifests")
        role, producer_split, count = COHORTS[snapshot_sha]
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest["producer_split"], len(manifest["frames"])) != (producer_split, count) or role in cohorts:
            raise ValueError(f"Unexpected split or duplicate input: {path}")
        cohorts[role] = (snapshot_sha, source_receipts(args.root, manifest))
    return cohorts


def run(args):
    import onnxruntime as ort

    start = perf_counter()
    sys.path.insert(0, str(args.legacy))
    from benchmark.depth_probe import preprocess

    cohorts = prepare_sources(args)
    if digest(args.model) != DEPTH_SHA256:
        raise ValueError("Expected the frozen quantized Depth Anything V2 Small graph")
    args.out.mkdir(parents=True, exist_ok=False)
    graph = args.out / "depth-v2-small-encoder-output.onnx"
    add_encoder_output(args.model, graph)
    extracted = load_session(graph, args.threads)
    original = load_session(args.model, args.threads)
    expected_names = ["predicted_depth", ENCODER_FEATURE]
    if [out.name for out in extracted.get_outputs()] != expected_names:
        raise ValueError("Instrumented ONNX has unexpected outputs")
    metadata = dict(model_sha256=DEPTH_SHA256, instrumented_sha256=digest(graph), feature=ENCODER_FEATURE,
                    channels=CHANNELS, patch_size=PATCH_SIZE, provider=extracted.get_providers(),
                    onnxruntime=ort.__version__, threads=args.threads,
                    preprocessing_sha256=digest(Path(preprocess.__code__.co_filename)),
                    cache_code_sha256=digest(Path(__file__)), dtype="float32")
    for role, (snapshot_sha, sources) in cohorts.items():
        cohort_dir = args.out / role
        cohort_dir.mkdir()
        rows = []
        depth_identity = None
        for rgb, entry in sources:
            started = perf_counter()
            with Image.open(rgb) as image:
                if image.size != (1440, 900):
                    raise ValueError(f"Unexpected native source dimensions: {rgb}")
                pixel_values = preprocess(image.convert("RGB"))
            image_input = {"pixel_values": pixel_values}
            if depth_identity is None:
                depth, features = extracted.run(expected_names, image_input)
                unmodified, = original.run(["predicted_depth"], image_input)
                if not np.array_equal(depth, unmodified):
                    raise ValueError(f"Exposing features changed frozen inverse depth: {rgb}")
                depth_identity = dict(id=entry["id"], depth_bytes_sha256=sha256(depth.tobytes()).hexdigest())
            else:
                features, = extracted.run([ENCODER_FEATURE], image_input)
            height, width = (side // PATCH_SIZE for side in pixel_values.shape[-2:])
            if features.shape != (1, height * width + 1, CHANNELS) or not np.isfinite(features).all():
                raise ValueError(f"Unexpected spatial encoder shape: {features.shape}")
            feature_path = cohort_dir / f"{entry['id']}.npy"
            np.save(feature_path, features[0, 1:].reshape(height, width, CHANNELS), allow_pickle=False)
            rows.append(dict(**entry, feature_sha256=digest(feature_path), input_shape=list(pixel_values.shape),
                             seconds=perf_counter() - started))
            print(f"{role} {len(rows)}/{len(sources)} {entry['id']} {rows[-1]['seconds']:.2f}s", flush=True)
        receipt = dict(**metadata, snapshot_sha256=snapshot_sha, source_depth_identity=depth_identity, frames=rows)
        with (cohort_dir / "receipt.json").open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
            handle.write("\n")
    print(f"Frozen encoder feature caching finished in {perf_counter() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "model", "legacy", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True, action="append")
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
