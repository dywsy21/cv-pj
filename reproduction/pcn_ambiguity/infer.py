"""Single-view PCN screening and fixed-input repeated inference using the released models."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from pcn_frontier import adapter

# The released Simba environment uses Python 3.10. The deployment provides this
# equivalent streaming implementation of hashlib.file_digest for its checkpoint.
if not hasattr(__import__("hashlib"), "file_digest"):
    from simba_cache import stream_sha256

    adapter.sha256_file = stream_sha256
from candidate_cache import ROOT, item_seed, load_model, prepare


SEEDS = (17, 29, 43, 59, 71, 89, 101, 127)


def save_array(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    temporary.replace(path)


@torch.inference_mode()
def run(args):
    split = adapter.official_splits(args.data.parent / "PCN.json", args.data.parent / "PCN-train-exclusions.json")
    samples = adapter.appearances(split, "test")
    selected = None
    if args.phase == "sample":
        with args.selection.open(newline="") as stream:
            selected = {row["token"] for row in csv.DictReader(stream)}
        if not selected or not selected <= {sample.token for sample in samples}:
            raise ValueError("The selection must consist of official test appearances.")
    samples = samples[args.shard::args.shards]
    if selected is not None:
        samples = [sample for sample in samples if sample.token in selected]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    build = ROOT / ("build" if args.model == "hyper-pcn" else "build231")
    model, provenance = load_model(args.model, build, device)
    seeds = SEEDS if args.phase == "sample" else SEEDS[:1]
    records = []
    for i, sample in enumerate(samples, 1):
        points, row = prepare(sample, args.data, SEEDS[0])
        tensor = torch.from_numpy(points[None]).to(device)
        draws = []
        for seed in seeds:
            torch.cuda.manual_seed(item_seed(seed, sample.token))
            cloud = model(tensor)[-1][0].cpu().numpy().copy()
            if cloud.shape != (16384, 3) or cloud.dtype != np.float32 or not np.isfinite(cloud).all():
                raise ValueError(f"Invalid {args.model} output on {sample.token}")
            draws.append(cloud)
        if adapter.array_sha256(tensor[0].cpu().numpy()) != row["input_xyz_sha256"]:
            raise ValueError(f"The model modified the fixed input on {sample.token}")
        baseline = args.output / "screen" / args.model / (sample.key + ".npy")
        if args.phase == "screen":
            save_array(baseline, draws[0])
        else:
            if not np.array_equal(draws[0], np.load(baseline, allow_pickle=False)):
                raise ValueError(f"The screening draw did not replay on {sample.token}")
            case = args.output / "cases" / sample.key
            save_array(case / (args.model + ".npy"), np.stack(draws))
            if args.model == "hyper-pcn":
                save_array(case / "partial_raw.npy", adapter.load_partial(args.data, sample))
                save_array(case / "input.npy", points)
                save_array(case / "gt.npy", adapter.load_complete(args.data, sample))
        records.append({**row, "prediction_xyz_sha256": [adapter.array_sha256(d) for d in draws]})
        if i == 1 or i % 50 == 0 or i == len(samples):
            print(f"{args.phase} {args.model} shard {args.shard}: {i}/{len(samples)}", flush=True)
    identity = {
        "model": provenance, "split_sha256": split.sha256, "input_seed": SEEDS[0],
        "draw_seeds": list(seeds), "batch_size": 1, "precision": "float32, TF32 disabled",
        "inference_source_sha256": adapter.sha256_file(Path(__file__)),
        "shard": args.shard, "shards": args.shards, "samples": records,
    }
    receipt = args.output / "receipts" / f"{args.phase}-{args.model}-{args.shard}.json"
    adapter.atomic_json(receipt, identity)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("screen", "sample"))
    cli.add_argument("model", choices=("hyper-pcn", "simba"))
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--selection", type=Path)
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--shard", type=int, default=0)
    args = cli.parse_args()
    if not 0 <= args.shard < args.shards or (args.phase == "sample" and args.selection is None):
        cli.error("Use a valid shard number and specify --selection for sample.")
    run(args)
