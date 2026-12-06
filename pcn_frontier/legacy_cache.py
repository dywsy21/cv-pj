"""Create a prior cache with the frozen qinglew PCN model for train and validation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from pcn_flow.model import load_prior, prior_points
from .adapter import (
    SEEDS, appearances, bind_cache, get_prediction, load_partial, official_splits,
    put_prediction, read_tokens, sample_legacy, sha256_file,
)


def run(args):
    if args.shards < 1 or not 0 <= args.shard < args.shards or args.workers < 1 or args.batch_size < 1:
        raise ValueError("Invalid shard, worker, or batch specification")
    splits = official_splits(args.split_file, args.overlap_evidence)
    source_dir = Path(__file__).resolve().parents[1]
    packages = ("pcn_experiment", "pcn_flow", "pcn_frontier")
    paths = sorted(path for name in packages for path in (source_dir / name).glob("*.py"))
    # Only the raw input/model/cache modules can alter prediction bytes. Evaluator upgrades can coexist.
    paths = [path for path in paths if path.parent.name != "pcn_frontier" or path.name in ("adapter.py", "legacy_cache.py")]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(source_dir).as_posix().encode() + b"\0" + bytes.fromhex(sha256_file(path)))
    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    bind_cache(args.output, {
        "id": "qinglew-pcn",
        "source_sha256": digest.hexdigest(),
        "weights_sha256": sha256_file(args.weights),
        "data_root": str(args.data_root.resolve()),
        "recipe": {
            "input_seed": args.seed, "input": "legacy2048 plus validity mask via NumPy default_rng keyed by object",
            "precision": args.precision, "batch_size": args.batch_size, "single_view_no_tta": True,
        },
        "runtime": {"torch": torch.__version__, "numpy": np.__version__, "device": device_name},
    })
    all_samples = appearances(splits, args.split, tuple(args.views))
    if args.tokens:
        samples = read_tokens(args.tokens, args.split)
        if not set(samples).issubset(set(all_samples)):
            raise ValueError("Requested cache appearances outside the declared training/validation pool")
    else:
        samples = all_samples
    samples = samples[args.shard::args.shards]
    if not samples:
        raise ValueError("Shard has no samples")
    # Validate existing files on resume. Keep original batch boundaries to preserve model arithmetic.
    planned = []
    for start in range(0, len(samples), args.batch_size):
        batch = samples[start:start + args.batch_size]
        missing = [sample for sample in batch if not sample.cache_path(args.output).exists()]
        if missing:
            planned.append((batch, set(missing)))
        else:
            for sample in batch:
                get_prediction(args.output, sample)
    if not planned:
        print(f"Cache already has all {len(samples)} {args.split} predictions", flush=True)
        return
    model = load_prior(args.weights, device)
    completed = len(samples) - sum(len(missing) for _, missing in planned)
    print(f"Cache {args.split}: {completed}/{len(samples)} at start (shard {args.shard}/{args.shards})", flush=True)
    started = time.monotonic()

    def prepare(sample):
        return sample_legacy(load_partial(args.data_root, sample), sample, args.seed)[:2]

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (batch, missing) in enumerate(planned, start=1):
            points, valid = map(np.stack, zip(*pool.map(prepare, batch)))
            pred = prior_points(model, torch.from_numpy(points).to(device), torch.from_numpy(valid).to(device), args.precision)
            for sample, prediction in zip(batch, pred.cpu().numpy()):
                if sample in missing:
                    try:
                        put_prediction(args.output, sample, prediction)
                    except FileExistsError:
                        if not np.array_equal(get_prediction(args.output, sample).view(np.uint32), prediction.view(np.uint32)):
                            raise ValueError(f"Concurrent producers disagree on {sample.token}") from None
                elif not np.array_equal(get_prediction(args.output, sample).view(np.uint32), prediction.view(np.uint32)):
                    raise ValueError(f"Resume changed existing prediction for {sample.token}")
            completed += len(missing)
            if index % 16 == 0 or index == len(planned):
                print(f"Cache {args.split}: {completed}/{len(samples)} after {time.monotonic() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--views", nargs="+", type=int, default=[0])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="bfloat16")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
