"""Time the locked flow and prior on the same strict validation clouds and device."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch.utils.data import default_collate

from pcn_experiment.evaluate import _write_csv
from pcn_experiment.runtime import environment, resolved_device, write_json
from pcn_flow.benchmark import _samples, _time_prediction
from pcn_flow.runtime import data_inputs

from .formal_evaluate import configuration, positive, predictions
from .formal_protocol import SEEDS, below, evaluator_source, locked_modes, read_lock, snapshot_manifest


@torch.inference_mode()
def timed_prediction(args, root, target, samples, device):
    for field in ("mode", "configuration_id", "nfe", "gain", "knn_chunk", "knn_backend"):
        setattr(args, field, target[field])
    args.run = below(root, target["run"]) if target["run"] else None
    args.checkpoint = below(root, target["checkpoint"]) if target["checkpoint"] else None
    frozen, head, settings = configuration(args, device)
    if settings["selected_checkpoint_sha256"] != target["selected_checkpoint_sha256"]:
        raise ValueError("The benchmark checkpoint differs from the lock")

    measurements, times = [], []
    for batch_size in args.batch_sizes:
        if len(samples) % batch_size:
            raise ValueError(f"Batch size {batch_size} does not divide the benchmark population")
        latencies = []
        for start in range(0, len(samples), batch_size):
            batch = default_collate(samples[start:start + batch_size])
            partial, valid = (batch[name].to(device) for name in ("partial", "valid_mask"))

            def predict():
                return predictions(frozen, head, partial, valid, settings)

            if start == 0:
                for _ in range(args.warmup):
                    predict()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
            for _ in range(args.repeats):
                latencies.append(_time_prediction(predict, device))

        prefix = {"mode": args.mode, "nfe": args.nfe, "batch_size": batch_size}
        times.extend({**prefix, "batch_index": index // args.repeats, "repeat": index % args.repeats,
                      "elapsed_ms": elapsed} for index, elapsed in enumerate(latencies))
        objects = len(latencies) * batch_size
        measurements.append({
            **prefix, "timed_batches": len(latencies), "timed_objects": objects,
            "median_ms": median(latencies), "p95_ms": float(np.percentile(latencies, 95)),
            "objects_per_second": objects * 1000 / sum(latencies),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024 ** 2
            if device.type == "cuda" else None,
        })
    return measurements, times


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--batch-sizes", type=positive, nargs="+", default=[1, 16])
    parser.add_argument("--objects-per-category", type=positive, default=16)
    parser.add_argument("--warmup", type=positive, default=5)
    parser.add_argument("--repeats", type=positive, default=1)
    args = parser.parse_args(argv)

    if (args.output / "benchmark.json").exists():
        raise FileExistsError(f"A completed benchmark already exists at {args.output}")
    root, lock, lock_sha = read_lock(args.lock)
    if evaluator_source() != lock["evaluator_source_sha256"] or (
        snapshot_manifest() != lock["evaluation_snapshot_manifest_sha256"]
    ):
        raise ValueError("The benchmark is running with a different evaluation source")
    device = resolved_device(args.device)
    data, splits = data_inputs(args)
    samples = _samples(data, splits, args.seed, args.objects_per_category)
    results, timings = [], []
    for mode in locked_modes(lock):
        target = lock["test_targets"][f"{mode}-s{args.seed}"]
        measurements, raw = timed_prediction(args, root, target, samples, device)
        results.extend(measurements)
        timings.extend(raw)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    args.output.mkdir(parents=True, exist_ok=True)
    table = args.output / "latency.csv"
    _write_csv(table, list(timings[0]), timings)
    write_json(args.output / "benchmark.json", {
        "configuration_id": lock["selected_configuration_id"], "selection_lock_sha256": lock_sha,
        "input_seed": args.seed, "input_view": 0, "split": "val", "strict": True,
        "objects_per_category": args.objects_per_category, "input_object_keys": [item["key"] for item in samples],
        "warmup_batches_per_configuration": args.warmup, "repeats_per_batch": args.repeats,
        "environment": environment(device),
        "timing": "model forward only, including frozen PCN, geometry conditioning and solver; inputs are already on the device",
        "results": results,
    })
    for result in results:
        print(result, flush=True)


if __name__ == "__main__":
    main()
