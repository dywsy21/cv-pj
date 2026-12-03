"""Time matching PCN validation inputs after model and kernel warmup."""

import csv
import time
from collections import Counter
from statistics import median

import numpy as np
import torch
from torch.utils.data import default_collate

from pcn_experiment.data import CATEGORIES, PCNDataset
from pcn_experiment.runtime import environment, write_json

from .model import function_evaluations, predict_points
from .protocol import NFE, evaluation_noise
from .runtime import inference_configuration, training_source


def _samples(root, splits, seed, per_category):
    dataset = PCNDataset(root, splits, "val", seed, fixed_view=True)
    counts = Counter()
    samples = []
    for index, record in enumerate(dataset.records):
        if record.key in splits.overlap_keys["val"] or counts[record.taxonomy] >= per_category:
            continue
        sample = dataset[index]
        samples.append({name: sample[name] for name in ("key", "partial", "valid_mask")})
        counts[record.taxonomy] += 1
    if any(counts[tax] != per_category for tax in CATEGORIES):
        raise ValueError("Too many strict validation benchmark samples requested per category")
    return samples


def _time_prediction(call, device):
    if device.type != "cuda":
        started = time.perf_counter()
        call()
        return (time.perf_counter() - started) * 1_000
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(torch.cuda.current_stream(device))
    call()
    end.record(torch.cuda.current_stream(device))
    end.synchronize()
    return start.elapsed_time(end)


def run_benchmark(args, root, splits, device):
    output = args.output.resolve()
    if (output / "benchmark.json").exists():
        raise FileExistsError(f"A completed benchmark already exists in {output}")
    frozen, head, backend, settings = inference_configuration(args, device)
    variant = settings["variant"]
    seed = settings["input_seed"]
    samples = _samples(root, splits, seed, args.objects_per_category)
    schedules = args.nfe if variant in ("uniform", "distance") else [NFE]
    measurements = []
    for batch_size in args.batch_sizes:
        if len(samples) % batch_size:
            raise ValueError("The timing cohort must divide evenly into the requested batch sizes")
        batches = [
            default_collate(samples[start:start + batch_size])
            for start in range(0, len(samples), batch_size)
        ]
        noises = [
            None if variant == "prior" else evaluation_noise(batch["key"], seed, "val", "cpu")
            for batch in batches
        ]
        for nfe in schedules:
            timings = []
            for index, (batch, noise) in enumerate(zip(batches, noises)):
                partial = batch["partial"].to(device)
                valid = batch["valid_mask"].to(device)
                draw = noise.to(device) if noise is not None else None

                def predict_one_batch():
                    return predict_points(
                        frozen, head, partial, valid, keys=batch["key"], seed=seed, split="val",
                        variant=variant, precision=settings["precision"], backend=backend,
                        chunk=args.knn_chunk, nfe=nfe, noise=draw,
                    )

                if index == 0:
                    for _ in range(args.warmup):
                        predict_one_batch()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        torch.cuda.reset_peak_memory_stats(device)
                for _ in range(args.repeats):
                    timings.append(_time_prediction(predict_one_batch, device))
            actual = function_evaluations(variant, nfe)
            peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
            row = {
                "variant": variant, "input_seed": seed, "nfe": actual, "batch_size": batch_size,
                "timed_batches": len(timings), "timed_objects": len(timings) * batch_size,
                "median_ms": median(timings), "p95_ms": float(np.percentile(timings, 95)),
                "objects_per_second": len(timings) * batch_size * 1000 / sum(timings),
                "peak_allocated_mib": peak,
            }
            measurements.append(row)
            print(row, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)
    write_json(output / "benchmark.json", {
        **settings, "split": "val", "environment": environment(device), "knn_backend": backend,
        "training_source_sha256": training_source(), "input_object_keys": [item["key"] for item in samples],
        "warmup_batches_per_configuration": args.warmup, "repeats_per_batch": args.repeats,
        "timing": "model only, including frozen PCN, geometry conditioning, and flow; inputs and noise already on device",
        "results": measurements,
    })
