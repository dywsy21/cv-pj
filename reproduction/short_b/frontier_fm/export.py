"""Export 16K predictions from one raw partial per appearance without opening GT."""

import importlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pcn_experiment.data import read_cloud, sample_partial
from pcn_experiment.runtime import sha256_file

from .data import example_rng
from .model import refine
from .providers import point_cloud_batches
from .run import _device, _state_model, source_hash


LOCK_VARIABLES = ("PCN_FRONTIER_SELECTION_LOCK", "PCN_FRONTIER_SELECTION_LOCK_SHA256",
                  "PCN_FRONTIER_TEST_TARGET", "PCN_FRONTIER_TEST_INPUT_ROOT",
                  "PCN_FRONTIER_TEST_TOKENS", "PCN_FRONTIER_TEST_CACHE")


def load_factory(name, spec_path, device):
    module, function = name.rsplit(":", 1)
    factory = getattr(importlib.import_module(module), function)
    provider = factory(json.loads(Path(spec_path).read_bytes()), device)
    if not callable(provider):
        raise TypeError("Prior provider factory must return a batch callable")
    def predict(raw_clouds, tokens):
        return point_cloud_batches(provider(raw_clouds, tokens))
    return predict


def _configuration(args, device):
    return {
        "nfe": args.nfe, "gain": args.gain, "solver": args.solver, "precision": args.precision,
        "backend": args.backend, "knn_chunk": args.knn_chunk, "sampling_seed": args.sampling_seed,
        "checkpoint_sha256": sha256_file(args.checkpoint), "source_sha256": source_hash(),
        "provider": args.provider, "provider_spec_sha256": sha256_file(args.provider_spec) if args.provider_spec else None,
        "batch_size": args.batch_size, "device": str(device),
    }


def _context(args, configuration, saved, adapter):
    env = {key: os.environ.get(key) for key in LOCK_VARIABLES}
    if not any(env.values()):
        if not args.tokens or not args.data_root or not args.output or not args.split_file or not args.overlap_evidence:
            raise ValueError("Validation export requires its data, audit, canonical tokens and output paths")
        split, data_root, tokens_path, output = "val", args.data_root, args.tokens, args.output
        splits = adapter.official_splits(args.split_file, args.overlap_evidence)
        profile = {
            "method": "multi-prior-conditional-flow", "role": _role(args), "train_seed": saved["settings"]["train_seed"],
            "inference": configuration,
            "validation_source_profiles": [sha256_file(cache / adapter.PRODUCER) for cache in args.prior_cache],
        }
        return split, data_root, tokens_path, output, splits, profile

    if not all(env.values()):
        raise ValueError("Locked export requires the complete selection environment")
    lock_path, lock_sha, target_id, input_root, tokens_path, output = (env[key] for key in LOCK_VARIABLES)
    lock_path = Path(lock_path).resolve()
    if sha256_file(lock_path) != lock_sha:
        raise ValueError("Selection lock bytes differ from the locked execution environment")
    lock = json.loads(lock_path.read_bytes())
    target = lock["targets"][target_id]
    if (lock["schema"] != 1 or target["id"] != target_id or target["role"] != _role(args)
            or target["seed"] != saved["settings"]["train_seed"] or target["inference"] != configuration):
        raise ValueError("Target, seed, code, provider, or integration settings differ from the selection lock")
    if args.data_root or args.tokens or args.output or args.prior_cache or args.split_file or args.overlap_evidence:
        raise ValueError("Locked test inputs and outputs must come only from the selection environment")
    if not args.provider or not args.provider_spec:
        raise ValueError("Locked inference requires the original single-partial provider")
    if list(sys.orig_argv) != target["command"]:
        raise ValueError("Process argv differs from the frozen command")
    for filename, digest in target["frozen_files"].items():
        path = Path(filename)
        if not path.is_absolute():
            path = lock_path.parent / path
        if sha256_file(path) != digest:
            raise ValueError(f"Frozen file bytes changed for {path}")
    dataset = lock["dataset"]
    splits = adapter.official_splits(dataset["split_file"], dataset["overlap_evidence"])
    if splits.sha256 != dataset["split_sha256"] or splits.overlap_evidence_sha256 != dataset["overlap_sha256"]:
        raise ValueError("Frozen dataset manifest has changed")
    data_root, tokens_path, output = Path(input_root), Path(tokens_path), Path(output)
    if not (data_root / "test" / "partial").is_dir() or (data_root / "test" / "complete").exists():
        raise ValueError("Locked inference requires a partial-only test tree")
    if sha256_file(output / adapter.PRODUCER) != target["validation_producer_sha256"]:
        raise ValueError("Test and validation producer receipts differ")
    return "test", data_root, tokens_path, output, splits, None


def _role(args):
    if args.nfe == 0 and args.gain == 0:
        return "prior"
    if args.nfe > 0 and args.gain == 0:
        return "zero_velocity"
    if args.nfe > 0 and args.gain > 0:
        return "flow"
    raise ValueError("Expected a positive NFE for a nonzero velocity")


def _prepare(data_root, sample, seed):
    raw = read_cloud(sample.partial_path(data_root))
    points, valid, _ = sample_partial(raw, example_rng(sample.key, sample.split, seed))
    return raw, points, valid


@torch.inference_mode()
def export(args):
    # The shared adapter provides canonical appearances, producer binding and
    # atomic cache writes. It is only needed for this benchmark export entry.
    from pcn_frontier import adapter

    device = _device(args)
    model, saved = _state_model(args.checkpoint, device)
    if args.sampling_seed is None:
        args.sampling_seed = saved["settings"]["sampling_seed"]
    configuration = _configuration(args, device)
    split, data_root, token_path, output, splits, profile = _context(args, configuration, saved, adapter)
    if (saved["settings"]["split_sha256"] != splits.sha256
            or saved["settings"]["overlap_evidence_sha256"] != splits.overlap_evidence_sha256):
        raise ValueError("Export split or overlap audit differs from training")
    samples = adapter.read_tokens(token_path, split)
    canonical = adapter.appearances(splits, split)
    if split == "test":
        adapter.verify_test_samples(samples, canonical)
    elif samples != canonical:
        raise ValueError("Paired validation export requires all 800 appearances in canonical order")
    if profile is not None:
        adapter.bind_cache(output, profile)
    provider = None
    reused, written, recovered_batches = 0, 0, 0
    spool_dir = output / ".batch-spool"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start:start + args.batch_size]
            staged = spool_dir / f"{start:05d}.npy"
            existing = {
                sample.token: adapter.get_prediction(output, sample)
                for sample in batch if sample.cache_path(output).is_file()
            }
            reused += len(existing)
            if len(existing) == len(batch):
                staged.unlink(missing_ok=True)
                continue

            expected_shape = (len(batch), 16384, 3)
            if staged.is_file():
                prediction = np.load(staged, allow_pickle=False)
                if prediction.shape != expected_shape or prediction.dtype != np.float32 or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid staged prediction batch {staged}")
                recovered_batches += 1
            else:
                raw, input_points, valid = zip(*pool.map(
                    lambda sample: _prepare(data_root, sample, args.sampling_seed), batch,
                ))
                if args.provider:
                    if provider is None:
                        provider = load_factory(args.provider, args.provider_spec, device)
                    arrays = provider(raw, [sample.token for sample in batch])
                else:
                    arrays = [np.stack([adapter.get_prediction(cache, sample) for sample in batch])
                              for cache in args.prior_cache]
                priors = tuple(torch.as_tensor(source, device=device) for source in arrays)
                if len(priors) != model.config.extra_sources + 1 or any(
                    points.shape != expected_shape or points.dtype != torch.float32 or not points.isfinite().all().item()
                    for points in priors
                ):
                    raise ValueError(f"Prior provider must return {model.config.extra_sources + 1} finite float32 XYZ batches")
                current = torch.from_numpy(np.stack(input_points)).to(device)
                mask = torch.from_numpy(np.stack(valid)).to(device)
                pred = refine(model, priors[0], current, mask, sources=priors[1:], backend=args.backend,
                              chunk=args.knn_chunk, precision=args.precision, nfe=args.nfe, gain=args.gain,
                              solver=args.solver)
                prediction = pred.cpu().numpy()
                if not np.isfinite(prediction).all():
                    raise FloatingPointError("Non-finite output in the current prediction batch")

            for sample, points in zip(batch, prediction, strict=True):
                cached = existing.get(sample.token)
                if cached is not None and not np.array_equal(cached.view(np.uint32), points.view(np.uint32)):
                    raise ValueError(f"Batch does not reproduce cached XYZ for {sample.token}")
            if not staged.is_file():
                # Persist the entire batch before publishing individual rows.
                # Recovering from this snapshot needs no repeat CUDA forward.
                adapter._atomic_file(staged, lambda stream: np.save(stream, prediction, allow_pickle=False),
                                     exclusive=True, durable=True)
            for sample, points in zip(batch, prediction, strict=True):
                if sample.token not in existing:
                    adapter.put_prediction(output, sample, points)
                    written += 1
            staged.unlink()
    if spool_dir.is_dir() and not any(spool_dir.iterdir()):
        spool_dir.rmdir()
    print(json.dumps({"split": split, "objects": len(samples), "output": str(output), "written": written,
                      "reused": reused, "recovered_batches": recovered_batches, "inference": configuration}), flush=True)
