"""Score a full PCN holdout. Test point clouds are opened only after lock checks."""

import argparse
import fcntl
import hashlib
from math import isfinite
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pcn_experiment.data import CATEGORIES, COMPLETE_POINTS, PCNDataset
from pcn_experiment.evaluate import (
    DEFINITIONS, FAR_RADIUS, MEASURES, OBJECT_COLUMNS, _category_rows, _object_rows, _summary, _write_csv,
    batch_metrics,
)
from pcn_experiment.geometry import BACKENDS, F_RADIUS, bidirectional_distances
from pcn_experiment.runtime import (
    environment, make_loader, point_tensors, read_json, resolved_device, sha256_file, write_json,
)
from pcn_flow.model import load_prior, prior_points
from pcn_flow.runtime import data_inputs

from .formal_protocol import (
    COUNTS, EVALUATION_SCHEMA, IDENTITY_FIELDS, PRECISION, SEEDS, WEIGHTS_SHA256,
    below, evaluator_source, read_lock, recipe_id, snapshot_manifest, utc_now,
)


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def nonnegative(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data-root", type=Path, required=True)
    result.add_argument("--split-file", type=Path, required=True)
    result.add_argument("--overlap-evidence", type=Path, required=True)
    result.add_argument("--weights", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--split", choices=COUNTS, required=True)
    result.add_argument("--seed", type=int, choices=SEEDS, required=True)
    result.add_argument("--mode", choices=("prior", "flow", "zero_velocity", "secondary", "ablation"), required=True)
    result.add_argument("--config", dest="configuration_id", type=recipe_id)
    result.add_argument("--run", type=Path)
    result.add_argument("--checkpoint", type=Path, help="explicit validation checkpoint for an exploratory comparison")
    result.add_argument("--nfe", type=nonnegative, default=0)
    result.add_argument("--gain", type=float)
    result.add_argument("--device", default="auto")
    result.add_argument("--knn-backend", choices=BACKENDS, default="auto")
    result.add_argument("--knn-chunk", type=positive, default=1024)
    result.add_argument("--batch-size", type=positive, default=16)
    result.add_argument("--workers", type=nonnegative, default=6)
    result.add_argument("--lock", type=Path, help="the selection lock for the current test round")
    return result


def check_options(args):
    if args.split == "test":
        if args.lock is None or args.mode == "zero_velocity" or args.checkpoint is not None:
            raise ValueError("Test evaluation requires a selection lock and one of its locked targets")
    elif args.lock is not None:
        raise ValueError("Validation runs precede the selection lock")
    if args.mode == "prior":
        if any((args.configuration_id, args.run, args.checkpoint, args.nfe, args.gain is not None)):
            raise ValueError("Frozen prior uses NFE 0 with no flow configuration or gain")
    else:
        if args.run is None or args.configuration_id is None or args.nfe < 1:
            raise ValueError("The trained model modes require --run, --config and positive --nfe")
        if args.mode == "zero_velocity":
            if args.gain not in (None, 0.0):
                raise ValueError("Zero-velocity evaluation uses gain 0")
            args.gain = 0.0
        else:
            if args.gain is None:
                args.gain = 1.0
            if not isfinite(args.gain) or args.gain <= 0:
                raise ValueError("Flow evaluation requires a finite positive gain")


def locked_target(args):
    root, lock, lock_sha = read_lock(args.lock)
    target = lock["test_targets"].get(f"{args.mode}-s{args.seed}")
    if target is None:
        raise ValueError("The selection lock has no target for this method and seed")
    expected_run = below(root, target["run"]) if target["run"] else None
    if (
        args.output.resolve() != below(root, target["output"])
        or (args.run.resolve() if args.run else None) != expected_run
        or args.configuration_id != target["configuration_id"]
        or args.nfe != target["nfe"]
        or args.gain != target["gain"]
        or args.batch_size != target["batch_size"]
        or args.knn_chunk != target["knn_chunk"]
        or args.knn_backend not in ("auto", target["knn_backend"])
        or evaluator_source() != lock["evaluator_source_sha256"]
        or snapshot_manifest() != lock["evaluation_snapshot_manifest_sha256"]
    ):
        raise ValueError("Test invocation differs from the locked configuration, paths or source")
    for name, digest in target["training_receipts_sha256"].items():
        if sha256_file(below(expected_run, name)) != digest:
            raise ValueError(f"The locked training receipt changed: {name}")
    if target["checkpoint"] and sha256_file(below(root, target["checkpoint"])) != target["selected_checkpoint_sha256"]:
        raise ValueError("The locked flow checkpoint changed")
    return target, lock_sha


def configuration(args, device):
    if args.mode == "prior":
        from pcn_experiment.geometry import choose_backend

        frozen = load_prior(args.weights, device)
        head = None
        backend = choose_backend(args.knn_backend, device)
        settings = {
            "variant": "prior", "input_seed": args.seed, "precision": PRECISION, "selected_step": 0,
            "selected_checkpoint": str(args.weights.resolve()), "selected_checkpoint_sha256": WEIGHTS_SHA256,
        }
    else:
        from .runtime import inference_configuration

        frozen, head, backend, settings = inference_configuration(args, device)
        if head is None or settings["input_seed"] != args.seed or settings["precision"] != PRECISION:
            raise ValueError("Expected a trained flow head paired to the requested seed and prior precision")
        settings["run"] = str(args.run.resolve())
    settings.update(
        mode=args.mode, configuration_id=args.configuration_id, nfe=args.nfe, gain=args.gain,
        input_view=0, knn_backend=backend, knn_chunk=args.knn_chunk, batch_size=args.batch_size,
    )
    return frozen, head, settings


def predictions(frozen, head, partial, valid, settings, *, return_protection=False):
    precision = settings["precision"]
    if settings["mode"] == "prior":
        return prior_points(frozen, partial, valid, precision)
    options = {
        "precision": precision, "backend": settings["knn_backend"], "chunk": settings["knn_chunk"],
        "nfe": settings["nfe"], "gain": settings["gain"],
    }
    if settings["mode"] == "secondary":
        from .preserve_far import predict_preserving_points

        return predict_preserving_points(frozen, head, partial, valid, **options, return_protection=return_protection)
    from .model import predict_points

    return predict_points(frozen, head, partial, valid, **options)


def record_input(digest, batch):
    for index, key in enumerate(batch["key"]):
        digest.update(key.encode("utf-8") + b"\0")
        for field, dtype in (("source_index", "<i8"), ("partial", "<f4"), ("valid_mask", "?")):
            array = batch[field][index].numpy().astype(dtype, copy=False)
            digest.update(array.tobytes())


def far_hit_masks(partial, complete, fine, baseline, gate, backend, chunk):
    fixed = gate == 0
    fixed_prior = baseline[fixed].contiguous().view(torch.int32)
    fixed_prediction = fine[fixed].contiguous().view(torch.int32)
    if not torch.equal(fixed_prior, fixed_prediction):
        raise ValueError("A far-preserving completion moved a frozen prior slot")
    gt_to_input, _ = bidirectional_distances(complete, partial, backend, chunk)
    gt_to_prior, _ = bidirectional_distances(complete, baseline, backend, chunk)
    gt_to_secondary, _ = bidirectional_distances(complete, fine, backend, chunk)
    far_gt = gt_to_input > FAR_RADIUS
    masks = {
        "far_gt": far_gt, "prior_hit": far_gt & (gt_to_prior < F_RADIUS),
        "secondary_hit": far_gt & (gt_to_secondary < F_RADIUS),
    }
    return {name: value.cpu().numpy() for name, value in masks.items()}, fixed.sum(dim=1).cpu().tolist()


def write_far_evidence(output, rows, masks, frozen_counts):
    merged = {key: np.concatenate(values, axis=0) for key, values in masks.items()}
    far_hits = []
    for index, row in enumerate(rows):
        prior, secondary = merged["prior_hit"][index], merged["secondary_hit"][index]
        far_count = int(merged["far_gt"][index].sum())
        after = int(secondary.sum())
        if row["far_gt_count"] != far_count or row["far_recalled_gt_count"] != after:
            raise ValueError(f"Far-hit proof disagrees with the scoring metrics for {row['object_key']}")
        far_hits.append({
            "object_key": row["object_key"], "strict_eligible": row["strict_eligible"],
            "far_gt_count": far_count, "prior_far_hits": int(prior.sum()), "secondary_far_hits": after,
            "lost_prior_far_hits": int((prior & ~secondary).sum()),
            "new_far_hits": int((secondary & ~prior).sum()), "frozen_prior_slots": frozen_counts[index],
        })
    csv_path = output / "far-hit-audit.csv"
    _write_csv(csv_path, tuple(far_hits[0]), far_hits)
    bits_path = output / "far-hit-bitsets.npz"
    pending = bits_path.with_name(f".{bits_path.name}.{os.getpid()}.tmp")
    try:
        with pending.open("wb") as stream:
            np.savez_compressed(
                stream, object_keys=np.array([row["object_key"] for row in rows]),
                **{key: np.packbits(mask, axis=1, bitorder="little") for key, mask in merged.items()},
            )
        pending.replace(bits_path)
    finally:
        pending.unlink(missing_ok=True)
    return {
        "bits_archive_sha256": sha256_file(bits_path), "audit_csv_sha256": sha256_file(csv_path),
        "objects": len(rows), "gt_slots_per_object": COMPLETE_POINTS, "bitorder": "little",
        "all_frozen_coordinates_bitwise_equal": True,
        "objects_with_lost_prior_far_hit": sum(row["lost_prior_far_hits"] > 0 for row in far_hits),
        "lost_prior_far_hits": sum(row["lost_prior_far_hits"] for row in far_hits),
    }


@torch.inference_mode()
def score(args, root, splits, device, frozen, head, settings, output):
    dataset = PCNDataset(root, splits, args.split, args.seed, fixed_view=True)
    loader = make_loader(dataset, args.batch_size, args.workers, device)
    excluded = splits.overlap_keys[args.split]
    sampled_input = hashlib.sha256()
    zero_digest = hashlib.sha256()
    scored = []
    hit_masks = {name: [] for name in ("far_gt", "prior_hit", "secondary_hit")}
    frozen_counts = []
    for batch in loader:
        record_input(sampled_input, batch)
        partial, valid, complete = point_tensors(batch, device)
        if args.mode == "secondary":
            fine, baseline, gate = predictions(frozen, head, partial, valid, settings, return_protection=True)
        else:
            fine = predictions(frozen, head, partial, valid, settings)
        if fine.shape != (len(partial), COMPLETE_POINTS, 3) or fine.dtype != torch.float32:
            raise ValueError(f"Unexpected float32 completion shape for {batch['key']}: {fine.shape}, {fine.dtype}")
        if args.mode == "zero_velocity":
            legacy = prior_points(frozen, partial, valid, settings["precision"])
            # Compare bit patterns so a zero solver must also preserve signed zeros.
            if not torch.equal(fine.contiguous().view(torch.int32), legacy.contiguous().view(torch.int32)):
                raise ValueError(f"Zero-velocity output differs from legacy frozen PCN for {batch['key']}")
            zero_digest.update(fine.detach().cpu().numpy().astype("<f4", copy=False).tobytes())
        values = batch_metrics(partial, valid, complete, fine, settings["knn_backend"], args.knn_chunk)
        if not (fine.isfinite().all() & values.isfinite().all()).item():
            raise FloatingPointError(f"Nonfinite completion or score for {batch['key']}")
        if args.mode == "secondary":
            masks, counts = far_hit_masks(partial, complete, fine, baseline, gate, settings["knn_backend"], args.knn_chunk)
            for key, mask in masks.items():
                hit_masks[key].append(mask)
            frozen_counts.extend(counts)
        scored.extend(_object_rows(batch, values.cpu(), excluded))
    strict = [row for row in scored if row["strict_eligible"]]
    if (
        (len(scored), len(strict)) != COUNTS[args.split]
        or {row["object_key"] for row in scored} != {record.key for record in dataset.records}
        or {row["taxonomy_id"] for row in strict} != CATEGORIES.keys()
    ):
        raise ValueError("The evaluation did not cover the full pinned official and strict memberships")
    parity = None
    if args.mode == "zero_velocity":
        parity = {"bitwise_equal": True, "objects": len(scored), "prediction_sha256": zero_digest.hexdigest()}
    far_audit = write_far_evidence(output, scored, hit_masks, frozen_counts) if args.mode == "secondary" else None
    return scored, strict, sampled_input.hexdigest(), parity, far_audit


def evaluate(args):
    check_options(args)
    settings_update = {}
    if args.lock:
        target, lock_sha = locked_target(args)
        settings_update["selection_lock_sha256"] = lock_sha
        if target["checkpoint"]:
            args.checkpoint = below(args.lock.resolve().parents[1], target["checkpoint"])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluation.lock").open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "evaluation.json").exists():
            raise FileExistsError(f"A completed evaluation already exists at {output}")

        device = resolved_device(args.device)
        root, splits = data_inputs(args)
        frozen, head, settings = configuration(args, device)
        env = environment(device)
        if args.lock and (
            any(settings[key] != target[key] for key in IDENTITY_FIELDS)
            or str(root) != target["data_root"]
            or env["device_type"] != target["device_type"]
            or env["device_name"] != target["device_name"]
            or (head is not None and str(Path(settings["selected_checkpoint"]).resolve())
                != str(below(args.lock.resolve().parents[1], target["checkpoint"])))
        ):
            raise ValueError("Loaded test model, scoring settings or device differ from the selection lock")
        started = utc_now()
        source = evaluator_source()
        start = {
            "split": args.split, "started_utc": started.isoformat(), "evaluator_source_sha256": source,
            "evaluation_snapshot_manifest_sha256": snapshot_manifest(),
            **{field: settings[field] for field in IDENTITY_FIELDS}, **settings_update,
        }
        start_file = output / "evaluation-start.json"
        if start_file.exists():
            previous = read_json(start_file)
            if any(previous[key] != value for key, value in start.items() if key != "started_utc"):
                raise ValueError("Existing evaluation attempt uses a different protocol or checkpoint")
        write_json(start_file, start)
        print(f"Scoring {args.split}, seed {args.seed}, {args.mode}, NFE {args.nfe}", flush=True)
        began = time.perf_counter()
        rows, strict_rows, input_sha, parity, far_audit = score(args, root, splits, device, frozen, head, settings, output)
        table = output / "per_object.csv"
        _write_csv(table, OBJECT_COLUMNS, rows)
        categories = list(_category_rows(rows))
        strict_categories = list(_category_rows(strict_rows))
        columns = ("taxonomy_id", "category", "objects", "far_eligible_objects", *MEASURES)
        _write_csv(output / "by_category.csv", columns, categories)
        _write_csv(output / "by_category_strict.csv", columns, strict_categories)
        report = {
            "schema": EVALUATION_SCHEMA, **settings, **start,
            "finished_utc": utc_now().isoformat(), "elapsed_seconds": time.perf_counter() - began,
            "start_receipt_sha256": sha256_file(start_file), "data_root": str(root),
            "split_sha256": splits.sha256, "overlap_evidence_sha256": splits.overlap_evidence_sha256,
            "strict_excluded_keys": sorted(splits.overlap_keys[args.split]), "frozen_pcn_sha256": WEIGHTS_SHA256,
            "sampled_input_sha256": input_sha, "zero_velocity_parity": parity, "far_hit_audit": far_audit,
            "environment": env, "metrics": DEFINITIONS, "per_object_sha256": sha256_file(table),
            "summary": _summary(rows, categories), "strict_summary": _summary(strict_rows, strict_categories),
        }
        write_json(output / "evaluation.json", report)
        print(f"{output}: strict CD-L1×1000 {report['strict_summary']['category_macro']['cd_l1_x1000']:.6f}, "
              f"F@0.01 {report['strict_summary']['category_macro']['f_at_0_01_percent']:.6f}%", flush=True)


def main(argv=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args = parser().parse_args(argv)
    try:
        evaluate(args)
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
