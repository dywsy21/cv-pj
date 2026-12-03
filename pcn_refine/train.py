"""Train conditional velocity fields with full-split, recoverable validation."""

import fcntl
import sys
import time
from contextlib import ExitStack
from statistics import fmean

import torch

from pcn_experiment.data import PCNDataset
from pcn_experiment.geometry import bidirectional_distances, choose_backend, scores_at_threshold
from pcn_experiment.runtime import (
    atomic_checkpoint, environment, make_loader, point_tensors, read_json, sha256_file,
    source_digest, write_json,
)
from pcn_experiment.train import EpochSampler, _csv_log
from pcn_flow.model import load_prior
from pcn_flow.protocol import PROTOCOL, QINGLEW_CHECKPOINT_SHA256

from .model import VelocityField, predict_points
from .objective import DEFAULTS, training_loss
from .runtime import MODEL_VERSION, training_source


MEASUREMENTS = ("cfm_mse", "endpoint_cd_l1_raw", "endpoint_soft_miss", "observed_surface")
STEP_COLUMNS = (
    "step", "epoch", "batch_objects", "train_objects_presented", "loss", *MEASUREMENTS,
    "elapsed_seconds", "objects_per_second", "peak_cuda_mib",
)
VAL_COLUMNS = (
    "step", "epoch", "val_objects", "strict_val_objects",
    "fine_cd_l1_raw", "fine_cd_l1_x1000", "f_at_0_01", "f_at_0_01_percent",
    "strict_fine_cd_l1_raw", "strict_fine_cd_l1_x1000", "strict_f_at_0_01", "strict_f_at_0_01_percent",
    "macro_fine_cd_l1_x1000", "macro_f_at_0_01_percent",
    "strict_macro_fine_cd_l1_x1000", "strict_macro_f_at_0_01_percent",
    "beats_prior", "best",
)
OBJECT_COLUMNS = ("step", "epoch", "object_key", "taxonomy_id", "strict_eligible", "fine_cd_l1_raw", "f_at_0_01")


@torch.no_grad()
def validation_scores(frozen, model, loader, splits, device, spec, step, epoch):
    excluded = splits.overlap_keys["val"]
    rows = []
    if model is not None:
        model.eval()
    for batch in loader:
        partial, valid, gt = point_tensors(batch, device)
        prediction = predict_points(
            frozen, model, partial, valid, precision=spec["precision"],
            backend=spec["knn_backend"], chunk=spec["knn_chunk"], nfe=spec["nfe"],
        )
        forward, reverse = bidirectional_distances(prediction, gt, spec["knn_backend"], spec["knn_chunk"])
        cd = 0.5 * (forward.mean(dim=1) + reverse.mean(dim=1))
        _, _, f_score = scores_at_threshold(forward, reverse)
        scores = torch.stack((cd, f_score), dim=1)
        if not scores.isfinite().all().item():
            raise FloatingPointError(f"Non-finite validation score for {batch['key']}")
        for key, taxonomy, (distance, score) in zip(batch["key"], batch["taxonomy"], scores.tolist()):
            rows.append({
                "step": step, "epoch": epoch, "object_key": key, "taxonomy_id": taxonomy,
                "strict_eligible": key not in excluded, "fine_cd_l1_raw": distance, "f_at_0_01": score,
            })
    if model is not None:
        model.train()
    strict = [row for row in rows if row["strict_eligible"]]
    if (
        len({row["object_key"] for row in rows}) != len(rows)
        or len(rows) != PROTOCOL["official_validation_objects"]
        or len(strict) != PROTOCOL["strict_validation_objects"]
    ):
        raise ValueError("Validation must cover the pinned official and strict manifests")
    summary = {"step": step, "epoch": epoch, "val_objects": len(rows), "strict_val_objects": len(strict)}
    for prefix, subset in (("", rows), ("strict_", strict)):
        groups = {}
        for row in subset:
            groups.setdefault(row["taxonomy_id"], []).append(row)
        if len(groups) != 8:
            raise ValueError("Validation must include all eight categories")
        for key, display, scale in (("fine_cd_l1_raw", "fine_cd_l1_x1000", 1000),
                                    ("f_at_0_01", "f_at_0_01_percent", 100)):
            value = fmean(row[key] for row in subset)
            summary[prefix + key] = value
            summary[prefix + display] = value * scale
            summary[prefix + "macro_" + display] = scale * fmean(
                fmean(row[key] for row in group) for group in groups.values()
            )
    return rows, summary


def scores_better(summary, baseline):
    return all(
        summary[prefix + "macro_fine_cd_l1_x1000"] < baseline[prefix + "macro_fine_cd_l1_x1000"]
        and summary[prefix + "macro_f_at_0_01_percent"] > baseline[prefix + "macro_f_at_0_01_percent"]
        for prefix in ("", "strict_")
    )


def selection_key(summary):
    return (not summary["beats_prior"], summary["strict_macro_fine_cd_l1_x1000"],
            -summary["strict_macro_f_at_0_01_percent"], summary["step"])


def save_checkpoint(output, spec, state, model, optimizer, generator, validation, best):
    step = state["step"]
    relative = f"checkpoints/step-{step:08d}.pt"
    checkpoint = output / relative
    atomic_checkpoint(checkpoint, {
        "settings": spec, "step": step, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "training_rng": generator.get_state(),
        "training_unique_objects_seen": state["training_unique_objects_seen"], "validation": validation,
    })
    state["last_checkpoint"] = relative
    if best:
        state.update({
            "best_checkpoint": relative, "best_checkpoint_sha256": sha256_file(checkpoint),
            "best_step": step, "best_epoch": validation["epoch"],
            "best_val_cd_l1_raw": validation["strict_fine_cd_l1_raw"],
            "best_val_f_at_0_01": validation["strict_f_at_0_01"],
            "best_validation": validation,
        })
    write_json(output / "state.json", state)


def run_training(args, root, splits, device):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    backend = choose_backend(args.knn_backend, device)
    model = VelocityField(args.max_speed, guided=args.variant == "guided").to(device).train()
    frozen = load_prior(args.weights, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    generator = torch.Generator(device=device).manual_seed(args.seed + 87178291259)
    training = PCNDataset(root, splits, "train", args.seed)
    validation = PCNDataset(root, splits, "val", args.seed, fixed_view=True)
    sampler = EpochSampler(training, args.seed, 0, 1, args.batch_size)
    total_steps = sampler.batches * args.epochs
    stop = args.stop_after or total_steps
    if stop > total_steps:
        raise ValueError(f"--stop-after exceeds the declared {total_steps} steps")
    weights = {
        key: getattr(args, key) if getattr(args, key) is not None else default
        for key, default in DEFAULTS[args.variant].items()
    }
    if weights["surface_weight"] and not weights["endpoint_weight"]:
        raise ValueError("The surface term requires a nonzero endpoint weight")
    spec = {
        "model_version": MODEL_VERSION, "variant": args.variant, "regime": "full", "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "train_batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size, "workers": args.workers, "steps_per_epoch": sampler.batches,
        "total_steps": total_steps, "training_objects": len(training), "eval_every": args.eval_every,
        "save_every": args.save_every, "log_every": args.log_every, "precision": args.precision,
        "knn_backend": backend, "knn_chunk": args.knn_chunk, "nfe": args.nfe,
        "rollout_steps": args.rollout_steps, "lr": args.lr,
        "max_speed": args.max_speed, "coverage_mix": args.coverage_mix, "fscore_weight": args.fscore_weight,
        **weights, "split_sha256": splits.sha256, "overlap_evidence_sha256": splits.overlap_evidence_sha256,
        "frozen_pcn_sha256": QINGLEW_CHECKPOINT_SHA256, "pcn_source_sha256": source_digest(),
        "training_source_sha256": training_source(),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((output / ".train.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {
            "step": 0, "train_objects_presented": 0, "training_unique_objects_seen": 0,
            "best_checkpoint": None, "best_step": None, "best_validation": None,
            "last_checkpoint": None, "baseline": None, "elapsed_seconds": 0.0,
        }
        run_file, state_file = output / "run.json", output / "state.json"
        if args.resume:
            if read_json(run_file)["settings"] != spec:
                raise ValueError(f"Resume settings differ from {run_file}")
            if state_file.exists():
                state = read_json(state_file)
            if state["last_checkpoint"]:
                payload = torch.load(output / state["last_checkpoint"], map_location="cpu", weights_only=True)
                if payload["settings"] != spec or payload["step"] != state["step"]:
                    raise ValueError(f"Last checkpoint disagrees with the run state: {output}")
                model.load_state_dict(payload["model"])
                optimizer.load_state_dict(payload["optimizer"])
                generator.set_state(payload["training_rng"])
        else:
            if run_file.exists():
                raise FileExistsError(f"Choose a new output directory or use --resume: {output}")
            (output / "checkpoints").mkdir(exist_ok=True)
            write_json(run_file, {
                "settings": spec, "environment": environment(device), "command": sys.argv,
                "data_root": str(root), "weights": str(args.weights.resolve()),
                "split_file": str(splits.path), "overlap_evidence": str(splits.overlap_evidence_path),
            })
        if state["step"] >= stop:
            print(f"Already completed {state['step']} updates in {output}", flush=True)
            return
        train_loader = make_loader(training, args.batch_size, args.workers, device, sampler)
        val_loader = make_loader(validation, args.eval_batch_size, args.workers, device)
        step_log = _csv_log(stack, output / "train_steps.csv", STEP_COLUMNS, state["step"])
        val_log = _csv_log(stack, output / "validation.csv", VAL_COLUMNS, state["step"])
        object_log = _csv_log(stack, output / "validation_objects.csv", OBJECT_COLUMNS, state["step"])
        if not state["baseline"]:
            rows, baseline = validation_scores(frozen, None, val_loader, splits, device, spec, 0, 0)
            state["baseline"] = {**baseline, "beats_prior": False, "best": False}
            write_json(output / "baseline_validation.json", state["baseline"])
            print(f"Q validation {state['baseline']}", flush=True)
        if state["step"] == 0:
            val_log(state["baseline"])
        window_started = time.perf_counter()
        objects_in_window = 0
        last_elapsed = state["elapsed_seconds"]
        started = window_started
        print(f"Training {args.variant}, seed {args.seed}, updates {state['step']}/{stop}", flush=True)
        for epoch in range(state["step"] // sampler.batches, args.epochs):
            sampler.start(epoch, state["step"] % sampler.batches)
            for batch in train_loader:
                loss, components = training_loss(model, frozen, batch, device, spec, generator)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                state["step"] += 1
                step = state["step"]
                objects = len(batch["key"])
                state["train_objects_presented"] += objects
                state["training_unique_objects_seen"] = min(len(training), state["train_objects_presented"])
                objects_in_window += objects
                if step == 1 or step % args.log_every == 0 or step == stop:
                    if not loss.isfinite().item():
                        raise FloatingPointError(f"Non-finite training loss at step {step}: {batch['key']}")
                    now = time.perf_counter()
                    row = {
                        "step": step, "epoch": epoch + 1, "batch_objects": objects,
                        "train_objects_presented": state["train_objects_presented"], "loss": loss.item(),
                        **{key: value.item() for key, value in components.items()},
                        "elapsed_seconds": last_elapsed + now - started,
                        "objects_per_second": objects_in_window / (now - window_started),
                        "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2 ** 20
                        if device.type == "cuda" else 0,
                    }
                    step_log(row)
                    print(f"step {step} loss {row['loss']:.6g} objects/s {row['objects_per_second']:.1f}", flush=True)
                    objects_in_window, window_started = 0, now
                summary, best = None, False
                if step % args.eval_every == 0 or step == stop:
                    rows, summary = validation_scores(frozen, model, val_loader, splits, device, spec, step, epoch + 1)
                    summary["beats_prior"] = scores_better(summary, state["baseline"])
                    best = state["best_validation"] is None or selection_key(summary) < selection_key(state["best_validation"])
                    summary["best"] = best
                    for row in rows:
                        object_log(row)
                    val_log(summary)
                    print(f"Validation {summary}", flush=True)
                if summary is not None or step % args.save_every == 0:
                    state["elapsed_seconds"] = last_elapsed + time.perf_counter() - started
                    save_checkpoint(output, spec, state, model, optimizer, generator, summary, best)
                if step == stop:
                    return
