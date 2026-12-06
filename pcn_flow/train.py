"""Matched PCN flow training with per-epoch validation and resumable RNG."""

import fcntl
import math
import sys
import time
from contextlib import ExitStack
from statistics import fmean

import torch

from pcn_experiment.data import PCNDataset
from pcn_experiment.geometry import choose_backend
from pcn_experiment.runtime import (
    atomic_checkpoint, autocast_context, environment, make_loader, point_tensors,
    read_json, source_digest, write_json,
)
from pcn_experiment.train import EpochSampler, _csv_log

from .evaluate import scored_batches
from .model import Velocity, load_prior, observation_geometry, prior_points
from .pairing import coupled_indices, gather_targets
from .protocol import ADAMW, NFE, PROTOCOL, source_points
from .runtime import training_source


STEP_COLUMNS = (
    "step", "epoch", "batch_objects", "train_objects_presented", "loss_raw",
    "elapsed_seconds", "objects_per_second", "peak_cuda_mib",
)
EPOCH_COLUMNS = ("step", "epoch", "objects", "loss_raw", "elapsed_seconds")
VALIDATION_COLUMNS = (
    "step", "epoch", "val_objects", "fine_cd_l1_raw", "fine_cd_l1_x1000",
    "f_at_0_01", "f_at_0_01_percent", "strict_val_objects", "strict_fine_cd_l1_raw",
    "strict_fine_cd_l1_x1000", "strict_f_at_0_01", "strict_f_at_0_01_percent",
    "selection_cd_l1_raw", "best",
)
VALIDATION_OBJECT_COLUMNS = (
    "step", "epoch", "object_key", "taxonomy_id", "model_id", "strict_eligible",
    "fine_cd_l1_raw", "fine_cd_l1_x1000", "f_at_0_01", "f_at_0_01_percent",
)


def training_rng(device, seed):
    return torch.Generator(device=device).manual_seed(seed + 87178291199)


def training_loss(model, frozen, batch, device, variant, precision, backend, chunk, generator):
    partial, valid, complete = point_tensors(batch, device)
    prior = prior_points(frozen, partial, valid, precision)
    offset, distance = observation_geometry(prior, partial, valid, backend, chunk)
    paired = gather_targets(complete, coupled_indices(prior, complete))
    noise = torch.randn(prior.shape, dtype=torch.float32, device=device, generator=generator)
    time_value = torch.rand(len(prior), dtype=torch.float32, device=device, generator=generator)
    if variant == "residual":
        time_value.zero_()
    initial = source_points(prior, distance, noise, variant)
    between = torch.lerp(initial, paired, time_value[:, None, None])
    with autocast_context(device, precision):
        conditioning = model.condition(partial, valid, prior, offset, distance)
        velocity = model(between, time_value, prior, conditioning)
    return (velocity - (paired - initial)).square().mean()


def _validation_objects(frozen, model, loader, splits, device, spec, step, epoch):
    excluded = splits.overlap_keys["val"]
    inference = {"variant": spec["variant"], "input_seed": spec["seed"], "precision": spec["precision"]}
    model.eval()
    rows = []
    for batch, values in scored_batches(
        frozen, model, loader, device, inference, spec["knn_backend"], spec["knn_chunk"], NFE,
        diagnostics=False,
    ):
        for key, tax, object_id, (cd, score) in zip(batch["key"], batch["taxonomy"], batch["model"], values.tolist()):
            rows.append({
                "step": step, "epoch": epoch, "object_key": key, "taxonomy_id": tax, "model_id": object_id,
                "strict_eligible": key not in excluded, "fine_cd_l1_raw": cd, "fine_cd_l1_x1000": cd * 1000,
                "f_at_0_01": score, "f_at_0_01_percent": score * 100,
            })
    model.train()
    strict = [row for row in rows if row["strict_eligible"]]
    if (
        len({row["object_key"] for row in rows}) != len(rows)
        or len(rows) != PROTOCOL["official_validation_objects"]
        or len(strict) != PROTOCOL["strict_validation_objects"]
    ):
        raise ValueError("Validation did not cover the pinned official and strict memberships")
    fields = ("fine_cd_l1_raw", "fine_cd_l1_x1000", "f_at_0_01", "f_at_0_01_percent")
    summary = {
        "step": step, "epoch": epoch, "val_objects": len(rows), "strict_val_objects": len(strict),
        **{name: fmean(row[name] for row in rows) for name in fields},
        **{f"strict_{name}": fmean(row[name] for row in strict) for name in fields},
    }
    summary["selection_cd_l1_raw"] = summary["strict_fine_cd_l1_raw"]
    return rows, summary


def _save(output, spec, state, model, optimizer, generator, *, best):
    step = state["step"]
    relative = f"checkpoints/step-{step:08d}.pt"
    state["last_checkpoint"] = relative
    if best:
        state["best_checkpoint"] = relative
    atomic_checkpoint(output / relative, {
        "settings": spec, "step": step, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "training_rng": generator.get_state(),
    })
    write_json(output / "state.json", state)


def run_training(args, root, splits, device):
    torch.use_deterministic_algorithms(True)
    backend = choose_backend(args.knn_backend, device)
    torch.manual_seed(args.seed)
    model = Velocity().to(device).train()
    frozen = load_prior(args.weights, device)
    optimizer = torch.optim.AdamW(model.parameters(), **ADAMW)
    generator = training_rng(device, args.seed)
    training = PCNDataset(root, splits, "train", args.seed)
    validation = PCNDataset(root, splits, "val", args.seed, fixed_view=True)
    sampler = EpochSampler(training, args.seed, 0, 1, PROTOCOL["train_batch_size"])
    total_steps = sampler.batches * args.epochs
    stop = args.stop_after if args.stop_after is not None else total_steps
    if stop > total_steps:
        raise ValueError(f"--stop-after cannot exceed the declared {total_steps} steps")
    spec = {
        "variant": args.variant, "seed": args.seed, "epochs": args.epochs,
        "regime": "formal" if args.epochs == PROTOCOL["train_epochs"] else "pilot",
        "train_batch_size": PROTOCOL["train_batch_size"], "eval_batch_size": PROTOCOL["eval_batch_size"],
        "workers": args.workers, "steps_per_epoch": sampler.batches, "total_steps": total_steps,
        "checkpoint_every_steps": args.save_every, "log_every_steps": args.log_every,
        "precision": PROTOCOL["model_precision"], "knn_backend": backend, "knn_chunk": args.knn_chunk,
        "split_sha256": splits.sha256, "overlap_evidence_sha256": splits.overlap_evidence_sha256,
        "training_source_sha256": training_source(), "pcn_source_sha256": source_digest(),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()), "protocol": PROTOCOL,
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((output / ".train.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_file = output / "run.json"
        state_file = output / "state.json"
        state = {
            "step": 0, "train_objects_presented": 0, "elapsed_seconds": 0.0,
            "epoch_loss_sum": 0.0, "epoch_objects": 0,
            "last_checkpoint": None, "best_checkpoint": None, "best_epoch": None,
            "best_step": None, "best_val_cd_l1_raw": None, "best_val_f_at_0_01": None,
        }
        if args.resume:
            if read_json(run_file)["settings"] != spec:
                raise ValueError(f"Resume settings differ from {run_file}")
            if state_file.exists():
                state = read_json(state_file)
                payload = torch.load(output / state["last_checkpoint"], map_location="cpu", weights_only=True)
                if payload["step"] != state["step"] or payload["settings"] != spec:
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
                "data_root": str(root), "split_file": str(splits.path),
                "overlap_evidence": str(splits.overlap_evidence_path), "weights": str(args.weights.resolve()),
            })
        if state["step"] >= stop:
            print(f"Already completed {state['step']} steps in {output}", flush=True)
            return
        train_loader = make_loader(training, spec["train_batch_size"], args.workers, device, sampler)
        validation_loader = make_loader(validation, spec["eval_batch_size"], args.workers, device)
        step_log = _csv_log(stack, output / "train_steps.csv", STEP_COLUMNS, state["step"])
        epoch_log = _csv_log(stack, output / "training_epochs.csv", EPOCH_COLUMNS, state["step"])
        val_log = _csv_log(stack, output / "validation.csv", VALIDATION_COLUMNS, state["step"])
        object_log = _csv_log(stack, output / "validation_objects.csv", VALIDATION_OBJECT_COLUMNS, state["step"])
        print(f"Training {args.variant}, seed {args.seed}, {state['step']}/{total_steps} steps", flush=True)
        _run_epochs(
            args, output, splits, device, model, frozen, optimizer, generator, sampler, train_loader,
            validation_loader, spec, state, stop, (step_log, epoch_log, val_log, object_log),
        )


def _run_epochs(
    args, output, splits, device, model, frozen, optimizer, generator, sampler, train_loader,
    validation_loader, spec, state, stop, logs,
):
    step_log, epoch_log, val_log, object_log = logs
    start = time.monotonic() - state["elapsed_seconds"]
    window_start = time.monotonic()
    window_objects = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    first_epoch = state["step"] // sampler.batches
    for epoch_index in range(first_epoch, args.epochs):
        epoch = epoch_index + 1
        skip = state["step"] % sampler.batches
        sampler.start(epoch_index, skip)
        for batch_index, batch in enumerate(train_loader, start=skip + 1):
            step = state["step"] + 1
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(
                model, frozen, batch, device, spec["variant"], spec["precision"],
                spec["knn_backend"], spec["knn_chunk"], generator,
            )
            value = loss.detach().item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training objective at step {step}")
            loss.backward()
            optimizer.step()
            objects = len(batch["key"])
            state["step"] = step
            state["train_objects_presented"] += objects
            state["epoch_objects"] += objects
            state["epoch_loss_sum"] += value * objects
            window_objects += objects
            end_epoch = batch_index == sampler.batches
            save = end_epoch or step % args.save_every == 0 or step == stop
            if save or step % args.log_every == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                now = time.monotonic()
                throughput = window_objects / (now - window_start)
                step_log({
                    "step": step, "epoch": epoch, "batch_objects": objects,
                    "train_objects_presented": state["train_objects_presented"], "loss_raw": value,
                    "elapsed_seconds": now - start, "objects_per_second": throughput,
                    "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else "",
                })
                print(f"step {step}/{spec['total_steps']} loss={value:.7g} objects/s={throughput:.2f}", flush=True)
                window_start, window_objects = now, 0
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
            improved = False
            if end_epoch:
                if state["epoch_objects"] != PROTOCOL["train_objects"]:
                    raise RuntimeError(f"Unexpected number of training objects in epoch {epoch}")
                epoch_log({
                    "step": step, "epoch": epoch, "objects": state["epoch_objects"],
                    "loss_raw": state["epoch_loss_sum"] / state["epoch_objects"],
                    "elapsed_seconds": time.monotonic() - start,
                })
                rows, summary = _validation_objects(frozen, model, validation_loader, splits, device, spec, step, epoch)
                selection = summary["selection_cd_l1_raw"]
                improved = state["best_val_cd_l1_raw"] is None or selection < state["best_val_cd_l1_raw"]
                val_log({**summary, "best": improved})
                for row in rows:
                    object_log(row)
                if improved:
                    state.update(best_epoch=epoch, best_step=step, best_val_cd_l1_raw=selection,
                                 best_val_f_at_0_01=summary["strict_f_at_0_01"])
                state.update(epoch_loss_sum=0.0, epoch_objects=0)
                print(f"epoch {epoch} validation strict CD×1000={selection * 1000:.6f}", flush=True)
            if save:
                state["elapsed_seconds"] = time.monotonic() - start
                _save(output, spec, state, model, optimizer, generator, best=improved)
                window_start = time.monotonic()
            if step == stop:
                return
