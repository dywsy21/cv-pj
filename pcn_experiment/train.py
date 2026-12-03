"""Matched-step training, validation-only selection, and recoverable run state."""

import csv
import fcntl
import hashlib
import math
import os
import random
import sys
import time
from contextlib import ExitStack

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler

from .data import PCNDataset
from .geometry import bidirectional_distances, chamfer_l1, choose_backend, scores_at_threshold
from .model import PCN, load_qinglew_state
from .runtime import (
    atomic_checkpoint,
    autocast_context,
    environment,
    initialization_digests,
    make_loader,
    point_tensors,
    read_json,
    resolved_device,
    selected_checkpoint,
    sha256_file,
    source_digest,
    write_json,
)


STEP_COLUMNS = (
    "step", "epoch", "batch_in_epoch", "batch_objects", "train_unique_seen",
    "loss_raw", "coarse_cd_l1_raw", "fine_cd_l1_raw", "fine_cd_l1_x1000",
    "elapsed_seconds", "objects_per_second", "peak_cuda_mib",
)
VAL_COLUMNS = (
    "step", "val_objects", "fine_cd_l1_raw", "fine_cd_l1_x1000", "f_at_0_01", "f_at_0_01_percent",
    "strict_val_objects", "strict_fine_cd_l1_raw", "strict_fine_cd_l1_x1000", "strict_f_at_0_01",
    "strict_f_at_0_01_percent", "selection_cd_l1_raw", "best",
)
VAL_OBJECT_COLUMNS = (
    "step", "object_key", "taxonomy_id", "model_id", "strict_eligible",
    "fine_cd_l1_raw", "fine_cd_l1_x1000", "f_at_0_01", "f_at_0_01_percent",
)
QINGLEW_COMMIT = "3b3d1ce97d926d9f08fdc60b08954238fa0816d7"
QINGLEW_CHECKPOINT_SHA256 = "1ca77c1f9326d1445fbbadac5232f7a4c23513d2ea4e49bd7cde3f3cba32351a"


class EpochSampler(Sampler):
    def __init__(self, dataset, seed, rank, world, batch_size):
        self.dataset = dataset
        self.seed = seed
        self.rank = rank
        self.world = world
        self.local_batch = batch_size // world
        self.per_rank = math.ceil(len(dataset) / world)
        self.batches = math.ceil(self.per_rank / self.local_batch)
        self.indices = []

    def start(self, epoch, skip):
        self.dataset.set_epoch(epoch)
        generator = torch.Generator().manual_seed(self.seed + epoch)
        order = torch.randperm(len(self.dataset), generator=generator).tolist()
        target = self.world * self.per_rank
        if target > len(order):
            order.extend(order[i % len(self.dataset)] for i in range(target - len(order)))
        self.indices = order[self.rank::self.world][skip * self.local_batch:]

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return iter(self.indices)

    def unique_seen(self, step):
        return min(step * self.local_batch * self.world, len(self.dataset))


def _csv_log(stack, path, columns, committed_step):
    rows = []
    if path.is_file() and committed_step:
        with path.open(newline="", encoding="utf-8") as old:
            for row in csv.DictReader(old):
                try:
                    if int(row["step"]) <= committed_step and all(row.get(column) is not None for column in columns):
                        rows.append(row)
                except (TypeError, ValueError):
                    continue
    pending = path.with_suffix(".csv.tmp")
    with pending.open("w", newline="", encoding="utf-8") as clean:
        writer = csv.DictWriter(clean, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)
    stream = stack.enter_context(path.open("a", newline="", encoding="utf-8"))
    writer = csv.DictWriter(stream, fieldnames=columns)

    def log(row):
        writer.writerow(row)
        stream.flush()

    return log


@torch.no_grad()
def _validate(model, loader, device, precision, backend, chunk, rank, world):
    model.eval()
    values = torch.zeros((len(loader.dataset), 2), device=device, dtype=torch.float32)
    offset = rank
    for batch in loader:
        partial, valid, complete = point_tensors(batch, device)
        with autocast_context(device, precision):
            _, fine = model(partial, valid)
        fine_to_gt, gt_to_fine = bidirectional_distances(fine, complete, backend, chunk)
        cd = (fine_to_gt.mean(dim=1) + gt_to_fine.mean(dim=1)) / 2
        _, _, f_score = scores_at_threshold(fine_to_gt, gt_to_fine)
        end = offset + world * len(partial)
        values[offset:end:world] = torch.stack((cd, f_score), dim=1)
        offset = end
    if world > 1:
        dist.all_reduce(values)
    model.train()
    return values.cpu()


def _initialize(model, args, splits):
    if args.init_from is None and args.init_pcn_pytorch is None:
        return None
    if args.init_pcn_pytorch:
        checkpoint = args.init_pcn_pytorch.resolve()
        checkpoint_digest = sha256_file(checkpoint)
        if checkpoint_digest != QINGLEW_CHECKPOINT_SHA256:
            raise ValueError(f"Expected the pinned PCN-PyTorch checkpoint SHA-256 {QINGLEW_CHECKPOINT_SHA256}, got {checkpoint_digest}")
        load_qinglew_state(model, torch.load(checkpoint, map_location="cpu", weights_only=True))
        provenance = {
            "source": "qinglew/PCN-PyTorch",
            "upstream_commit": QINGLEW_COMMIT,
            "upstream_checkpoint": f"https://github.com/qinglew/PCN-PyTorch/blob/{QINGLEW_COMMIT}/checkpoint/best_l1_cd.pth",
        }
    else:
        source, spec, state, checkpoint = selected_checkpoint(args.init_from, torch.device("cpu"))
        if spec["variant"] != "A" or spec["regime"] != "full" or spec["split_sha256"] != splits.sha256:
            raise ValueError("Warmup must be a full variant A run on the same official split manifest")
        if state["step"] != spec["steps"]:
            raise ValueError("Warmup must complete its declared training budget before branching")
        model.load_state_dict(source.state_dict(), strict=model.variant == "A")
        checkpoint_digest = sha256_file(checkpoint)
        provenance = {
            "source": "our full variant A validation-selected checkpoint",
            "selected_step": state["best_step"],
            "val_cd_l1_raw": state["best_val_cd_l1_raw"],
        }
    if model.variant != "A":
        with torch.no_grad():
            model.local_projection.weight.zero_()
    return {
        **provenance,
        "checkpoint_sha256": checkpoint_digest,
        "new_local_projection": "zero initialized in B and C",
        "optimizer": "reset",
    }


def run_training(args, root, splits):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = resolved_device(args.device)
    if args.batch_size % world:
        raise ValueError("The global batch size must be divisible by the number of training processes")
    if world > 1 and device.type != "cuda":
        raise ValueError("Distributed training requires one CUDA device per process")
    if device.type == "cuda":
        if world > 1:
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        elif device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        with ExitStack() as stack:
            _train(args, root, splits, device, rank, world, stack)
    finally:
        if world > 1:
            dist.destroy_process_group()


def _train(args, root, splits, device, rank, world, stack):
    sanity = args.regime == "sanity"
    steps = args.steps if args.steps is not None else 100
    validate_every = args.validate_every or (steps if sanity else 2500)
    save_every = args.save_every or (25 if sanity else 2500)
    log_every = args.log_every or (1 if sanity else 20)
    backend = choose_backend(args.knn_backend, device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = PCN(args.variant)
    warmup = _initialize(model, args, splits)
    shared_init, local_init = initialization_digests(model)
    train_data = PCNDataset(root, splits, "train", args.seed, sanity=sanity, fixed_view=sanity)
    val_data = PCNDataset(root, splits, "val", args.seed)
    pool = [record.key for record in train_data.records]
    strict_val = torch.tensor([record.key not in splits.overlap_keys["val"] for record in val_data.records])
    official_val_count, strict_val_count = len(val_data), int(strict_val.sum())
    select_strict = not sanity
    settings = {
        "variant": args.variant,
        "regime": args.regime,
        "seed": args.seed,
        "steps": steps,
        "global_batch_size": args.batch_size,
        "world_size": world,
        "evaluation_batch_size_per_device": args.eval_batch_size,
        "optimizer": {"name": "Adam", "lr": args.lr, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0},
        "objective": "CD-L1(coarse, gt) + CD-L1(fine, gt); half the two mean Euclidean nearest distances",
        "validation_every_steps": validate_every,
        "checkpoint_every_steps": save_every,
        "log_every_steps": log_every,
        "validation_split": "val",
        "validation_view": 0,
        "validation_selection": "strict_val_cd_l1" if select_strict else "official_val_cd_l1",
        "validation_selection_count": strict_val_count if select_strict else official_val_count,
        "validation_official_count": official_val_count,
        "validation_strict_count": strict_val_count,
        "validation_strict_excluded_keys": sorted(splits.overlap_keys["val"]),
        "validation_tie_rule": "earlier checkpoint",
        "overlap_evidence_sha256": splits.overlap_evidence_sha256,
        "training_views": [0] if sanity else list(range(8)),
        "training_augmentation": "none" if sanity else "paired independent x and z reflections with probability 0.5 per axis",
        "split_sha256": splits.sha256,
        "train_pool_sha256": hashlib.sha256("\n".join(pool).encode()).hexdigest(),
        "train_pool_size": len(pool),
        "warmup": warmup,
        "mixed_precision": args.precision,
        "deterministic_algorithms": args.deterministic,
        "knn_backend": backend,
        "knn_chunk": args.knn_chunk,
        "initial_shared_sha256": shared_init,
        "initial_local_sha256": local_init,
        "source_sha256": source_digest(),
    }
    output = args.output.resolve()
    state_file = output / "state.json"
    run_file = output / "run.json"
    state = {
        "step": 0,
        "train_unique_seen": 0,
        "elapsed_seconds": 0.0,
        "last_checkpoint": None,
        "best_checkpoint": None,
        "best_step": None,
        "best_val_cd_l1_raw": None,
        "best_val_f_at_0_01": None,
        "best_val_official_cd_l1_raw": None,
        "best_val_strict_cd_l1_raw": None,
    }
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context((output / ".train.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (output / "checkpoints").mkdir(exist_ok=True)
        if not args.resume:
            if run_file.exists():
                raise FileExistsError(f"{output} already contains a run. Use --resume or a new --output.")
            write_json(run_file, {
                "settings": settings, "environment": environment(device), "command": sys.argv,
                "data_root": str(root), "split_file": str(splits.path), "workers_per_device": args.workers,
                "overlap_evidence": str(splits.overlap_evidence_path) if splits.overlap_evidence_path else None,
                "sanity_objects": pool if sanity else None,
                "warmup_run": str(args.init_from.resolve()) if args.init_from else None,
                "external_checkpoint": str(args.init_pcn_pytorch.resolve()) if args.init_pcn_pytorch else None,
            })
        elif not run_file.exists():
            raise FileNotFoundError(f"Cannot resume missing run {run_file}")
    if world > 1:
        dist.barrier()
    if args.resume:
        saved_settings = read_json(run_file)["settings"]
        if settings != saved_settings:
            differences = sorted(key for key in settings if settings[key] != saved_settings.get(key))
            raise ValueError(f"Resume settings changed: {', '.join(differences)}")
        if state_file.exists():
            state = read_json(state_file)
    if state["step"] == steps:
        if rank == 0:
            print(f"Already completed {steps} training steps in {output}", flush=True)
        return

    if world > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    if state["last_checkpoint"] is not None:
        payload = torch.load(output / state["last_checkpoint"], map_location="cpu", weights_only=True)
        if payload["step"] != state["step"] or payload["settings"] != settings:
            raise ValueError(f"Inconsistent last checkpoint in {output}")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
    training_model = DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    training_model.train()

    sampler = EpochSampler(train_data, args.seed, rank, world, args.batch_size)
    train_loader = make_loader(train_data, sampler.local_batch, args.workers, device, sampler)
    val_loader = make_loader(val_data, args.eval_batch_size, args.workers, device, range(rank, len(val_data), world))
    if rank == 0:
        step_log = _csv_log(stack, output / "train_steps.csv", STEP_COLUMNS, state["step"])
        val_log = _csv_log(stack, output / "validation.csv", VAL_COLUMNS, state["step"])
        val_object_log = _csv_log(stack, output / "validation_objects.csv", VAL_OBJECT_COLUMNS, state["step"])
        print(f"Training {args.variant}/{args.regime} for {steps} steps ({backend}, {device}, world={world})", flush=True)
    else:
        step_log, val_log, val_object_log = None, None, None
    step = state["step"]
    base_time = time.monotonic() - state["elapsed_seconds"]
    window_start = time.monotonic()
    window_objects = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(step // sampler.batches, math.ceil(steps / sampler.batches)):
        skip = step % sampler.batches
        sampler.start(epoch, skip)
        for batch_number, batch in enumerate(train_loader, start=skip + 1):
            step += 1
            partial, valid, complete = point_tensors(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.precision):
                coarse, fine = training_model(partial, valid)
            coarse_loss = chamfer_l1(coarse, complete, backend, args.knn_chunk).mean()
            fine_loss = chamfer_l1(fine, complete, backend, args.knn_chunk).mean()
            loss = coarse_loss + fine_loss
            if not loss.isfinite().item():
                raise FloatingPointError(f"Non-finite training loss at step {step}")
            loss.backward()
            optimizer.step()
            window_objects += len(partial) * world

            validation_due = step % validate_every == 0 or step == steps
            save_due = validation_due or step % save_every == 0
            if step % log_every == 0 or save_due:
                scalar = torch.stack((coarse_loss.detach(), fine_loss.detach()))
                if world > 1:
                    dist.all_reduce(scalar, op=dist.ReduceOp.SUM)
                    scalar /= world
                coarse_value, fine_value = scalar.tolist()
                now = time.monotonic()
                if rank == 0:
                    row = {
                        "step": step, "epoch": epoch + 1, "batch_in_epoch": batch_number,
                        "batch_objects": len(partial) * world, "train_unique_seen": sampler.unique_seen(step),
                        "loss_raw": coarse_value + fine_value, "coarse_cd_l1_raw": coarse_value,
                        "fine_cd_l1_raw": fine_value, "fine_cd_l1_x1000": fine_value * 1000,
                        "elapsed_seconds": now - base_time, "objects_per_second": window_objects / (now - window_start),
                        "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else "",
                    }
                    step_log(row)
                    print(f"step {step}/{steps}  loss={row['loss_raw']:.6f}  objects/s={row['objects_per_second']:.2f}", flush=True)
                window_start, window_objects = now, 0
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

            val_value, val_f, is_best = None, None, False
            if validation_due:
                per_object = _validate(model, val_loader, device, args.precision, backend, args.knn_chunk, rank, world)
                if not per_object.isfinite().all().item():
                    raise FloatingPointError(f"Non-finite validation metric at step {step}")
                official_cd, official_f = per_object.mean(dim=0, dtype=torch.float64).tolist()
                strict_cd, strict_f = per_object[strict_val].mean(dim=0, dtype=torch.float64).tolist()
                val_value, val_f = (strict_cd, strict_f) if select_strict else (official_cd, official_f)
                is_best = state["best_val_cd_l1_raw"] is None or val_value < state["best_val_cd_l1_raw"]
                if rank == 0:
                    for record, eligible, (cd, f_score) in zip(val_data.records, strict_val.tolist(), per_object.tolist()):
                        val_object_log({
                            "step": step, "object_key": record.key, "taxonomy_id": record.taxonomy,
                            "model_id": record.model, "strict_eligible": eligible,
                            "fine_cd_l1_raw": cd, "fine_cd_l1_x1000": cd * 1000,
                            "f_at_0_01": f_score, "f_at_0_01_percent": f_score * 100,
                        })
                    val_log({
                        "step": step, "val_objects": official_val_count, "fine_cd_l1_raw": official_cd,
                        "fine_cd_l1_x1000": official_cd * 1000, "f_at_0_01": official_f,
                        "f_at_0_01_percent": official_f * 100, "strict_val_objects": strict_val_count,
                        "strict_fine_cd_l1_raw": strict_cd, "strict_fine_cd_l1_x1000": strict_cd * 1000,
                        "strict_f_at_0_01": strict_f, "strict_f_at_0_01_percent": strict_f * 100,
                        "selection_cd_l1_raw": val_value, "best": is_best,
                    })
                    print(f"validation at {step}: official CD-L1={official_cd:.6f} F@0.01={official_f:.2%} "
                          f"({official_val_count}); strict CD-L1={strict_cd:.6f} F@0.01={strict_f:.2%} "
                          f"({strict_val_count}); selection={settings['validation_selection']}", flush=True)
            if save_due:
                relative = f"checkpoints/step-{step:08d}.pt"
                if is_best:
                    state.update(
                        best_checkpoint=relative, best_step=step, best_val_cd_l1_raw=val_value,
                        best_val_f_at_0_01=val_f, best_val_official_cd_l1_raw=official_cd,
                        best_val_strict_cd_l1_raw=strict_cd, best_val_official_f_at_0_01=official_f,
                        best_val_strict_f_at_0_01=strict_f,
                    )
                state.update(
                    step=step, last_checkpoint=relative, train_unique_seen=sampler.unique_seen(step),
                    elapsed_seconds=time.monotonic() - base_time,
                )
                if rank == 0:
                    atomic_checkpoint(output / relative, {
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                        "settings": settings, "val_cd_l1_raw": val_value, "val_f_at_0_01": val_f,
                    })
                    write_json(state_file, state)
                if world > 1:
                    dist.barrier()
                window_start = time.monotonic()
            if step == steps:
                return
