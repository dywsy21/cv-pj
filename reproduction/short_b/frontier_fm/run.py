"""Train, validate, and apply a conditional short flow with paired frozen controls."""

import fcntl
import hashlib
import importlib
import json
import math
import os
import pickle
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from pcn_experiment.data import PCNSplits, find_data_root, read_cloud, sample_partial
from pcn_experiment.evaluate import (
    DEFINITIONS, FAR_RADIUS, OBJECT_COLUMNS, _category_rows, _object_rows, _summary, _write_csv,
)
from pcn_experiment.geometry import F_RADIUS, bidirectional_distances, choose_backend, scores_at_threshold
from pcn_experiment.runtime import (
    atomic_checkpoint, autocast_context, environment, make_loader, resolved_device, sha256_file, write_json,
)
from pcn_flow.model import load_prior, prior_points
from predict_pcn import write_cloud

from .data import PCNPriors, ShuffledEpoch, batch_to_device, read_prior, train_overlap
from .geometry import build_geometry
from .model import FieldConfig, VelocityField, integrate, refine
from .objective import training_loss


FORMAT = 2
BASE_METRICS = ("cd_l1_x1000", "f_at_0_01_percent", "input_fidelity_x1000", "far_recall_at_0_01",
                "precision_at_0_01", "recall_at_0_01")
METRIC_LABELS = ("cd", "f", "fidelity", "far_recall", "precision", "recall")
CD_DIRECTIONS = ("cd_prediction_to_gt_x1000", "cd_gt_to_prediction_x1000")
DEFINITIONS = {
    **DEFINITIONS, CD_DIRECTIONS[0]: "1000 times mean nearest Euclidean distance from prediction to GT",
    CD_DIRECTIONS[1]: "1000 times mean nearest Euclidean distance from GT to prediction",
}


def source_hash():
    sha = hashlib.sha256()
    packages = ("frontier_fm", "pcn_experiment", "pcn_flow")
    for name in packages:
        module = importlib.import_module(name)
        for path in sorted(Path(module.__file__).parent.glob("*.py")):
            sha.update(f"{name}/{path.name}\n".encode())
            sha.update(path.read_bytes())
    sha.update(Path(importlib.import_module("predict_pcn").__file__).read_bytes())
    return sha.hexdigest()


def _device(args):
    device = resolved_device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.set_device(device)
    args.backend = choose_backend(args.backend, device)
    return device


def _data(args):
    root = find_data_root(args.data_root)
    splits = PCNSplits(args.split_file, args.overlap_evidence)
    return root, splits


def _provider(args, device):
    if args.pcn_weights is None:
        return None
    frozen = load_prior(args.pcn_weights, device)

    def predict(partial, valid):
        return prior_points(frozen, partial, valid, args.pcn_precision)
    return predict


def _layout(dataset):
    receipts = [root / "producer.json" for root in dataset.caches]
    return {"root": str(dataset.root), "split": dataset.split, "sampling_seed": dataset.sampling_seed,
            "source_caches": [str(path) for path in dataset.caches],
            "cache_producer_sha256": [sha256_file(path) if path.is_file() else None for path in receipts],
            "objects": len(dataset), "views": len(dataset.tokens), "token_sha256": dataset.token_sha256}


def _state_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT:
        raise ValueError(f"Unsupported Flow checkpoint format in {path}")
    model = VelocityField(FieldConfig(**saved["model_config"]))
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), saved


def _summarize(rows):
    categories = list(_category_rows(rows))
    result = _summary(rows, categories)
    for key in CD_DIRECTIONS:
        by_category = {}
        for row in rows:
            by_category.setdefault(row["taxonomy_id"], []).append(row[key])
        result["sample_mean"][key] = fmean(row[key] for row in rows) if rows else None
        result["category_macro"][key] = fmean(map(fmean, by_category.values())) if rows else None
    return result


def _initialize(model, saved, dataset):
    original = FieldConfig(**saved["model_config"])
    updated = model.config
    if original == updated:
        model.load_state_dict(saved["model"])
        return
    if (replace(updated, extra_sources=original.extra_sources) != original
            or updated.extra_sources <= original.extra_sources):
        raise ValueError("Initial checkpoint has a different field architecture")
    trained = saved["settings"]["train"]
    expected = trained["source_caches"]
    actual = [str(path) for path in dataset.caches][:len(expected)]
    if actual != expected:
        recorded = trained.get("cache_producer_sha256", [])
        receipts = [root / "producer.json" for root in dataset.caches[:len(expected)]]
        current = [sha256_file(path) if path.is_file() else None for path in receipts]
        if len(recorded) != len(expected) or not all(recorded) or current != recorded:
            raise ValueError("Keep the original source order and producer identities when adding new source channels")

    expanded = model.state_dict()
    for name, parameter in saved["model"].items():
        if name == "local.0.weight":
            expanded[name].zero_()
            expanded[name][:, :parameter.shape[1]].copy_(parameter)
        elif name in ("field.3.weight", "field.3.bias"):
            expanded[name][:parameter.shape[0]].copy_(parameter)
        else:
            expanded[name] = parameter
    model.load_state_dict(expanded)


def _pairs(rows, holdout_exclusions):
    return {variant: {
        "official": _summarize(records),
        "strict": _summarize([row for row in records if row["object_key"] not in holdout_exclusions]),
    } for variant, records in rows.items()}


def _point_scores(partial, valid, gt, prediction, far, backend, chunk):
    forward, reverse = bidirectional_distances(prediction, gt, backend, chunk)
    input_to_fine, _ = bidirectional_distances(partial, prediction, backend, chunk)
    forward_mean, reverse_mean = forward.mean(dim=1), reverse.mean(dim=1)
    precision, recall, f_score = scores_at_threshold(forward, reverse)
    valid_count = valid.sum(dim=1)
    fidelity = input_to_fine.masked_fill(~valid, 0).sum(dim=1) / valid_count
    coverage = ((input_to_fine < F_RADIUS) & valid).sum(dim=1) / valid_count
    far_count = far.sum(dim=1)
    far_recall = (far & (reverse < F_RADIUS)).sum(dim=1)
    standard = torch.stack(((forward_mean + reverse_mean) / 2, precision, recall, f_score,
                            fidelity, coverage, valid_count, far_count, far_recall), dim=1)
    directions = torch.stack((forward_mean * 1000, reverse_mean * 1000), dim=1)
    return standard, directions


def _brief(summary):
    return {variant: {split: {label: stats["category_macro"][key] for key, label in zip((*BASE_METRICS, *CD_DIRECTIONS), (*METRIC_LABELS, *CD_DIRECTIONS))}
                      for split, stats in splits.items()} for variant, splits in summary.items()}


def _deltas(summary):
    baseline = summary["prior"]
    return {variant: {split: {
        level: {key: (value - baseline[split][level][key]
                      if value is not None and baseline[split][level][key] is not None else None)
                for key, value in score[level].items()}
        for level in ("sample_mean", "category_macro")
    } for split, score in splits.items()}
        for variant, splits in summary.items() if variant != "prior"}


@torch.no_grad()
def validate(model, loader, provider, device, args, excluded, *, gains, include_baseline=True, include_components=False):
    started = time.monotonic()
    model.eval()
    fields = {f"flow-g{gain:g}": gain for gain in gains}
    rows = {"prior": []} if include_baseline else {}
    rows.update({name: [] for name in fields})
    if include_components:
        rows.update({f"prior-source{index + 1}": [] for index in range(model.config.extra_sources)})
    digest = hashlib.sha256()
    for batch in loader:
        partial, valid, gt, prior, sources = batch_to_device(batch, device, provider)
        geometry = build_geometry(prior, partial, valid, sources, args.backend, args.knn_chunk,
                                  transport=model.config.transport)
        with autocast_context(device, args.precision):
            condition = model.condition(geometry)
            predictions = {name: integrate(model, prior, condition, nfe=args.nfe, gain=gain, solver=args.solver)
                           for name, gain in fields.items()}
            if include_baseline:
                identity = integrate(model, prior, condition, nfe=args.nfe, gain=0, solver=args.solver)
                if identity.data_ptr() != prior.data_ptr() or not torch.equal(identity.view(torch.int32), prior.view(torch.int32)):
                    raise AssertionError("Velocity-disabled output differs from the paired frozen prior")
                prior_cpu = prior.cpu().numpy()
                for token, points in zip(batch["token"], prior_cpu):
                    digest.update(token.encode() + b"\n")
                    digest.update(points.tobytes(order="C"))
                predictions["prior"] = identity
        if include_components:
            predictions.update({f"prior-source{index + 1}": points for index, points in enumerate(sources)})
        gt_to_input, _ = bidirectional_distances(gt, partial, args.backend, args.knn_chunk)
        far = gt_to_input > FAR_RADIUS
        for name, prediction in predictions.items():
            values, directional = _point_scores(partial, valid, gt, prediction, far, args.backend, args.knn_chunk)
            if not values.isfinite().all().item():
                raise FloatingPointError(f"Non-finite metrics for {name} on {batch['token']}")
            records = _object_rows(batch, values, excluded)
            rows[name].extend({**record, **dict(zip(CD_DIRECTIONS, directions))}
                              for record, directions in zip(records, directional.tolist()))
    return rows, {
        "summary": _pairs(rows, excluded), "seconds": time.monotonic() - started,
        "paired_prior_bits_sha256": digest.hexdigest() if include_baseline else None,
        "zero_velocity_bitwise_identity": include_baseline,
    }


def _record(stream, value):
    print(json.dumps(value, allow_nan=False), file=stream, flush=True)


def train(args):
    device = _device(args)
    root, splits = _data(args)
    provider = _provider(args, device)
    excluded = train_overlap(args.overlap_evidence)
    train_set = PCNPriors(root, splits, "train", args.prior_cache, args.sampling_seed,
                          train_excluded=excluded, limit=args.train_limit, reflect=args.reflect,
                          require_full=args.require_full_train, tokens_file=args.train_tokens,
                          cross_view=args.cross_view_weight > 0, view_schedule=args.train_view_schedule)
    val_set = PCNPriors(root, splits, "val", args.prior_cache, args.sampling_seed,
                        limit=args.val_limit, require_full=args.val_limit is None)
    if args.batch_size > len(train_set):
        raise ValueError("Training batch size cannot exceed the number of cached training objects")
    config = FieldConfig(args.width, args.blocks, args.max_speed, max(0, len(args.prior_cache) - 1), args.transport)
    sampler = ShuffledEpoch(len(train_set), args.train_seed)
    train_loader = make_loader(train_set, args.batch_size, args.workers, device, sampler)
    val_loader = make_loader(val_set, args.val_batch_size, args.val_workers, device)
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train(args, run, splits, provider, device, config, train_set, val_set, sampler, train_loader, val_loader)


def _recover_selected_checkpoint(path, latest):
    if not latest["best_step"]:
        return
    selected = None
    if path.is_file():
        try:
            selected = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, EOFError, RuntimeError, pickle.UnpicklingError):
            pass
    if (selected and selected.get("step") == latest["best_step"]
            and selected.get("best_key") == latest["best_key"] and selected.get("settings") == latest["settings"]):
        return
    if latest["step"] != latest["best_step"]:
        raise RuntimeError("The selected checkpoint is missing and the latest state is from a different step")
    # A selection is committed to latest.pt before publishing best.pt.
    # A restart in that interval can recover the exact selected state.
    atomic_checkpoint(path, latest)


def _train(args, run, splits, provider, device, config, train_set, val_set, sampler, train_loader, val_loader):
    settings = {key: value for key, value in vars(args).items()
                if isinstance(value, (bool, int, float, str)) and key not in ("command", "resume")}
    settings.update({
        "train": _layout(train_set), "val": _layout(val_set), "split_sha256": splits.sha256,
        "overlap_evidence_sha256": splits.overlap_evidence_sha256, "field": asdict(config),
        "prior_checkpoint_sha256": sha256_file(args.pcn_weights) if args.pcn_weights else None,
        "source_sha256": source_hash(),
    })
    torch.manual_seed(args.train_seed)
    model = VelocityField(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr * 0.1)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if initial["format"] != FORMAT:
            raise ValueError("Initial checkpoint uses an unsupported format")
        _initialize(model, initial, train_set)
        settings["init_checkpoint_sha256"] = sha256_file(args.init_checkpoint)
    stream_seed = (args.train_seed + 0x1764A23F) % (1 << 63)
    generator = torch.Generator(device=device).manual_seed(stream_seed)
    step, epoch, seen = 0, 0, 0
    view_counts = [0] * 8
    best_key, best_step = (math.inf, math.inf), 0
    best_path, latest_path = run / "best.pt", run / "latest.pt"
    if args.resume:
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Run settings, input layout, or source changed since the saved checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["path_rng"])
        step, epoch, seen = state["step"], state["epoch"], state["seen"]
        view_counts = list(state["view_counts"])
        if state["best_key"]:
            best_key, best_step = tuple(state["best_key"]), state["best_step"]
            _recover_selected_checkpoint(best_path, state)
    else:
        if (run / "run.json").exists() or latest_path.exists():
            raise FileExistsError(f"Choose a new run directory or use --resume: {run}")
        (run / "train-tokens.txt").write_text("\n".join(train_set.tokens) + "\n")
        (run / "val-tokens.txt").write_text("\n".join(val_set.tokens) + "\n")
        write_json(run / "run.json", {"settings": settings, "environment": environment(device),
                                     "path_rng_seed": stream_seed, "training_command": list(os.sys.argv)})
    if step == args.steps:
        print(json.dumps({"kind": "already-complete", "step": step, "best_step": best_step}), flush=True)
        return

    def checkpoint():
        return {"format": FORMAT, "model_config": asdict(config), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "path_rng": generator.get_state(), "settings": settings, "step": step, "epoch": epoch, "seen": seen,
                "view_counts": view_counts.copy(),
                "best_key": list(best_key) if best_step else [], "best_step": best_step}

    loss_total = torch.zeros(8, device=device)
    log_time = time.monotonic()
    log_steps = 0
    log_objects = 0
    cached_baseline = None
    with (run / "events.jsonl").open("a", encoding="utf-8") as stream:
        while step < args.steps:
            if seen == len(train_set):
                epoch, seen = epoch + 1, 0
            sampler.epoch, sampler.skip = epoch, seen
            model.train()
            for batch in train_loader:
                partial, valid, gt, prior, sources = batch_to_device(batch, device, provider)
                optimizer.zero_grad(set_to_none=True)
                alternate = None
                if args.cross_view_weight:
                    alternate = tuple(batch[key].to(device, non_blocking=True) for key in ("alternate", "alternate_valid"))
                progress = step / max(1, args.steps - 1)
                f_temperature = (1 - progress) * args.f_temperature_start + progress * args.f_temperature_end
                loss, values = training_loss(model, prior, partial, valid, sources, gt, args, generator,
                                             alternate=alternate, f_temperature=f_temperature)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if not torch.isfinite(gradient_norm).item():
                    raise FloatingPointError(f"Non-finite gradient at step {step + 1}")
                optimizer.step()
                scheduler.step()
                step += 1
                seen += len(prior)
                for view in batch["view"].tolist():
                    view_counts[view] += 1
                log_objects += len(prior)
                loss_total += values
                log_steps += 1

                assess = step % args.eval_every == 0 or step == args.steps
                if log_steps == args.log_every or assess or step == 1:
                    elapsed = time.monotonic() - log_time
                    stats = (loss_total / log_steps).tolist()
                    loss_names = ("loss", "cfm", "endpoint_cd", "soft_f_miss", "smoothness", "target_rms",
                                  "alternate_view_distance", "far_threshold_gap")
                    event = dict(zip(loss_names, stats, strict=True))
                    event.update({"kind": "train", "step": step, "epoch": epoch, "epoch_objects": seen,
                                  "objects_per_second": log_objects / elapsed, "lr": optimizer.param_groups[0]["lr"],
                                  "train_view_counts": view_counts.copy(), "soft_f_temperature": f_temperature,
                                  "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                                  if device.type == "cuda" else None})
                    _record(stream, event)
                    _record(os.sys.stdout, event)
                    loss_total.zero_()
                    log_steps, log_objects, log_time = 0, 0, time.monotonic()

                if assess:
                    _, results = validate(model, val_loader, provider, device, args, splits.overlap_keys["val"],
                                          gains=(args.gain,), include_baseline=cached_baseline is None)
                    variant = f"flow-g{args.gain:g}"
                    if cached_baseline is None:
                        cached_baseline = {key: results[key] for key in ("paired_prior_bits_sha256",
                                                                         "zero_velocity_bitwise_identity")}
                        cached_baseline["prior"] = results["summary"]["prior"]
                    else:
                        results["summary"]["prior"] = cached_baseline["prior"]
                        results.update({key: cached_baseline[key] for key in ("paired_prior_bits_sha256",
                                                                            "zero_velocity_bitwise_identity")})
                    score = results["summary"][variant]["strict"]["category_macro"]
                    cd, negative_f = score["cd_l1_raw"], -score["f_at_0_01"]
                    rank = (cd, negative_f) if args.select_by == "cd" else (negative_f, cd)
                    improved = rank < best_key
                    if improved:
                        best_key, best_step = rank, step
                    saved = checkpoint()
                    atomic_checkpoint(latest_path, saved)
                    if improved:
                        atomic_checkpoint(best_path, saved)
                    if args.retain_val_checkpoints:
                        atomic_checkpoint(run / f"validation-step{step:05d}.pt", saved)
                    event = {"kind": "val", "step": step, "best_step": best_step, "seconds": results["seconds"],
                             "metrics": _brief(results["summary"]),
                             "paired_prior_bits_sha256": results["paired_prior_bits_sha256"],
                             "zero_velocity_bitwise_identity": results["zero_velocity_bitwise_identity"]}
                    _record(stream, event)
                    _record(os.sys.stdout, event)
                    write_json(run / "latest-validation.json", {"step": step, "best_step": best_step, **results})
                    model.train()
                    log_time = time.monotonic()

                if not assess and step % args.save_every == 0:
                    atomic_checkpoint(latest_path, checkpoint())
                if step == args.steps:
                    break


def evaluate(args):
    device = _device(args)
    root, splits = _data(args)
    provider = _provider(args, device)
    model, saved = _state_model(args.checkpoint, device)
    settings = saved["settings"]
    if settings["split_sha256"] != splits.sha256 or settings["overlap_evidence_sha256"] != splits.overlap_evidence_sha256:
        raise ValueError("Evaluation split or overlap audit differs from training")
    expected_sources = max(0, len(args.prior_cache) - 1)
    if expected_sources != model.config.extra_sources:
        raise ValueError("Evaluation and checkpoint use different numbers of priors")
    sample_seed = settings["sampling_seed"] if args.sampling_seed is None else args.sampling_seed
    dataset = PCNPriors(root, splits, "val", args.prior_cache, sample_seed, limit=args.val_limit,
                        require_full=args.val_limit is None)
    loader = make_loader(dataset, args.val_batch_size, args.val_workers, device)
    rows, results = validate(model, loader, provider, device, args, splits.overlap_keys["val"],
                             gains=args.gains, include_components=args.include_components)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for variant, records in rows.items():
        _write_csv(output / f"{variant}.csv", ("token", *OBJECT_COLUMNS, *CD_DIRECTIONS), [
            {"token": f"val/{row['object_key']}/{row['input_view']:02d}", **row} for row in records
        ])
    write_json(output / "evaluation.json", {
        "device": environment(device), "source_sha256": source_hash(), "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint), "training_step": saved["step"],
        "train_seed": settings["train_seed"], "dataset": _layout(dataset),
        "split_sha256": splits.sha256, "overlap_evidence_sha256": splits.overlap_evidence_sha256,
        "strict_excluded_keys": sorted(splits.overlap_keys["val"]), "solver": args.solver,
        "backend": args.backend, "precision": args.precision, "nfe": args.nfe, "gains": args.gains,
        "tables_sha256": {name: sha256_file(output / f"{name}.csv") for name in rows},
        "paired_delta": _deltas(results["summary"]), "metrics": DEFINITIONS, **results,
    })
    print(json.dumps(_brief(results["summary"]), allow_nan=False, indent=2), flush=True)


@torch.no_grad()
def predict(args):
    output = args.output.resolve()
    receipt = output.with_suffix(output.suffix + ".json")
    if output.suffix not in (".npy", ".pcd") or output.exists() or receipt.exists():
        raise ValueError(f"Choose a new .npy or .pcd output path: {output}")
    device = _device(args)
    model, saved = _state_model(args.checkpoint, device)
    seed = saved["settings"]["sampling_seed"] if args.sampling_seed is None else args.sampling_seed
    partial_source = args.partial.resolve()
    partial_sha = sha256_file(partial_source)
    raw = read_cloud(partial_source)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(partial_sha[:16], 16)]))
    points, valid_array, indices = sample_partial(raw, rng)
    points = torch.from_numpy(points).unsqueeze(0).to(device)
    valid = torch.from_numpy(valid_array).unsqueeze(0).to(device)
    source_info = []
    if args.prior:
        priors = tuple(torch.from_numpy(read_prior(path)).unsqueeze(0).to(device) for path in args.prior)
        source_info = [{"path": str(path.resolve()), "sha256": sha256_file(path)} for path in args.prior]
    elif args.provider:
        from .export import load_factory

        provider = load_factory(args.provider, args.provider_spec, device)
        token = args.token or f"deployment/{partial_sha}"
        arrays = provider((raw,), (token,))
        priors = tuple(torch.as_tensor(array, device=device) for array in arrays)
        source_info = [{"provider": args.provider, "provider_spec_sha256": sha256_file(args.provider_spec), "token": token}]
    else:
        priors = (_provider(args, device)(points, valid),)
        source_info = [{"pcn_weights": str(args.pcn_weights.resolve()), "sha256": sha256_file(args.pcn_weights)}]
    if not priors or not all(tensor.dtype == torch.float32 and torch.isfinite(tensor).all().item() for tensor in priors):
        raise ValueError("Prior source must deliver a nonempty sequence of finite float32 arrays")
    prior, *sources = priors
    completed = refine(model, prior, points, valid, sources=tuple(sources), backend=args.backend,
                       chunk=args.knn_chunk, precision=args.precision, nfe=args.nfe, gain=args.gain,
                       solver=args.solver)
    prediction = completed[0].cpu().numpy()
    if prediction.shape != (16384, 3) or not np.isfinite(prediction).all():
        raise ValueError("Expected 16384 finite prediction XYZ coordinates")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as staging_dir:
        staged = Path(staging_dir) / output.name
        write_cloud(staged, prediction)
        os.link(staged, output)
    write_json(receipt, {
        "checkpoint_sha256": sha256_file(args.checkpoint), "training_step": saved["step"],
        "train_seed": saved["settings"]["train_seed"], "sampling_seed": seed,
        "partial_path": str(partial_source), "partial_sha256": partial_sha, "partial_points": len(raw),
        "sampled_indices": indices.tolist(), "sampled_valid_count": int(valid_array.sum()), "prior_sources": source_info,
        "prior_xyz_sha256": hashlib.sha256(prior[0].cpu().numpy().tobytes(order="C")).hexdigest(),
        "solver": args.solver, "nfe": args.nfe, "gain": args.gain, "device": environment(device),
        "precision": args.precision, "backend": args.backend, "prediction_points": len(prediction),
        "prediction_sha256": sha256_file(output), "source_sha256": source_hash(),
    })
    print(f"Wrote {len(prediction)} completed XYZ points to {output}", flush=True)
