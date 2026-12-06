"""Train and evaluate the same-Q continuous spatial field on audited PCN views."""

from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

from frontier_fm.data import PCNPriors, ShuffledEpoch, batch_to_device, train_overlap
from frontier_fm.geometry import PRIOR_CHANNELS, SOURCE_CHANNELS, build_geometry
from frontier_fm.model import integrate
from frontier_fm.run import CD_DIRECTIONS, _pairs, _point_scores, source_hash
from pcn_experiment.data import PCNSplits, find_data_root
from pcn_experiment.evaluate import FAR_RADIUS, OBJECT_COLUMNS, _object_rows, _write_csv
from pcn_experiment.geometry import bidirectional_distances, choose_backend
from pcn_experiment.runtime import atomic_checkpoint, autocast_context, environment, make_loader, resolved_device, sha256_file, write_json

from .model import SpatialConfig, SpatialVelocity, inherit_hyper_symm
from .objective import Objective, training_loss


METRICS = (
    "cd_l1_x1000", "f_at_0_01_percent", "far_recall_at_0_01", "input_fidelity_x1000", *CD_DIRECTIONS,
)


def options():
    parser = ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    parser.add_argument("--train-tokens", type=Path, required=True)
    parser.add_argument("--cache", type=Path, action="append", required=True)
    parser.add_argument("--match-receipt", type=Path, required=True)
    parser.add_argument("--local-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, required=True)
    parser.add_argument("--val-count", type=int)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--eval-every", type=int, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--val-batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--nfe", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--volume", type=int, choices=(32, 64), default=64)
    parser.add_argument("--plane", type=int, choices=(64, 96), default=96)
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--backend", choices=("auto", "torch", "triton"), default="triton")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reflect", action="store_true")
    parser.add_argument("--retain-predictions", action="store_true")
    parser.add_argument("--warm-start", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if len(args.cache) != 6 or len(set(args.cache)) != 6:
        parser.error("Pass geo5k Q followed by Symm, X, Z, XZ and SimBa, in that order")
    if min(args.batch, args.val_batch, args.steps, args.eval_every, args.nfe) <= 0 or args.train_count < args.batch:
        parser.error("Expected positive step/batch counts and at least one training batch")
    return args


def summarize(scores):
    return {variant: {split: {key: values["category_macro"][key] for key in METRICS}
                      for split, values in tables.items()}
            for variant, tables in scores.items()}


def recipe_hash():
    digest = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(p.name.encode() + b"\n" + p.read_bytes())
    return digest.hexdigest()


@torch.no_grad()
def score(model, loader, device, objective, nfe, exclusions, *, initial=False, retain=False, warm_reference=None):
    model.eval()
    tables = {"prior": [], "flow": []}
    digests = {name: hashlib.sha256() for name in ("prior", "flow")}
    started = time.monotonic()
    zero_count, warm_difference, warm_rms, warm_bits = 0, None, None, None
    tokens, clouds = [], []
    for batch in loader:
        partial, valid, gt, prior, sources = batch_to_device(batch, device)
        geometry = build_geometry(prior, partial, valid, sources, objective.backend, objective.knn_chunk,
                                  transport=False)
        with autocast_context(device, objective.precision):
            context = model.condition(geometry, prior, partial, valid, sources)
            evolved = integrate(model, prior, context, nfe=nfe)
            zero = integrate(model, prior, context, nfe=nfe, gain=0)
            if zero.data_ptr() != prior.data_ptr() or not torch.equal(zero.view(torch.int32), prior.view(torch.int32)):
                raise AssertionError("The positive-NFE zero-gain run changed Q")
            zero_count += len(prior)
            if warm_reference is not None:
                reference_geometry = geometry._replace(
                    fine=geometry.fine[..., :PRIOR_CHANNELS + SOURCE_CHANNELS].contiguous(),
                    candidate_planes=geometry.candidate_planes[:1],
                )
                reference = warm_reference.condition(reference_geometry, prior, partial, valid, sources[:1])
                original = integrate(warm_reference, prior, reference, nfe=nfe)
                difference = evolved - original
                warm_difference = float(difference.abs().max())
                warm_rms = float(difference.square().mean().sqrt())
                warm_bits = torch.equal(evolved.view(torch.int32), original.view(torch.int32))
        names = batch["token"]
        gt_to_input, _ = bidirectional_distances(gt, partial, objective.backend, objective.knn_chunk)
        for method, points in {"prior": prior, "flow": evolved}.items():
            if not points.isfinite().all().item():
                raise FloatingPointError(f"Nonfinite spatial prediction at {batch['token']}")
            values, directions = _point_scores(partial, valid, gt, points, gt_to_input > FAR_RADIUS,
                                               objective.backend, objective.knn_chunk)
            tables[method].extend({**row, **dict(zip(CD_DIRECTIONS, parts))}
                                  for row, parts in zip(_object_rows(batch, values, exclusions),
                                                        directions.tolist(), strict=True))
            coordinates = points.cpu().numpy()
            for token, xyz in zip(names, coordinates, strict=True):
                digests[method].update(token.encode() + b"\n" + xyz.tobytes(order="C"))
            if method == "flow" and retain:
                tokens.extend(names)
                clouds.append(coordinates)
        if initial:
            break
    return tables, {
        "statistics": _pairs(tables, exclusions),
        **{f"{name}_bits_sha256": digest.hexdigest() for name, digest in digests.items()},
        "zero_gain_same_q_bits": zero_count == len(tables["prior"]) and zero_count > 0,
        "zero_gain_objects_checked": zero_count,
        "initial_max_abs_difference_from_warm_field": warm_difference,
        "initial_rms_difference_from_warm_field": warm_rms,
        "initial_warm_field_outputs_bitwise_identical": warm_bits,
        "seconds": time.monotonic() - started,
    }, (tokens, clouds)


def retain_best_predictions(output, step, model_path, evaluated):
    tokens, clouds = evaluated
    archive = output / f"best-predictions-{step:06d}.npz"
    with tempfile.NamedTemporaryFile(dir=output, prefix=".predictions-", delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            np.savez(temporary, tokens=np.asarray(tokens), xyz=np.concatenate(clouds),
                     model_sha256=sha256_file(model_path))
            temporary.flush()
            pending.replace(archive)
        finally:
            pending.unlink(missing_ok=True)
    return {"archive": archive.name, "sha256": sha256_file(archive)}


def data(args, output, splits):
    path = output / "train-tokens-requested.txt"
    items = args.train_tokens.read_text().splitlines()[:args.train_count]
    if len(items) != args.train_count:
        raise ValueError("The roster is smaller than the requested train set")
    text = "\n".join(items) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise ValueError("The authorized train prefix changed")
    else:
        path.write_text(text)
    root = find_data_root(args.data_root)
    train = PCNPriors(root, splits, "train", args.cache, 17,
                      train_excluded=train_overlap(args.overlap_evidence),
                      tokens_file=path, reflect=args.reflect,
                      cross_view=True)
    if len(train) != args.train_count:
        raise ValueError(f"The authorized train roster was not fully included: {len(train)}")
    validation = PCNPriors(root, splits, "val", args.cache, 17,
                           limit=args.val_count, require_full=args.val_count is None)
    return train, validation


def main():
    args = options()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = resolved_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    backend = choose_backend(args.backend, device)
    objective = Objective(backend=backend, precision=args.precision)
    splits = PCNSplits(args.split_file, args.overlap_evidence)
    train, validation = data(args, output, splits)
    receipt = json.loads(args.match_receipt.read_text())
    producers = [sha256_file(path / "producer.json") for path in args.cache]
    if (len(train), sha256_file(args.train_tokens), producers, len(validation), splits.sha256, splits.overlap_evidence_sha256) != (
            receipt["objects"], receipt["both_arms_ordered_training_tokens"], receipt["producer_sha256"],
            receipt["unchanged_mixed_batch_val_objects"], receipt["split_file_sha256"], receipt["overlap_evidence_sha256"]):
        raise ValueError("The spatial field does not have the same PCN queries and six inputs as the local field")
    reference = json.loads(args.local_reference.read_text())
    if train.token_sha256 != reference["settings"]["train"]["token_sha256"]:
        raise ValueError("The local and spatial trainers did not enumerate the same appearances in the same order")
    reference_flags = reference["training_command"]
    match_steps = int(reference_flags[reference_flags.index("--steps") + 1])
    if (args.seed, args.batch, args.nfe, args.lr, args.reflect) != (17, 8, 4, .000085, True) or match_steps != 2560:
        raise ValueError("The initial two training epochs must match the local comparison settings")
    sampler = ShuffledEpoch(len(train), args.seed)
    trace = make_loader(train, args.batch, args.workers, device, sampler)
    validator = make_loader(validation, args.val_batch, args.workers, device)
    config = SpatialConfig(extra_sources=len(args.cache) - 1, volume_resolution=args.volume,
                           plane_resolution=args.plane)
    model = SpatialVelocity(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: .1 + .9 * (1 + math.cos(math.pi * min(step, match_steps) / match_steps)) / 2,
    )
    path_rng = torch.Generator(device=device).manual_seed(args.seed + 0x1764A23F)
    metadata = {
        "field": asdict(config), "supervision": asdict(objective), "seed": args.seed, "steps": args.steps,
        "batch": args.batch, "val_batch": args.val_batch, "eval_every": args.eval_every,
        "val_nfe": args.nfe, "lr": args.lr, "augmentation": args.reflect,
        "retain_predictions": args.retain_predictions,
        "train_objects": len(train), "train_token_sha256": train.token_sha256,
        "scoring_split": "val",
        "val_objects": len(validation), "val_token_sha256": validation.token_sha256,
        "manifest_sha256": splits.sha256, "overlap_sha256": splits.overlap_evidence_sha256,
        "source_sha256": recipe_hash(), "shared_flow_source_sha256": source_hash(),
        "caches": [str(path.resolve()) for path in args.cache],
        "source_producers": producers,
        "matched_inputs_sha256": sha256_file(args.match_receipt),
        "local_reference_run": {"path": str(args.local_reference.resolve()), "sha256": sha256_file(args.local_reference),
                                "matched_steps": match_steps},
        "learning_rate": "same cosine schedule through step 2560, then stay at its final rate",
        "soft_f_temperature": [.00235, .0016, match_steps],
        "selection_metric": ["maximum strict category-macro F at 0.01", "minimum strict category-macro CD L1"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "receptive_field_voxels": [7, 17, 37, 77],
        "receptive_field_plane_pixels": [7, 17],
    }
    parent = torch.load(args.warm_start, weights_only=True, map_location="cpu")
    warm_config = SpatialConfig(extra_sources=1, volume_resolution=args.volume, plane_resolution=args.plane)
    expected_warm = (asdict(warm_config), splits.sha256, splits.overlap_evidence_sha256, producers[1])
    actual_warm = (parent["metadata"]["field"], parent["metadata"]["manifest_sha256"],
                   parent["metadata"]["overlap_sha256"], parent["metadata"]["source_producers"][1])
    if actual_warm != expected_warm:
        raise ValueError("The warm field must use the original Hyper and Symm channels")
    metadata["warm_start"] = {"path": str(args.warm_start.resolve()), "sha256": sha256_file(args.warm_start),
                              "step": parent["step"], "original_producers": parent["metadata"]["source_producers"],
                              "new_input_weights_initialized_to_zero": True}
    step, epoch, consumed, best, best_step = 0, 0, 0, (float("inf"), float("inf")), 0
    if args.resume:
        checkpoint = torch.load(output / "latest.pt", weights_only=True, map_location="cpu")
        if checkpoint["metadata"] != metadata:
            raise ValueError("Resume requires exact code, settings, batch and source identities")
        model.load_state_dict(checkpoint["model"])
        schedule.load_state_dict(checkpoint["schedule"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        path_rng.set_state(checkpoint["path_rng"])
        step, epoch, consumed, best, best_step = (checkpoint[x] for x in
                                                  ("step", "epoch", "consumed", "best", "best_step"))
    else:
        inherit_hyper_symm(model, parent["model"])
        warm_reference = SpatialVelocity(warm_config).to(device).eval()
        warm_reference.load_state_dict({key: value for key, value in parent["model"].items()
                                        if not key.startswith("aux_head.")}, strict=True)
        write_json(output / "run.json", {**metadata, "environment": environment(device), "command": sys.argv})
        (output / "train-tokens.txt").write_text("\n".join(train.tokens) + "\n")
        (output / "val-tokens.txt").write_text("\n".join(validation.tokens) + "\n")
        _, initial, _ = score(model, validator, device, objective, args.nfe, set(), initial=True,
                              warm_reference=warm_reference)
        del warm_reference
        write_json(output / "initial-smoke.json", initial)
        print(json.dumps({"kind": "initial", **initial}), flush=True)

    exclusions = splits.overlap_keys["val"]
    metrics = ("loss", "cfm", "endpoint_cd", "f_miss", "smoothness", "target_rms", "cross_view")
    timing, samples = time.monotonic(), 0
    total = torch.zeros(len(metrics), device=device)
    with (output / "events.jsonl").open("a") as events:
        def log(row):
            text = json.dumps(row, allow_nan=False)
            print(text, file=events, flush=True)
            print(text, flush=True)

        while step < args.steps:
            if consumed == len(train):
                epoch, consumed = epoch + 1, 0
            sampler.epoch, sampler.skip = epoch, consumed
            model.train()
            for batch in trace:
                partial, valid, gt, prior, sources = batch_to_device(batch, device)
                alternate = tuple(batch[name].to(device, non_blocking=True)
                                  for name in ("alternate", "alternate_valid"))
                optimizer.zero_grad(set_to_none=True)
                progress = min(step, match_steps - 1) / (match_steps - 1)
                temperature = .00235 * (1 - progress) + .0016 * progress
                loss, terms = training_loss(model, prior, partial, valid, sources, gt, objective,
                                            path_rng, alternate=alternate, f_temperature=temperature)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
                if not gradient.isfinite().item() or not loss.isfinite().item():
                    raise FloatingPointError(f"Nonfinite spatial step {step + 1}")
                optimizer.step()
                schedule.step()
                step += 1
                consumed += len(prior)
                samples += len(prior)
                total += terms * len(prior)
                assess = step % args.eval_every == 0 or step == args.steps
                if step == 1 or step % 16 == 0 or assess:
                    memory = {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2} if device.type == "cuda" else {}
                    log({"kind": "step", "step": step, "epoch": epoch, "epoch_objects": consumed,
                         "batch": len(prior), **dict(zip(metrics, (total / samples).tolist())),
                         "soft_f_temperature": temperature, "lr": schedule.get_last_lr()[0],
                         "last_gradient_norm": float(gradient),
                         "objects_per_second": samples / (time.monotonic() - timing), **memory})
                    total.zero_()
                    samples, timing = 0, time.monotonic()
                if assess:
                    tables, summary, coordinates = score(model, validator, device, objective, args.nfe, exclusions,
                                                        retain=args.retain_predictions)
                    metrics_now = summary["statistics"]["flow"]["strict"]["category_macro"]
                    current = (-metrics_now["f_at_0_01_percent"], metrics_now["cd_l1_x1000"])
                    improved = current < best
                    if improved:
                        best, best_step = current, step
                    state = {"metadata": metadata, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "schedule": schedule.state_dict(), "path_rng": path_rng.get_state(),
                             "step": step, "epoch": epoch, "consumed": consumed, "best": best, "best_step": best_step}
                    if improved:
                        atomic_checkpoint(output / "best.pt", state)
                        if args.retain_predictions:
                            summary["retained_predictions"] = retain_best_predictions(output, step, output / "best.pt",
                                                                                     coordinates)
                        write_json(output / "best-evaluation.json", {"step": step, **summary})
                        for name, rows in tables.items():
                            _write_csv(output / f"{name}-best.csv", (*OBJECT_COLUMNS, *CD_DIRECTIONS), rows)
                    atomic_checkpoint(output / "latest.pt", state)
                    atomic_checkpoint(output / f"val-step{step:06d}.pt", state)
                    write_json(output / "evaluation.json", {"step": step, **summary})
                    log({"kind": "val", "step": step, "best_step": best_step,
                         "metrics": summarize(summary["statistics"]),
                         "prior_bits_sha256": summary["prior_bits_sha256"],
                         "flow_bits_sha256": summary["flow_bits_sha256"],
                         "zero_gain_same_q_bits": summary["zero_gain_same_q_bits"],
                         "zero_gain_objects_checked": summary["zero_gain_objects_checked"],
                         "seconds": summary["seconds"]})
                    model.train()
                    timing = time.monotonic()
                elif step % 640 == 0:
                    atomic_checkpoint(output / "latest.pt", {"metadata": metadata, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), "path_rng": path_rng.get_state(),
                        "step": step, "epoch": epoch, "consumed": consumed, "best": best, "best_step": best_step})
                if step == args.steps:
                    break


if __name__ == "__main__":
    main()
