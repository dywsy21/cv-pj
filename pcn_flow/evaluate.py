"""Validation scoring and official/strict PCN evaluation of flow checkpoints."""

import json

import torch

from pcn_experiment.data import COMPLETE_POINTS, PCNDataset
from pcn_experiment.evaluate import (
    DEFINITIONS, MEASURES, OBJECT_COLUMNS, _category_rows, _object_rows, _summary, _write_csv, batch_metrics,
)
from pcn_experiment.geometry import bidirectional_distances, scores_at_threshold
from pcn_experiment.runtime import environment, make_loader, point_tensors, sha256_file, write_json

from .model import function_evaluations, predict_points
from .protocol import NFE, PROTOCOL, QINGLEW_CHECKPOINT_SHA256
from .runtime import inference_configuration, training_source


@torch.no_grad()
def scored_batches(frozen, model, loader, device, settings, backend, chunk, nfe, *, diagnostics):
    split = loader.dataset.split
    for batch in loader:
        partial, valid, complete = point_tensors(batch, device)
        fine = predict_points(
            frozen, model, partial, valid, keys=batch["key"], seed=settings["input_seed"],
            split=split, variant=settings["variant"], precision=settings["precision"],
            backend=backend, chunk=chunk, nfe=nfe,
        )
        if fine.shape != (len(partial), COMPLETE_POINTS, 3):
            raise ValueError(f"Unexpected completion shape {tuple(fine.shape)} for {batch['key']}")
        if diagnostics:
            values = batch_metrics(partial, valid, complete, fine, backend, chunk)
        else:
            fine_to_gt, gt_to_fine = bidirectional_distances(fine, complete, backend, chunk)
            cd = (fine_to_gt.mean(dim=1) + gt_to_fine.mean(dim=1)) / 2
            _, _, f_score = scores_at_threshold(fine_to_gt, gt_to_fine)
            values = torch.stack((cd, f_score), dim=1)
        if not ((fine.isfinite().all() & values.isfinite().all()).item()):
            raise FloatingPointError(f"Non-finite completion or score for {batch['key']}")
        yield batch, values.cpu()


def run_evaluation(args, root, splits, device):
    output = args.output.resolve()
    if (output / "evaluation.json").exists():
        raise FileExistsError(f"A completed evaluation already exists in {output}")
    frozen, model, backend, settings = inference_configuration(args, device)
    if args.split == "test" and model is not None and settings["training_epochs_completed"] != PROTOCOL["train_epochs"]:
        raise ValueError("Test scoring requires completion of the formal training protocol")
    if args.split == "test" and args.nfe != NFE:
        raise ValueError("The formal test uses the preregistered solver budget")

    dataset = PCNDataset(root, splits, args.split, settings["input_seed"], fixed_view=True)
    loader = make_loader(dataset, args.batch_size, args.workers, device)
    excluded = splits.overlap_keys[args.split]
    rows = []
    for batch, values in scored_batches(
        frozen, model, loader, device, settings, backend, args.knn_chunk, args.nfe, diagnostics=True,
    ):
        rows.extend(_object_rows(batch, values, excluded))
    strict_rows = [row for row in rows if row["strict_eligible"]]
    if (
        len({row["object_key"] for row in rows}) != len(dataset)
        or len(rows) != PROTOCOL[f"official_{'validation' if args.split == 'val' else 'test'}_objects"]
        or len(strict_rows) != PROTOCOL[f"strict_{'validation' if args.split == 'val' else 'test'}_objects"]
    ):
        raise ValueError("Unexpected official or strict PCN evaluation membership")
    categories = list(_category_rows(rows))
    strict_categories = list(_category_rows(strict_rows))
    output.mkdir(parents=True, exist_ok=True)
    per_object = output / "per_object.csv"
    _write_csv(per_object, OBJECT_COLUMNS, rows)
    columns = ("taxonomy_id", "category", "objects", "far_eligible_objects", *MEASURES)
    _write_csv(output / "by_category.csv", columns, categories)
    _write_csv(output / "by_category_strict.csv", columns, strict_categories)
    result = {
        **settings, "split": args.split, "input_view": 0,
        "requested_flow_nfe": args.nfe, "nfe": function_evaluations(settings["variant"], args.nfe),
        "split_sha256": splits.sha256, "overlap_evidence_sha256": splits.overlap_evidence_sha256,
        "strict_excluded_keys": sorted(excluded), "knn_backend": backend, "batch_size": args.batch_size,
        "frozen_pcn_sha256": QINGLEW_CHECKPOINT_SHA256, "training_source_sha256": training_source(),
        "environment": environment(device), "metrics": DEFINITIONS,
        "per_object_sha256": sha256_file(per_object), "summary": _summary(rows, categories),
        "strict_summary": _summary(strict_rows, strict_categories),
    }
    write_json(output / "evaluation.json", result)
    print(json.dumps({key: result[key] for key in ("variant", "split", "nfe", "summary", "strict_summary")}), flush=True)
