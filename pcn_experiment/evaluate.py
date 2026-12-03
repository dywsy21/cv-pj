"""Per-object completion metrics and equal-object/equal-category summaries."""

import csv
import json
import os
from statistics import fmean

import torch

from .data import CATEGORIES, PCNDataset
from .geometry import F_RADIUS, bidirectional_distances, choose_backend, scores_at_threshold
from .runtime import (
    autocast_context,
    environment,
    make_loader,
    point_tensors,
    resolved_device,
    selected_checkpoint,
    sha256_file,
    source_digest,
    write_json,
)


FAR_RADIUS = 0.03
MEASURES = (
    "cd_l1_raw", "cd_l1_x1000",
    "precision_at_0_01", "recall_at_0_01", "f_at_0_01", "f_at_0_01_percent",
    "input_fidelity_raw", "input_fidelity_x1000", "input_coverage_at_0_01",
    "far_recall_at_0_01",
)
OBJECT_COLUMNS = (
    "object_key", "taxonomy_id", "model_id", "category", "input_view", "strict_eligible",
    "valid_input_count", "far_gt_count", "far_recalled_gt_count", *MEASURES,
)
DEFINITIONS = {
    "coordinates": "original paired PCN coordinates with no added centering or rescaling",
    "cd_l1_raw": "half the sum of the mean prediction-to-GT and mean GT-to-prediction Euclidean nearest distances",
    "cd_l1_x1000": "1000 times cd_l1_raw",
    "f_at_0_01": "harmonic mean of prediction precision and GT recall for Euclidean nearest distance strictly below 0.01; zero if both are zero",
    "f_at_0_01_percent": "100 times f_at_0_01",
    "input_fidelity_raw": "mean Euclidean nearest distance from valid sampled input points to the prediction",
    "input_fidelity_x1000": "1000 times input_fidelity_raw",
    "input_coverage_at_0_01": "fraction of valid sampled inputs with a predicted point strictly within 0.01",
    "far_recall_at_0_01": "fraction of far GT points with predicted point strictly within 0.01; far means nearest distance to valid sampled input strictly above 0.03",
    "far_empty": "null in JSON and blank in CSV if far_gt_count is zero; excluded from the far-recall mean",
    "sample_mean": "arithmetic mean of eligible objects per metric",
    "category_macro": "arithmetic mean of nonempty category means per metric, with equal category weights",
    "strict_eligible": "the object's complete cloud did not match a training complete cloud in the audited PCN archive",
}


def batch_metrics(partial, valid, complete, fine, backend, chunk):
    fine_to_gt, gt_to_fine = bidirectional_distances(fine, complete, backend, chunk)
    input_to_fine, _ = bidirectional_distances(partial, fine, backend, chunk)
    gt_to_input, _ = bidirectional_distances(complete, partial, backend, chunk)
    # Padding repeats valid points, so it leaves GT-to-input distances exactly unchanged.
    cd = (fine_to_gt.mean(dim=1) + gt_to_fine.mean(dim=1)) / 2
    precision, recall, f_score = scores_at_threshold(fine_to_gt, gt_to_fine)
    valid_count = valid.sum(dim=1)
    fidelity = input_to_fine.masked_fill(~valid, 0).sum(dim=1) / valid_count
    coverage = ((input_to_fine < F_RADIUS) & valid).sum(dim=1) / valid_count
    far = gt_to_input > FAR_RADIUS
    far_count = far.sum(dim=1)
    far_recalled = (far & (gt_to_fine < F_RADIUS)).sum(dim=1)
    return torch.stack((cd, precision, recall, f_score, fidelity, coverage, valid_count, far_count, far_recalled), dim=1)


def _object_rows(batch, values, excluded):
    for index, metrics in enumerate(values.tolist()):
        cd, precision, recall, f_score, fidelity, coverage, valid_count, far_count, far_recalled = metrics
        taxonomy = batch["taxonomy"][index]
        key = batch["key"][index]
        yield {
            "object_key": key,
            "taxonomy_id": taxonomy,
            "model_id": batch["model"][index],
            "category": CATEGORIES[taxonomy],
            "input_view": int(batch["view"][index]),
            "strict_eligible": key not in excluded if excluded is not None else None,
            "valid_input_count": int(valid_count),
            "far_gt_count": int(far_count),
            "far_recalled_gt_count": int(far_recalled),
            "cd_l1_raw": cd,
            "cd_l1_x1000": cd * 1000,
            "precision_at_0_01": precision,
            "recall_at_0_01": recall,
            "f_at_0_01": f_score,
            "f_at_0_01_percent": f_score * 100,
            "input_fidelity_raw": fidelity,
            "input_fidelity_x1000": fidelity * 1000,
            "input_coverage_at_0_01": coverage,
            "far_recall_at_0_01": far_recalled / far_count if far_count else None,
        }


def _means(rows):
    result = {}
    for name in MEASURES:
        values = [row[name] for row in rows if row[name] is not None]
        result[name] = fmean(values) if values else None
    return result


def _category_rows(rows):
    for taxonomy, name in CATEGORIES.items():
        objects = [row for row in rows if row["taxonomy_id"] == taxonomy]
        yield {
            "taxonomy_id": taxonomy,
            "category": name,
            "objects": len(objects),
            "far_eligible_objects": sum(row["far_gt_count"] > 0 for row in objects),
            **_means(objects),
        }


def _summary(rows, categories):
    return {
        "objects": len(rows),
        "far_eligible_objects": sum(row["far_gt_count"] > 0 for row in rows),
        "far_eligible_categories": sum(row["far_eligible_objects"] > 0 for row in categories),
        "sample_mean": _means(rows),
        "category_macro": _means(categories),
    }


def _write_csv(path, columns, rows):
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


@torch.no_grad()
def run_evaluation(args, root, splits):
    device = resolved_device(args.device)
    backend = choose_backend(args.knn_backend, device)
    model, settings, state, checkpoint = selected_checkpoint(args.run, device)
    if settings["split_sha256"] != splits.sha256:
        raise ValueError("Evaluation manifest differs from the training manifest")
    if state["step"] != settings["steps"]:
        raise ValueError("Finish the declared training budget before evaluation")
    sanity = settings["regime"] == "sanity"
    if not sanity and settings["overlap_evidence_sha256"] != splits.overlap_evidence_sha256:
        raise ValueError("Evaluation duplicate GT audit differs from the training audit")
    if args.split == "test" and sanity:
        raise ValueError("Independent test evaluation requires a full training run")
    if args.split == "train" and not sanity:
        raise ValueError("Training-set evaluation is the fixed 32-object sanity diagnostic")
    dataset = PCNDataset(root, splits, args.split, settings["seed"], sanity=sanity, fixed_view=True)
    excluded = None
    if args.split in ("val", "test") and splits.overlap_evidence_sha256:
        excluded = splits.overlap_keys[args.split]
    loader = make_loader(dataset, args.batch_size, args.workers, device)
    rows = []
    print(f"Evaluating {settings['variant']} selected at step {state['best_step']} on {len(dataset)} {args.split} objects", flush=True)
    for batch in loader:
        partial, valid, complete = point_tensors(batch, device)
        with autocast_context(device, settings["mixed_precision"]):
            _, fine = model(partial, valid)
        values = batch_metrics(partial, valid, complete, fine, backend, args.knn_chunk)
        if not values.isfinite().all().item():
            raise FloatingPointError(f"Non-finite evaluation metric for {batch['key']}")
        rows.extend(_object_rows(batch, values, excluded))

    categories = list(_category_rows(rows))
    summary = _summary(rows, categories)
    strict_summary = None
    output = (args.output or args.run / f"eval-{args.split}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    per_object = output / "per_object.csv"
    _write_csv(per_object, OBJECT_COLUMNS, rows)
    category_columns = ("taxonomy_id", "category", "objects", "far_eligible_objects", *MEASURES)
    _write_csv(output / "by_category.csv", category_columns, categories)
    if excluded is not None:
        strict_rows = [row for row in rows if row["strict_eligible"]]
        strict_categories = list(_category_rows(strict_rows))
        strict_summary = _summary(strict_rows, strict_categories)
        _write_csv(output / "by_category_strict.csv", category_columns, strict_categories)
    write_json(output / "evaluation.json", {
        "variant": settings["variant"],
        "split": args.split,
        "input_view": 0,
        "input_seed": settings["seed"],
        "split_sha256": splits.sha256,
        "overlap_evidence_sha256": splits.overlap_evidence_sha256,
        "strict_excluded_keys": sorted(excluded) if excluded is not None else None,
        "data_root": str(root),
        "source_sha256": source_digest(),
        "knn_backend": backend,
        "environment": environment(device),
        "training_settings": settings,
        "selected_checkpoint": str(checkpoint),
        "selected_checkpoint_sha256": sha256_file(checkpoint),
        "selected_step": state["best_step"],
        "selected_val_cd_l1_raw": state["best_val_cd_l1_raw"],
        "selected_val_f_at_0_01": state.get("best_val_f_at_0_01"),
        "selected_val_official_cd_l1_raw": state.get("best_val_official_cd_l1_raw"),
        "selected_val_strict_cd_l1_raw": state.get("best_val_strict_cd_l1_raw"),
        "training_steps_completed": state["step"],
        "training_unique_objects_seen": state["train_unique_seen"],
        "per_object_sha256": sha256_file(per_object),
        "metrics": DEFINITIONS,
        "summary": summary,
        "strict_summary": strict_summary,
    })
    print(json.dumps({"official": summary, "strict": strict_summary}, indent=2), flush=True)
