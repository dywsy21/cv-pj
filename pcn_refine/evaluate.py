"""Run complete official/strict validation under the shared PCN metric."""

import json

import torch

from pcn_experiment.data import COMPLETE_POINTS, PCNDataset
from pcn_experiment.evaluate import (
    DEFINITIONS, MEASURES, OBJECT_COLUMNS, _category_rows, _object_rows, _summary, _write_csv, batch_metrics,
)
from pcn_experiment.runtime import environment, make_loader, point_tensors, sha256_file, write_json
from pcn_flow.protocol import PROTOCOL, QINGLEW_CHECKPOINT_SHA256

from .model import predict_points
from .runtime import inference_configuration


@torch.no_grad()
def evaluate_model(frozen, model, loader, splits, device, settings, backend, chunk, nfe, gain, output):
    split = loader.dataset.split
    excluded = splits.overlap_keys[split]
    rows = []
    for batch in loader:
        partial, valid, gt = point_tensors(batch, device)
        prediction = predict_points(
            frozen, model, partial, valid, precision=settings["precision"], backend=backend,
            chunk=chunk, nfe=nfe, gain=gain,
        )
        if prediction.shape != (len(partial), COMPLETE_POINTS, 3) or not prediction.isfinite().all().item():
            raise FloatingPointError(f"Invalid prediction for {batch['key']}")
        values = batch_metrics(partial, valid, gt, prediction, backend, chunk)
        if not values.isfinite().all().item():
            raise FloatingPointError(f"Non-finite metrics for {batch['key']}")
        rows.extend(_object_rows(batch, values, excluded))
    strict = [row for row in rows if row["strict_eligible"]]
    label = "validation" if split == "val" else "test"
    if (
        len(rows) != PROTOCOL[f"official_{label}_objects"]
        or len(strict) != PROTOCOL[f"strict_{label}_objects"]
        or {row["object_key"] for row in rows} != {record.key for record in loader.dataset.records}
    ):
        raise ValueError(f"Unexpected evaluation membership for {split}")
    categories, strict_categories = list(_category_rows(rows)), list(_category_rows(strict))
    output.mkdir(parents=True, exist_ok=True)
    per_object = output / "per_object.csv"
    _write_csv(per_object, OBJECT_COLUMNS, rows)
    category_columns = ("taxonomy_id", "category", "objects", "far_eligible_objects", *MEASURES)
    _write_csv(output / "by_category.csv", category_columns, categories)
    _write_csv(output / "by_category_strict.csv", category_columns, strict_categories)
    result = {
        **settings, "split": split, "input_view": 0, "requested_flow_nfe": nfe,
        "nfe": nfe if model is not None else 0, "gain": gain, "knn_backend": backend,
        "batch_size": loader.batch_size, "split_sha256": splits.sha256,
        "overlap_evidence_sha256": splits.overlap_evidence_sha256, "strict_excluded_keys": sorted(excluded),
        "frozen_pcn_sha256": QINGLEW_CHECKPOINT_SHA256, "environment": environment(device),
        "metrics": DEFINITIONS, "per_object_sha256": sha256_file(per_object),
        "summary": _summary(rows, categories), "strict_summary": _summary(strict, strict_categories),
    }
    write_json(output / "evaluation.json", result)
    print(json.dumps({key: result[key] for key in ("variant", "split", "nfe", "summary", "strict_summary")}), flush=True)
    return result


def run_evaluation(args, root, splits, device):
    output = args.output.resolve()
    if (output / "evaluation.json").exists():
        raise FileExistsError(f"A completed evaluation already exists in {output}")
    frozen, model, backend, settings = inference_configuration(args, device)
    dataset = PCNDataset(root, splits, "val", settings["input_seed"], fixed_view=True)
    loader = make_loader(dataset, args.batch_size, args.workers, device)
    nfe = settings["nfe"] if args.nfe is None else args.nfe
    evaluate_model(frozen, model, loader, splits, device, settings, backend, args.knn_chunk, nfe, args.gain, output)
