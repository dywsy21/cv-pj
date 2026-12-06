"""Evaluate or run the released qinglew PCN checkpoint with zero optimizer updates."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from pcn_experiment.data import PCNDataset, PCNSplits, find_data_root, read_cloud, sample_partial
from pcn_experiment.evaluate import DEFINITIONS, MEASURES, OBJECT_COLUMNS, _category_rows, _object_rows, _summary, _write_csv, batch_metrics
from pcn_experiment.geometry import choose_backend
from pcn_experiment.model import PCN, load_qinglew_state
from pcn_experiment.runtime import autocast_context, environment, make_loader, point_tensors, resolved_device, sha256_file, source_digest, write_json
from pcn_experiment.train import QINGLEW_CHECKPOINT_SHA256, QINGLEW_COMMIT
from predict_pcn import write_cloud


SEED = 17
PRECISION = "bfloat16"


@torch.no_grad()
def evaluate(args, model, device, provenance):
    root = find_data_root(args.data_root)
    splits = PCNSplits(args.split_file, args.overlap_evidence)
    backend = choose_backend(args.knn_backend, device)
    columns = ("taxonomy_id", "category", "objects", "far_eligible_objects", *MEASURES)
    for split, official_count, strict_count in (("val", 800, 797), ("test", 1200, 1189)):
        dataset = PCNDataset(root, splits, split, SEED, fixed_view=True)
        loader = make_loader(dataset, args.batch_size, args.workers, device)
        excluded = splits.overlap_keys[split]
        rows = []
        for batch in loader:
            partial, valid, complete = point_tensors(batch, device)
            with autocast_context(device, PRECISION):
                _, fine = model(partial, valid)
            metrics = batch_metrics(partial, valid, complete, fine, backend, 1024)
            if not metrics.isfinite().all().item():
                raise FloatingPointError(f"Nonfinite metrics for {batch['key']}")
            rows.extend(_object_rows(batch, metrics, excluded))
        strict_rows = [row for row in rows if row["strict_eligible"]]
        if len(rows) != official_count or len(strict_rows) != strict_count:
            raise ValueError("Unexpected official or strict holdout count")
        categories = list(_category_rows(rows))
        strict_categories = list(_category_rows(strict_rows))
        summary = _summary(rows, categories)
        strict_summary = _summary(strict_rows, strict_categories)
        output = args.output / f"eval-{split}"
        output.mkdir(parents=True, exist_ok=True)
        per_object = output / "per_object.csv"
        _write_csv(per_object, OBJECT_COLUMNS, rows)
        _write_csv(output / "by_category.csv", columns, categories)
        _write_csv(output / "by_category_strict.csv", columns, strict_categories)
        write_json(output / "evaluation.json", {
            **provenance, "split": split, "input_view": 0, "input_seed": SEED,
            "data_root": str(root), "split_sha256": splits.sha256,
            "overlap_evidence_sha256": splits.overlap_evidence_sha256,
            "strict_excluded_keys": sorted(excluded), "knn_backend": backend,
            "per_object_sha256": sha256_file(per_object), "metrics": DEFINITIONS,
            "summary": summary, "strict_summary": strict_summary,
        })
        print(
            f"Published checkpoint direct inference on {split} "
            f"official {len(rows)} and strict {len(strict_rows)} objects, "
            f"strict CD-L1×1000 {strict_summary['sample_mean']['cd_l1_x1000']:.6f} and "
            f"F@0.01 {strict_summary['sample_mean']['f_at_0_01_percent']:.4f}%",
            flush=True,
        )


@torch.no_grad()
def predict(args, model, device, provenance):
    source, output = args.partial.resolve(), args.output.resolve()
    details = output.with_suffix(output.suffix + ".json")
    if output.suffix not in (".pcd", ".npy") or source == output:
        raise ValueError("Choose a distinct .pcd or .npy output path")
    if output.exists() or details.exists():
        raise FileExistsError(output)
    raw = read_cloud(source)
    digest = sha256_file(source)
    generator = np.random.default_rng(np.random.SeedSequence([SEED, int(digest[:16], 16)]))
    xyz, valid, source_indices = sample_partial(raw, generator)
    points = torch.from_numpy(xyz).unsqueeze(0).to(device)
    mask = torch.from_numpy(valid).unsqueeze(0).to(device)
    with autocast_context(device, PRECISION):
        _, fine = model(points, mask)
    cloud = fine[0].float().cpu().numpy()
    if cloud.shape != (16384, 3) or not np.isfinite(cloud).all():
        raise ValueError("Invalid 16384-point prediction")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_cloud(output, cloud)
    write_json(details, {
        **provenance, "input_seed": SEED, "source_partial": str(source), "source_partial_sha256": digest,
        "sampled_source_indices": source_indices.tolist(), "valid_sampled_points": int(valid.sum()),
        "prediction_shape": list(cloud.shape), "prediction_sha256": sha256_file(output),
    })
    print(f"Wrote {len(cloud)} predicted XYZ points to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    commands = parser.add_subparsers(dest="command", required=True)
    scores = commands.add_parser("evaluate")
    scores.add_argument("--data-root", type=Path, required=True)
    scores.add_argument("--split-file", type=Path, required=True)
    scores.add_argument("--overlap-evidence", type=Path, required=True)
    scores.add_argument("--output", type=Path, required=True)
    scores.add_argument("--knn-backend", default="triton")
    scores.add_argument("--batch-size", type=int, default=16)
    scores.add_argument("--workers", type=int, default=6)
    one = commands.add_parser("predict")
    one.add_argument("--partial", type=Path, required=True)
    one.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.weights = args.weights.resolve()
    digest = sha256_file(args.weights)
    if digest != QINGLEW_CHECKPOINT_SHA256:
        raise ValueError("Weight digest does not identify the pinned public PCN checkpoint")
    device = resolved_device(args.device)
    published = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = PCN("A")
    load_qinglew_state(model, published)
    model = model.to(device).eval()
    provenance = {
        "variant": "qinglew-public", "architecture": "A", "source": "upstream", "optimizer_steps": 0,
        "selection": "direct inference from the pinned release", "upstream_commit": QINGLEW_COMMIT,
        "upstream_checkpoint": str(args.weights), "upstream_checkpoint_sha256": digest,
        "conversion": "PCN('A') and pcn_experiment.model.load_qinglew_state",
        "source_sha256": source_digest(), "adapter_sha256": sha256_file(Path(__file__)),
        "environment": environment(device), "model_precision": PRECISION, "command": sys.argv,
    }
    if args.command == "evaluate":
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "provenance.json", {**provenance, "input_seed": SEED})
        evaluate(args, model, device, provenance)
    else:
        predict(args, model, device, provenance)


if __name__ == "__main__":
    main()
