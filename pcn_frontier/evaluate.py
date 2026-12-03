"""Score full validation caches with exact nearest neighbors in original PCN coordinates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import fmean
import time

import numpy as np
import scipy
from scipy.spatial import cKDTree

from .adapter import (
    CATEGORIES, COMPLETE_POINTS, COUNTS, OVERLAP_SHA256, PRODUCER, SPLIT_SHA256, appearances,
    array_sha256, atomic_json, get_prediction, load_complete, load_partial, official_splits, read_json,
    sha256_file, write_csv,
)


F_RADIUS = 0.01
FAR_RADIUS = 0.03
PRIMARY = ("cd_l1_x1000", "f_at_0_01_percent")
MEASURES = (
    "cd_l1_x1000", "cd_pred_to_gt_x1000", "cd_gt_to_pred_x1000", "cd_l1_pointr_ignore_zero_sum_x1000",
    "precision_at_0_01", "recall_at_0_01",
    "f_at_0_01_percent", "input_fidelity_x1000", "input_coverage_at_0_01", "far_recall_at_0_01",
)
OBJECT_FIELDS = (
    "token", "object_key", "taxonomy_id", "model_id", "category", "input_view", "strict_eligible",
    "raw_partial_sha256", "raw_partial_xyz_sha256", "gt_pcd_sha256", "prediction_xyz_sha256",
    "valid_input_count", "prediction_hit_count", "gt_hit_count", "far_gt_count", "far_recalled_gt_count",
    "prediction_zero_sum_count", "gt_zero_sum_count", *MEASURES,
)
DEFINITIONS = {
    "cd_l1_x1000": "1000 times the mean of mean prediction-to-GT and mean GT-to-prediction Euclidean nearest distances",
    "cd_pred_to_gt_x1000": "1000 times the directed mean Euclidean nearest distance from prediction to GT",
    "cd_gt_to_pred_x1000": "1000 times the directed mean Euclidean nearest distance from GT to prediction",
    "cd_l1_pointr_ignore_zero_sum_x1000": "Same CD with PoinTr compatibility filter for exact FP32 XYZ sums of zero in either cloud",
    "f_at_0_01_percent": "100 times the harmonic mean of the fractions with nearest Euclidean distance <0.01 in each direction",
    "input_fidelity_x1000": "1000 times the mean Euclidean nearest distance from original partial points to prediction",
    "far_recall_at_0_01": "GT hit fraction among points more than 0.03 from every original partial point; null if none",
    "sample_mean": "Equal weight for each object",
    "category_macro": "Equal weight for each nonempty category after object averaging within category",
    "pooled_point_f_at_0_01_percent": "Harmonic mean computed after pooling point hits and counts across all objects",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def source_files():
    root = Path(__file__).resolve().parents[1]
    names = ["pcn_experiment/data.py", "pcn_frontier/adapter.py", "pcn_frontier/evaluate.py"]
    return {name: sha256_file(root / name) for name in sorted(names)}


def harmonic(precision, recall):
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def symmetric_mean(forward, backward):
    return float((forward.mean() + backward.mean()) * 500.0)


def nearest(tree, query):
    return tree.query(query, k=1, eps=0, workers=1)[0]


def object_metrics(prediction, complete, partial):
    pred_tree = cKDTree(prediction)
    pred_to_gt = nearest(cKDTree(complete), prediction)
    gt_to_pred = nearest(pred_tree, complete)
    input_to_pred = nearest(pred_tree, partial)
    gt_to_input = nearest(cKDTree(partial), complete)
    pred_hit = int((pred_to_gt < F_RADIUS).sum())
    gt_hit = int((gt_to_pred < F_RADIUS).sum())
    far = gt_to_input > FAR_RADIUS
    far_count = int(far.sum())
    far_hits = int((far & (gt_to_pred < F_RADIUS)).sum())
    precision, recall = pred_hit / len(prediction), gt_hit / len(complete)
    cd = symmetric_mean(pred_to_gt, gt_to_pred)
    # PoinTr's bs=1 wrapper calls ignore_zeros using the sum rather than the norm.
    pred_nonzero = prediction.sum(axis=1, dtype=np.float32) != 0
    gt_nonzero = complete.sum(axis=1, dtype=np.float32) != 0
    filtered = cd
    if not (pred_nonzero.all() and gt_nonzero.all()):
        a, b = prediction[pred_nonzero], complete[gt_nonzero]
        filtered = symmetric_mean(nearest(cKDTree(b), a), nearest(cKDTree(a), b)) if len(a) and len(b) else None
    return {
        "valid_input_count": len(partial),
        "prediction_hit_count": pred_hit,
        "gt_hit_count": gt_hit,
        "far_gt_count": far_count,
        "far_recalled_gt_count": far_hits,
        "prediction_zero_sum_count": int((~pred_nonzero).sum()),
        "gt_zero_sum_count": int((~gt_nonzero).sum()),
        "cd_l1_x1000": cd,
        "cd_pred_to_gt_x1000": float(pred_to_gt.mean() * 1000.0),
        "cd_gt_to_pred_x1000": float(gt_to_pred.mean() * 1000.0),
        "cd_l1_pointr_ignore_zero_sum_x1000": filtered,
        "precision_at_0_01": precision,
        "recall_at_0_01": recall,
        "f_at_0_01_percent": 100.0 * harmonic(precision, recall),
        "input_fidelity_x1000": float(input_to_pred.mean() * 1000.0),
        "input_coverage_at_0_01": float((input_to_pred < F_RADIUS).mean()),
        "far_recall_at_0_01": far_hits / far_count if far_count else None,
    }


def averages(rows, measures):
    output = {}
    for field in measures:
        values = [row[field] for row in rows if row.get(field) is not None]
        output[field] = fmean(values) if values else None
    return output


def summarize(rows, measures=MEASURES):
    groups = {taxonomy: [row for row in rows if row["taxonomy_id"] == taxonomy] for taxonomy in CATEGORIES}
    if not all(groups.values()):
        raise ValueError("A full PCN report must contain all eight categories")
    categories = [
        {
            "taxonomy_id": taxonomy, "category": CATEGORIES[taxonomy], "objects": len(items),
            **averages(items, measures),
        }
        for taxonomy, items in groups.items()
    ]
    summary = {
        "objects": len(rows),
        "sample_mean": averages(rows, measures),
        "category_macro": averages(categories, measures),
    }
    if all("prediction_hit_count" in row and "gt_hit_count" in row for row in rows):
        denom = len(rows) * COMPLETE_POINTS
        p = sum(row["prediction_hit_count"] for row in rows) / denom
        r = sum(row["gt_hit_count"] for row in rows) / denom
        summary["pooled_point_f_at_0_01_percent"] = 100.0 * harmonic(p, r)
    return summary, categories


def score_cache(data_root, canonical_samples, excluded, cache, output, workers, *, lock_sha256=None):
    split = canonical_samples[0].split
    if split == "test" and lock_sha256 is None:
        raise ValueError("Test scoring requires authorization from the selection lock")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluation.lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return score_exclusive(data_root, canonical_samples, excluded, cache, output, workers, split, lock_sha256)


def score_exclusive(data_root, canonical_samples, excluded, cache, output, workers, split, lock_sha256):
    if (output / "evaluation.json").exists():
        raise FileExistsError(f"Completed evaluation already exists: {output}")
    if len(canonical_samples) != COUNTS[split][0]:
        raise ValueError("Formal evaluation requires the full official split")
    if not 1 <= workers <= 32:
        raise ValueError("Use between 1 and 32 CPU workers")
    producer_path = cache / PRODUCER
    producer_sha256 = sha256_file(producer_path)
    profile = read_json(producer_path)
    if profile.get("split_sha256") != SPLIT_SHA256 or profile.get("overlap_sha256") != OVERLAP_SHA256:
        raise ValueError(f"Invalid or missing cache lineage in {producer_path}")
    safe_count = sum(sample.cache_path(cache).is_file() for sample in canonical_samples)
    if safe_count != len(canonical_samples):
        raise ValueError(f"Cache has {safe_count}/{len(canonical_samples)} official {split} predictions: {cache}")
    evaluator_sources = source_files()
    start = time.monotonic()
    started_utc = utc_now()

    def process(sample):
        prediction = get_prediction(cache, sample)
        partial = load_partial(data_root, sample)
        complete = load_complete(data_root, sample)
        return {
            "token": sample.token,
            "object_key": sample.key,
            "taxonomy_id": sample.taxonomy,
            "model_id": sample.model,
            "category": CATEGORIES[sample.taxonomy],
            "input_view": sample.view,
            "strict_eligible": sample.key not in excluded,
            "raw_partial_sha256": sha256_file(sample.partial_path(data_root)),
            "raw_partial_xyz_sha256": array_sha256(partial.astype("<f4", copy=False)),
            "gt_pcd_sha256": sha256_file(sample.complete_path(data_root)),
            "prediction_xyz_sha256": array_sha256(prediction),
            **object_metrics(prediction, complete, partial),
        }

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(canonical_samples), workers * 4):
            rows.extend(pool.map(process, canonical_samples[offset:offset + workers * 4]))
    strict_rows = [row for row in rows if row["strict_eligible"]]
    if (len(rows), len(strict_rows)) != COUNTS[split]:
        raise ValueError(f"Unexpected official/strict {split} object counts")
    if sha256_file(producer_path) != producer_sha256:
        raise ValueError(f"Cache producer profile changed while evaluating {cache}")
    if source_files() != evaluator_sources:
        raise ValueError("Scoring source changed during evaluation")
    table = output / "per_object.csv"
    write_csv(table, rows, OBJECT_FIELDS)
    official, categories = summarize(rows)
    strict, strict_categories = summarize(strict_rows)
    fields = ("taxonomy_id", "category", "objects", *MEASURES)
    write_csv(output / "by_category.csv", categories, fields)
    write_csv(output / "by_category_strict.csv", strict_categories, fields)
    input_digest = hashlib.sha256()
    predicted_digest = hashlib.sha256()
    for row in rows:
        token = row["token"].encode() + b"\0"
        input_digest.update(token + bytes.fromhex(row["raw_partial_sha256"]) + bytes.fromhex(row["gt_pcd_sha256"]))
        predicted_digest.update(token + bytes.fromhex(row["prediction_xyz_sha256"]))
    result = {
        "schema": 1,
        "split": split,
        "input_view": 0,
        "data_root": str(data_root.resolve()),
        "split_sha256": SPLIT_SHA256,
        "overlap_sha256": OVERLAP_SHA256,
        "producer": profile,
        "producer_sha256": producer_sha256,
        "raw_inputs_gt_sha256": input_digest.hexdigest(),
        "predictions_sha256": predicted_digest.hexdigest(),
        "score_source_files": evaluator_sources,
        "per_object_sha256": sha256_file(table),
        "selection_lock_sha256": lock_sha256,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "elapsed_seconds": time.monotonic() - start,
        "backend": {"name": "scipy.cKDTree exact query in float64", "scipy": scipy.__version__, "numpy": np.__version__},
        "metrics": DEFINITIONS,
        "summary": official,
        "strict_summary": strict,
    }
    atomic_json(output / "evaluation.json", result, exclusive=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    splits = official_splits(args.split_file, args.overlap_evidence)
    result = score_cache(
        args.data_root, appearances(splits, "val"), splits.overlap_keys["val"], args.cache, args.output, args.workers,
    )
    print(json.dumps({key: result[key] for key in ("summary", "strict_summary")}, indent=2))


if __name__ == "__main__":
    main()
