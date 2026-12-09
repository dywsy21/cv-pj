"""Measure eight fixed-input completions for both models on the same PCN cases."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from functools import partial
import hashlib
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean, mean
from tempfile import NamedTemporaryFile

import numpy as np
import scipy
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/evidence/pcn-ambiguity"
CASES = ROOT / "artifacts/pcn-ambiguity-20261209/cases"
MODELS = ("hyper-pcn", "simba")
SEEDS = (17, 29, 43, 59, 71, 89, 101, 127)
F_RADIUS = 0.01
FAR_RADIUS = 0.03
COARSE_RADIUS = 0.02
LARGE_RADIUS = 0.05
INPUT_POINTS = 2048
COMPLETE_POINTS = 16384
IDENTITY = ("token", "taxonomy_id", "model_id", "category")
SELECTOR = ("hyper_f_pct", "simba_f_pct", "hyper_low", "simba_low", "hyper_rank", "simba_rank")
CLOUD_HASHES = ("raw_xyz_sha256", "input_xyz_sha256", "gt_xyz_sha256")
INPUT_METRICS = (
    "input_fidelity_x1000", "input_coverage_at_0_01",
    "sampled_input_fidelity_x1000", "sampled_input_coverage_at_0_01",
    "far_recall_at_0_01", "pred_far_from_input_fraction",
)
PAIR_METRICS = (
    "pair_cd_l1_x1000", "pair_f_at_0_01_percent", "pair_over_0_02_fraction", "pair_over_0_05_fraction",
    "pair_far_nn_x1000", "pair_far_over_0_02_fraction",
    "index_mean_distance_x1000", "index_max_distance_x1000", "index_exact_point_fraction",
)
QUALITY_METRICS = (
    "single_f_at_0_01_percent", "mean_f_at_0_01_percent", "best_f_at_0_01_percent",
    "best_f_cd_l1_x1000", "best_f_gain_vs_single_pp", "best_f_gain_vs_mean_pp", "f_span_pp",
    "single_cd_l1_x1000", "mean_cd_l1_x1000", "best_cd_l1_x1000", "best_cd_f_at_0_01_percent",
    "best_cd_gain_vs_single_x1000", "best_cd_gain_vs_mean_x1000", "cd_span_x1000",
    "draws_2_to_8_mean_f_at_0_01_percent", "draws_2_to_8_best_f_at_0_01_percent", "draws_2_to_8_best_f_gain_vs_mean_pp",
    "draws_2_to_8_mean_cd_l1_x1000", "draws_2_to_8_best_cd_l1_x1000", "draws_2_to_8_best_cd_gain_vs_mean_x1000",
)
DEFINITIONS = {
    "coordinates": "Scores use the supplied PCN XYZ coordinates and nearest-neighbor matching.",
    "nearest": "d(x,B) = min_{y in B} ||x-y||_2 via exact scipy cKDTree (k=1, eps=0).",
    "cd_l1_x1000": "500 × (mean_{x in prediction} d(x,GT) + mean_{x in GT} d(x,prediction)).",
    "f_at_0_01_percent": "100 × 2pr/(p+r), where p and r are the fractions with d < 0.01 in each direction. Zero when p+r=0.",
    "input_fidelity_x1000": "1000 × mean_{x in partial_raw.npy} d(x,prediction).",
    "input_coverage_at_0_01": "Fraction of points in partial_raw.npy with d(x,prediction) < 0.01.",
    "sampled_input_*": "The corresponding raw input metrics using the valid prefix of input.npy as the query (first min(raw input count, 2048) points, excluding padding).",
    "far_recall_at_0_01": "Fraction of GT points with d(x,prediction) < 0.01 among GT points with d(x,partial_raw.npy) > 0.03.",
    "pred_far_from_input_fraction": "Fraction of predicted points with d(x,partial_raw.npy) > 0.03.",
    "pair_cd_l1_x1000": "Same symmetric CD as for GT scoring, with the two draws as the query and reference clouds.",
    "pair_f_at_0_01_percent": "Same symmetric F score as for GT scoring, applied to the two draws.",
    "pair_over_0_02_fraction": "Mean of the fractions with d(x,other draw) > 0.02 in the two directions.",
    "pair_over_0_05_fraction": "Mean of the fractions with d(x,other draw) > 0.05 in the two directions.",
    "pair_far_nn_x1000": "1000 × mean d(x,other draw) pooled over source points with d(x,partial_raw.npy) > 0.03 across both directions. All points of the other draw can match.",
    "pair_far_over_0_02_fraction": "Fraction with d(x,other draw) > 0.02 among the same pooled far points. All points of the other draw can match.",
    "bitwise_equal": "1 if the full little-endian FP32 coordinate arrays have equal SHA-256 hashes in original row order.",
    "exact_coordinate_set_equal": "1 if hashes match after sorting and deduplicating exact XYZ triples and mapping negative zero to positive zero.",
    "index_*": "Rows are matched by array position. Exact point equality requires three equal numeric coordinates. Distances are Euclidean XYZ differences.",
    "single_*": "Scores of the first draw (seed 17).",
    "mean_*": "Mean of eight per-draw scores or of all 28 unordered within-object, within-model pair scores, according to the source metric.",
    "best_f_* / best_cd_*": "The GT oracle selects maximum F or minimum CD separately. The earliest listed seed breaks ties. Each selection keeps both scores from the chosen seed.",
    "*_gain_vs_*": "Oracle improvement over the indicated baseline (oracle minus baseline for F, baseline minus oracle for CD).",
    "*_span_*": "Largest minus smallest score of eight draws for one object and model.",
    "draws_2_to_8_*": "Mean and GT oracle computed among the seven draws after the first, which participated in the low-F selection. The comparisons still concern the selected cohort.",
    "empty_far_region": "Undefined far metrics are blank in CSV and null in JSON, and are omitted from the associated means.",
    "population_summary": "Average over objects with equal weight. Distributions describe object means or oracle improvements. Paired differences use Simba minus Hyper-PCN for the same fixed input.",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def flag(value):
    flags = {"0": 0, "false": 0, "1": 1, "true": 1}
    if value.lower() not in flags:
        raise ValueError(f"Unexpected low-F flag {value!r}")
    return flags[value.lower()]


def load_selection(path, control=False):
    rows = read_csv(path)
    if not rows or set(IDENTITY + SELECTOR) - rows[0].keys():
        raise ValueError(f"Expected nonempty low-F case table with fields {IDENTITY + SELECTOR}: {path}")
    seen = set()
    for row in rows:
        row["hyper_low"] = flag(row["hyper_low"])
        row["simba_low"] = flag(row["simba_low"])
        case = (row["taxonomy_id"], row["model_id"])
        if case in seen:
            raise ValueError(f"Repeated taxonomy/model ID {case!r} in {path}")
        in_low_union = bool(row["hyper_low"] or row["simba_low"])
        if in_low_union == control:
            raise ValueError(f"Expected {'neither model to be' if control else 'at least one model to be'} selected as low-F for {row['token']}")
        seen.add(case)
    if len({row["token"] for row in rows}) != len(rows):
        raise ValueError(f"Repeated token in {path}")
    return rows


def case_path(root, row):
    taxonomy, model = row["taxonomy_id"], row["model_id"]
    if any(not name or Path(name).name != name or name in (".", "..") for name in (taxonomy, model)):
        raise ValueError(f"Invalid taxonomy/model ID for {row['token']}")
    return root / taxonomy / model


def load_points(path, shape=None):
    array = np.load(path, allow_pickle=False)
    if shape is None:
        valid_shape = array.ndim == 2 and len(array) > 0 and array.shape[1] == 3
    else:
        valid_shape = array.shape == shape
    if not valid_shape or array.dtype.kind != "f" or not np.isfinite(array).all():
        raise ValueError(f"Expected finite floating point XYZ array of shape {shape or '(N, 3)'} in {path}, found {array.shape} {array.dtype}")
    return array


def nearest(tree, points):
    return tree.query(points, k=1, eps=0, workers=1)[0]


def cd_x1000(forward, backward):
    return float(500 * (forward.mean() + backward.mean()))


def f_percent(precision, recall):
    total = precision + recall
    return 100.0 * (2.0 * precision * recall / total) if total else 0.0


def mean_present(values):
    valid = [value for value in values if value is not None]
    return fmean(valid) if valid else None


def xyz_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


def exact_set(points):
    unique = np.unique(points, axis=0)
    unique[unique == 0] = 0
    return xyz_sha256(unique), len(unique)


def draw_quality(points, tree, gt, gt_tree, raw, sampled, far_gt, far_pred):
    pred_to_gt = nearest(gt_tree, points)
    gt_to_pred = nearest(tree, gt)
    input_to_pred = nearest(tree, raw)
    sampled_to_pred = nearest(tree, sampled)
    precision = float((pred_to_gt < F_RADIUS).mean())
    recall = float((gt_to_pred < F_RADIUS).mean())
    return {
        "cd_l1_x1000": cd_x1000(pred_to_gt, gt_to_pred),
        "f_at_0_01_percent": f_percent(precision, recall),
        "precision_at_0_01": precision,
        "recall_at_0_01": recall,
        "input_fidelity_x1000": float(1000 * input_to_pred.mean()),
        "input_coverage_at_0_01": float((input_to_pred < F_RADIUS).mean()),
        "sampled_input_fidelity_x1000": float(1000 * sampled_to_pred.mean()),
        "sampled_input_coverage_at_0_01": float((sampled_to_pred < F_RADIUS).mean()),
        "far_recall_at_0_01": float((gt_to_pred[far_gt] < F_RADIUS).mean()) if far_gt.any() else None,
        "pred_far_from_input_fraction": float(far_pred.mean()),
    }


def pair_quality(first, second):
    first_points, first_tree, first_far = first
    second_points, second_tree, second_far = second
    if first is second:
        # Avoid searching point clouds already known to be byte-identical.
        forward = backward = index_distances = np.zeros(len(first_points))
    else:
        forward = nearest(second_tree, first_points)
        backward = nearest(first_tree, second_points)
        index_distances = np.linalg.norm(first_points.astype(np.float64) - second_points, axis=1)
    far = np.concatenate((forward[first_far], backward[second_far]))
    return {
        "pair_cd_l1_x1000": cd_x1000(forward, backward),
        "pair_f_at_0_01_percent": f_percent(float((forward < F_RADIUS).mean()), float((backward < F_RADIUS).mean())),
        "pair_over_0_02_fraction": float(0.5 * ((forward > COARSE_RADIUS).mean() + (backward > COARSE_RADIUS).mean())),
        "pair_over_0_05_fraction": float(0.5 * ((forward > LARGE_RADIUS).mean() + (backward > LARGE_RADIUS).mean())),
        "pair_far_nn_x1000": float(1000 * far.mean()) if len(far) else None,
        "pair_far_over_0_02_fraction": float((far > COARSE_RADIUS).mean()) if len(far) else None,
        "index_mean_distance_x1000": float(1000 * index_distances.mean()),
        "index_max_distance_x1000": float(1000 * index_distances.max()),
        "index_exact_point_fraction": float((index_distances == 0).mean()),
    }


def object_scores(draws, pairs):
    f_scores = [row["f_at_0_01_percent"] for row in draws]
    cd_scores = [row["cd_l1_x1000"] for row in draws]
    best_f = max(draws, key=lambda row: row["f_at_0_01_percent"])
    best_cd = min(draws, key=lambda row: row["cd_l1_x1000"])
    f_mean, cd_mean = fmean(f_scores), fmean(cd_scores)
    later_mean_f, later_mean_cd = mean(f_scores[1:]), mean(cd_scores[1:])
    later_best_f = max(draws[1:], key=lambda row: row["f_at_0_01_percent"])
    later_best_cd = min(draws[1:], key=lambda row: row["cd_l1_x1000"])
    largest_pair = max(pairs, key=lambda row: (row["pair_over_0_02_fraction"], row["pair_cd_l1_x1000"]))
    return {
        "single_seed": draws[0]["noise_seed"],
        "single_f_at_0_01_percent": f_scores[0],
        "mean_f_at_0_01_percent": f_mean,
        "best_f_at_0_01_percent": max(f_scores),
        "best_f_seed": best_f["noise_seed"],
        "best_f_cd_l1_x1000": best_f["cd_l1_x1000"],
        "best_f_gain_vs_single_pp": max(f_scores) - f_scores[0],
        "best_f_gain_vs_mean_pp": max(f_scores) - f_mean,
        "f_span_pp": max(f_scores) - min(f_scores),
        "single_cd_l1_x1000": cd_scores[0],
        "mean_cd_l1_x1000": cd_mean,
        "best_cd_l1_x1000": min(cd_scores),
        "best_cd_seed": best_cd["noise_seed"],
        "best_cd_f_at_0_01_percent": best_cd["f_at_0_01_percent"],
        "best_cd_gain_vs_single_x1000": cd_scores[0] - min(cd_scores),
        "best_cd_gain_vs_mean_x1000": cd_mean - min(cd_scores),
        "cd_span_x1000": max(cd_scores) - min(cd_scores),
        "draws_2_to_8_mean_f_at_0_01_percent": later_mean_f,
        "draws_2_to_8_best_f_at_0_01_percent": later_best_f["f_at_0_01_percent"],
        "draws_2_to_8_best_f_gain_vs_mean_pp": later_best_f["f_at_0_01_percent"] - later_mean_f,
        "draws_2_to_8_mean_cd_l1_x1000": later_mean_cd,
        "draws_2_to_8_best_cd_l1_x1000": later_best_cd["cd_l1_x1000"],
        "draws_2_to_8_best_cd_gain_vs_mean_x1000": later_mean_cd - later_best_cd["cd_l1_x1000"],
        **{f"mean_{key}": mean_present(row[key] for row in draws) for key in INPUT_METRICS},
        **{f"mean_{key}": mean_present(row[key] for row in pairs) for key in PAIR_METRICS},
        "max_pair_over_0_02_fraction": largest_pair["pair_over_0_02_fraction"],
        "max_pair_over_0_02_seed_a": largest_pair["noise_seed_a"],
        "max_pair_over_0_02_seed_b": largest_pair["noise_seed_b"],
        "unique_ordered_bitwise_draws": len({row["ordered_xyz_sha256"] for row in draws}),
        "unique_exact_coordinate_sets": len({row["exact_coordinate_set_sha256"] for row in draws}),
        "bitwise_equal_pair_count": sum(row["bitwise_equal"] for row in pairs),
        "exact_coordinate_set_equal_pair_count": sum(row["exact_coordinate_set_equal"] for row in pairs),
    }


def score_model(identity, model, case_dir, gt, gt_tree, raw, raw_tree, sampled, far_gt):
    path = case_dir / f"{model}.npy"
    clouds = load_points(path, (len(SEEDS), COMPLETE_POINTS, 3))
    if clouds.dtype.itemsize != 4:
        raise ValueError(f"Expected FP32 predictions in {path}, found {clouds.dtype}")
    identity = {**identity, "model": model}
    geometry = {}
    quality = {}
    draws = []
    for seed, points in zip(SEEDS, clouds, strict=True):
        ordered_hash = xyz_sha256(points)
        if ordered_hash not in geometry:
            tree = cKDTree(points)
            far_pred = nearest(raw_tree, points) > FAR_RADIUS
            coordinate_hash, point_count = exact_set(points)
            geometry[ordered_hash] = (points, tree, far_pred)
            quality[ordered_hash] = {
                "exact_coordinate_set_sha256": coordinate_hash,
                "unique_xyz_points": point_count,
                **draw_quality(points, tree, gt, gt_tree, raw, sampled, far_gt, far_pred),
            }
        draws.append({**identity, "noise_seed": seed, "ordered_xyz_sha256": ordered_hash, **quality[ordered_hash]})

    cached_pairs = {}
    pairs = []
    for first, second in combinations(draws, 2):
        first_key, second_key = first["ordered_xyz_sha256"], second["ordered_xyz_sha256"]
        pair_key = tuple(sorted((first_key, second_key)))
        if pair_key not in cached_pairs:
            cached_pairs[pair_key] = pair_quality(geometry[pair_key[0]], geometry[pair_key[1]])
        pairs.append({
            **identity, "noise_seed_a": first["noise_seed"], "noise_seed_b": second["noise_seed"],
            "bitwise_equal": int(first_key == second_key),
            "exact_coordinate_set_equal": int(first["exact_coordinate_set_sha256"] == second["exact_coordinate_set_sha256"]),
            **cached_pairs[pair_key],
        })
    obj = {
        **identity, "raw_input_points": len(raw), "sampled_input_points": len(sampled),
        "far_gt_points": int(far_gt.sum()), **object_scores(draws, pairs),
    }
    return draws, pairs, obj


def score_case(case, cases_root):
    directory = case_path(cases_root, case)
    raw = load_points(directory / "partial_raw.npy")
    sampled = load_points(directory / "input.npy", (INPUT_POINTS, 3))
    gt = load_points(directory / "gt.npy", (COMPLETE_POINTS, 3))
    for field, cloud in zip(CLOUD_HASHES, (raw, sampled, gt), strict=True):
        if case.get(field) and xyz_sha256(cloud) != case[field]:
            raise ValueError(f"{field} does not match the selection manifest for {case['token']}")
    sampled = sampled[:min(len(raw), INPUT_POINTS)]
    gt_tree, raw_tree = cKDTree(gt), cKDTree(raw)
    far_gt = nearest(raw_tree, gt) > FAR_RADIUS
    identity = {key: case[key] for key in IDENTITY + SELECTOR}
    results = []
    for model, prefix in zip(MODELS, ("hyper", "simba"), strict=True):
        draws, pairs, obj = score_model(identity, model, directory, gt, gt_tree, raw, raw_tree, sampled, far_gt)
        reference_cd = case.get(f"{prefix}_cd_x1000")
        obj["first_draw_f_minus_selection_pp"] = obj["single_f_at_0_01_percent"] - float(case[f"{prefix}_f_pct"])
        obj["first_draw_cd_minus_selection_x1000"] = obj["single_cd_l1_x1000"] - float(reference_cd) if reference_cd else None
        results.append((draws, pairs, obj))
    return results


def distribution(values):
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    q = np.quantile(valid, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]).tolist()
    return {"objects": len(valid), "mean": fmean(valid), **dict(zip(("min", "p25", "median", "p75", "p90", "max"), q, strict=True))}


def model_summary(rows):
    return {
        "objects": len(rows),
        "all_eight_bitwise_equal_objects": sum(row["unique_ordered_bitwise_draws"] == 1 for row in rows),
        "all_eight_exact_coordinate_sets_equal_objects": sum(row["unique_exact_coordinate_sets"] == 1 for row in rows),
        "unique_ordered_bitwise_draws_histogram": dict(sorted(Counter(row["unique_ordered_bitwise_draws"] for row in rows).items())),
        "unique_exact_coordinate_sets_histogram": dict(sorted(Counter(row["unique_exact_coordinate_sets"] for row in rows).items())),
        "bitwise_equal_pairs": sum(row["bitwise_equal_pair_count"] for row in rows),
        "exact_coordinate_set_equal_pairs": sum(row["exact_coordinate_set_equal_pair_count"] for row in rows),
        "object_distributions": {
            key: distribution(row[key] for row in rows)
            for key in (*QUALITY_METRICS, *(f"mean_{metric}" for metric in INPUT_METRICS + PAIR_METRICS))
        },
    }


def summarize(cases, draws, pairs, objects, selection_path, control):
    by_model = {model: [row for row in objects if row["model"] == model] for model in MODELS}
    matched = list(zip(*(by_model[model] for model in MODELS), strict=True))
    if any(hyper["token"] != simba["token"] for hyper, simba in matched):
        raise ValueError("Object identity differs across model tables")
    comparison_fields = (
        "mean_f_at_0_01_percent", "mean_cd_l1_x1000", "best_f_gain_vs_mean_pp", "best_cd_gain_vs_mean_x1000",
        "mean_input_fidelity_x1000", "mean_input_coverage_at_0_01", "mean_far_recall_at_0_01",
        "mean_pair_cd_l1_x1000", "mean_pair_f_at_0_01_percent", "mean_pair_over_0_02_fraction",
        "mean_pair_over_0_05_fraction", "mean_pair_far_over_0_02_fraction",
    )
    return {
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "noise_seeds_in_array_order": SEEDS,
        "pairs_per_object_per_model": len(SEEDS) * (len(SEEDS) - 1) // 2,
        "definitions": DEFINITIONS,
        "cohort": {
            "kind": "control" if control else "low_f_union",
            "objects": len(cases), "per_seed_rows": len(draws), "pair_rows": len(pairs), "per_object_rows": len(objects),
            "hyper_only_low": sum(row["hyper_low"] and not row["simba_low"] for row in cases),
            "simba_only_low": sum(row["simba_low"] and not row["hyper_low"] for row in cases),
            "both_low": sum(row["hyper_low"] and row["simba_low"] for row in cases),
            "objects_by_category": dict(sorted(Counter(row["category"] for row in cases).items())),
        },
        "selection_identity_audit": {
            "coordinate_hashes_checked": {field: sum(bool(row.get(field)) for row in cases) for field in CLOUD_HASHES},
            "first_draw_absolute_score_differences": {
                model: {
                    key: distribution(abs(row[key]) for row in rows if row[key] is not None)
                    for key in ("first_draw_f_minus_selection_pp", "first_draw_cd_minus_selection_x1000")
                }
                for model, rows in by_model.items()
            },
        },
        "models": {model: model_summary(rows) for model, rows in by_model.items()},
        "paired_simba_minus_hyper": {
            key: distribution(simba[key] - hyper[key] for hyper, simba in matched if hyper[key] is not None and simba[key] is not None)
            for key in comparison_fields
        },
    }


@contextmanager
def atomic_writer(output):
    pending = None
    try:
        with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", mode="w", newline="", encoding="utf-8", delete=False) as stream:
            pending = Path(stream.name)
            yield stream
        pending.replace(output)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def write_table(output, rows):
    with atomic_writer(output) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CASES, help="Directory with <taxonomy>/<model_id> case arrays")
    parser.add_argument("--selection", type=Path, default=EVIDENCE / "low-f-score.csv")
    parser.add_argument("--control", action="store_true", help="Expect a control selection with both low-F flags zero for every case")
    parser.add_argument("--output", type=Path, help="Defaults to the evidence directory, or its draw-control subdirectory in control mode")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be between 1 and 16")

    cases = load_selection(args.selection, control=args.control)
    draws, pairs, objects = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        score = partial(score_case, cases_root=args.cases)
        for count, results in enumerate(pool.map(score, cases), 1):
            for object_draws, object_pairs, obj in results:
                draws.extend(object_draws)
                pairs.extend(object_pairs)
                objects.append(obj)
            if count % 10 == 0 or count == len(cases):
                print(f"Scored {count}/{len(cases)} paired cases", flush=True)

    summary = summarize(cases, draws, pairs, objects, args.selection, args.control)
    output = args.output or (EVIDENCE / "draw-control" if args.control else EVIDENCE)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "draw-per-seed.csv", draws)
    write_table(output / "draw-pairs.csv", pairs)
    write_table(output / "draw-per-object.csv", objects)
    with atomic_writer(output / "draw-summary.json") as stream:
        stream.write(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
