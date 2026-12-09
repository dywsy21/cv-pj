"""Measure observed surface support in the official PCN test split on CPU.

Run the measure subcommand with the repository on PYTHONPATH. The summarize
subcommand needs only the measurements and, optionally, the paired score CSV.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


VIEW = "00"
RADII = {"r01": 0.01, "r02": 0.02, "r03": 0.03}
MISSING_RADIUS = "r02"
GRAPH_NEIGHBORS = 8
GRAPH_EDGE_LIMIT = 0.020
SHORT_EDGE_LIMIT = 0.0125
LOCAL_POINTS = 16
CONTROL_REPEATS = 4
CONTROL_SEED = 20261209
ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs" / "evidence" / "pcn-ambiguity"
PER_OBJECT_FILE = "visibility-per-object.csv"
PROTOCOL_FILE = "visibility-protocol.json"
MODELS = {"hyper": "Hyper-PCN", "simba": "Simba"}
INPUT_FIELDS = ("category", "view", "raw_points", "raw_xyz_sha256", "gt_xyz_sha256")
ID_FIELDS = {"taxonomy_id", "model_id", "strict_eligible", *INPUT_FIELDS} - {"raw_points"}
GROUP_METRICS = (
    "raw_points", "raw_nn_median", "raw_to_gt_median", "raw_global_pca_planarity",
    "raw_local_pca_planarity_median", "raw_support_r01", "raw_support_r02",
    "raw_support_r03", "uniform_support_r02", "raw_support_deficit_r02",
    "raw_largest_missing_r02", "uniform_largest_missing_r02",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def planarity(points):
    """PCA planarity (lambda_middle - lambda_smallest) / lambda_largest."""
    centered = points - points.mean(axis=-2, keepdims=True)
    eigen = np.linalg.eigvalsh(centered.swapaxes(-2, -1) @ centered)
    largest = eigen[..., 2]
    return np.divide(
        eigen[..., 1] - eigen[..., 0],
        largest,
        out=np.zeros_like(largest),
        where=largest > 0,
    )


def graph_edges(gt, tree):
    distances, target = tree.query(gt, k=GRAPH_NEIGHBORS + 1)
    source = np.broadcast_to(np.arange(len(gt))[:, None], target.shape)
    other = target != source
    nearest = other & (np.cumsum(other, axis=1) <= GRAPH_NEIGHBORS)
    limits = (GRAPH_EDGE_LIMIT, SHORT_EDGE_LIMIT)
    edges = {}
    for limit in limits:
        keep = nearest & (distances <= limit)
        edges[limit] = source[keep], target[keep]
    return edges


def largest_missing_patch(distance, edges, gt, radius):
    missing = distance >= radius
    if not missing.any():
        return 0.0, 0.0, 0.0
    source, target = edges
    keep = missing[source] & missing[target]
    graph = csr_matrix(
        (np.ones(np.count_nonzero(keep), dtype=bool), (source[keep], target[keep])),
        shape=(len(gt), len(gt)),
    )
    _, labels = connected_components(graph, directed=False)
    largest_label = np.argmax(np.bincount(labels[missing]))
    largest = missing & (labels == largest_label)
    mass = np.count_nonzero(largest)
    span = np.linalg.norm(np.ptp(gt[largest], axis=0)) / np.linalg.norm(np.ptp(gt, axis=0))
    return mass / len(gt), mass / np.count_nonzero(missing), float(span)


def support(distance):
    return {key: float(np.mean(distance < radius)) for key, radius in RADII.items()}


def uniform_reference(gt, unique_gt_indices, sample_size, rng):
    """Sample GT without replacement and omit self-matches at sampled sites."""
    picked = rng.choice(unique_gt_indices, size=sample_size, replace=False)
    tree = cKDTree(gt[picked])
    distance, _ = tree.query(gt)
    coincident = distance == 0
    # Use the nearest other sampled coordinate at each coincident GT site.
    distance[coincident] = tree.query(gt[coincident], k=[2])[0][:, 0]
    return distance


def measure_object(task):
    from pcn_experiment.data import COMPLETE_POINTS, cloud_path, read_cloud
    from pcn_frontier.adapter import array_sha256

    data_root, taxonomy, model, category, strict_eligible = task
    raw = read_cloud(cloud_path(data_root / "test" / "partial" / taxonomy / model / VIEW))
    gt = read_cloud(cloud_path(data_root / "test" / "complete" / taxonomy / model))
    raw_sha256, gt_sha256 = array_sha256(raw), array_sha256(gt)
    unique_raw = np.unique(raw, axis=0).astype(np.float64)
    gt = gt.astype(np.float64)
    _, unique_gt_indices = np.unique(gt, axis=0, return_index=True)
    if len(gt) != COMPLETE_POINTS or not LOCAL_POINTS <= len(unique_raw) <= len(unique_gt_indices):
        raise ValueError(f"Unexpected point counts for {taxonomy}/{model}")
    if not np.ptp(gt, axis=0).any():
        raise ValueError(f"Degenerate GT for {taxonomy}/{model}")

    raw_tree = cKDTree(unique_raw)
    gt_tree = cKDTree(gt)
    raw_nn, neighbors = raw_tree.query(unique_raw, k=LOCAL_POINTS)
    gt_to_raw, _ = raw_tree.query(gt)
    raw_to_gt, _ = gt_tree.query(unique_raw)
    observed_support = support(gt_to_raw)
    edges = graph_edges(gt, gt_tree)
    radius = RADII[MISSING_RADIUS]
    largest, share, span = largest_missing_patch(gt_to_raw, edges[GRAPH_EDGE_LIMIT], gt, radius)
    short_largest = largest_missing_patch(gt_to_raw, edges[SHORT_EDGE_LIMIT], gt, radius)[0]
    largest_r03 = largest_missing_patch(gt_to_raw, edges[GRAPH_EDGE_LIMIT], gt, RADII["r03"])[0]
    full_graph_largest = largest_missing_patch(gt_to_raw, edges[GRAPH_EDGE_LIMIT], gt, 0.0)[0]

    key = f"{taxonomy}/{model}"
    object_seed = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
    rng = np.random.default_rng(np.random.SeedSequence([CONTROL_SEED, object_seed]))
    control_support = {key: [] for key in RADII}
    control_largest = []
    for _ in range(CONTROL_REPEATS):
        control_distance = uniform_reference(gt, unique_gt_indices, len(unique_raw), rng)
        for key, value in support(control_distance).items():
            control_support[key].append(value)
        size = largest_missing_patch(control_distance, edges[GRAPH_EDGE_LIMIT], gt, radius)[0]
        control_largest.append(size)

    return {
        "taxonomy_id": taxonomy,
        "model_id": model,
        "category": category,
        "strict_eligible": strict_eligible,
        "view": int(VIEW),
        "raw_xyz_sha256": raw_sha256,
        "gt_xyz_sha256": gt_sha256,
        "raw_points": len(raw),
        "raw_unique_points": len(unique_raw),
        "gt_unique_points": len(unique_gt_indices),
        "raw_nn_median": float(np.median(raw_nn[:, 1])),
        "raw_nn_p90": float(np.quantile(raw_nn[:, 1], 0.90)),
        "raw_to_gt_median": float(np.median(raw_to_gt)),
        "gt_to_raw_median": float(np.median(gt_to_raw)),
        "gt_to_raw_p90": float(np.quantile(gt_to_raw, 0.90)),
        "raw_global_pca_planarity": float(planarity(unique_raw)),
        "raw_local_pca_planarity_median": float(np.median(planarity(unique_raw[neighbors]))),
        **{f"raw_support_{key}": value for key, value in observed_support.items()},
        **{f"uniform_support_{key}": float(np.mean(values)) for key, values in control_support.items()},
        "raw_largest_missing_r02": largest,
        "raw_largest_share_of_missing_r02": share,
        "raw_largest_missing_span_r02": span,
        "raw_largest_missing_r02_short_edges": short_largest,
        "raw_largest_missing_r03": largest_r03,
        "uniform_largest_missing_r02": float(np.mean(control_largest)),
        "gt_graph_largest_component": full_graph_largest,
    }


def collect_measurements(tasks, workers):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(measure_object, tasks, chunksize=4):
            rows.append(row)
            if len(rows) % 150 == 0:
                print(f"Measured {len(rows)} of {len(tasks)} objects", flush=True)
    return rows


def measure(args):
    from pcn_experiment import data
    from pcn_frontier.adapter import ARCHIVE_SHA256

    splits = data.PCNSplits(args.manifest, args.exclusions)
    root = data.find_data_root(args.data)
    tasks = [
        (
            root, item.taxonomy, item.model, data.CATEGORIES[item.taxonomy],
            item.key not in splits.overlap_keys["test"],
        )
        for item in splits.records["test"]
    ]
    if set(Counter(task[3] for task in tasks).values()) != {150}:
        raise ValueError("Expected 150 official test objects per category")
    rows = collect_measurements(tasks, args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / PER_OBJECT_FILE
    write_csv(path, rows)
    write_json(args.output_dir / PROTOCOL_FILE, {
        "split": "test",
        "view": VIEW,
        "objects": len(tasks),
        "strict_eligible": sum(row["strict_eligible"] for row in rows),
        "source_data_root": str(root),
        "canonical_archive_sha256": ARCHIVE_SHA256,
        "manifest_sha256": splits.sha256,
        "exclusions_sha256": splits.overlap_evidence_sha256,
        "native_reader_sha256": sha256(Path(data.__file__)),
        "per_object_sha256": sha256(path),
        "xyz_digest_definition": "SHA-256 of the native reader output bytes in contiguous float32 XYZ order.",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "complete_points": data.COMPLETE_POINTS,
        "support_radii": RADII,
        "support_definition": "Fraction of all GT vertices with Euclidean distance to a raw point strictly below r, in dataset coordinates.",
        "raw_spacing_definition": "Nearest-neighbor Euclidean spacing between unique raw coordinates, excluding self.",
        "pca_planarity_definition": "With descending covariance eigenvalues, (lambda_2 - lambda_3) / lambda_1. The global score uses all unique raw points. The local score is the median across each raw point and its 15 nearest unique raw neighbors.",
        "missing_threshold": RADII[MISSING_RADIUS],
        "graph_definition": "GT vertices linked by symmetrized 8-nearest-neighbor edges of length at most 0.020 PCN units. The sensitivity graph uses the same neighbors and a 0.0125 edge cap.",
        "graph_neighbors": GRAPH_NEIGHBORS,
        "graph_edge_limit": GRAPH_EDGE_LIMIT,
        "graph_short_edge_limit": SHORT_EDGE_LIMIT,
        "missing_patch_definition": "Largest connected component of GT vertices with distance at least r to a raw sample. The main size is a fraction of all GT vertices. The share uses only unsupported GT vertices as denominator. Span is the ratio of the component and full GT bounding-box diagonals.",
        "uniform_control_definition": "Mean over independent samples of the same number of unique coordinates, drawn uniformly without replacement from each object's complete GT. At a query GT coordinate contained in the sampled subset, measure to the next closest selected coordinate. This excludes exact self-matches in the control.",
        "interpretation": [
            "Nearest-neighbor support depends on sample density, surface alignment and the chosen radius.",
            "The Euclidean graph can connect nearby sheets and split sparsely sampled patches.",
            "GT support and graph components encode proximity and connectivity. Part identity and camera visibility require additional labels or measurements.",
        ],
        "uniform_control_repeats": CONTROL_REPEATS,
        "uniform_control_seed": CONTROL_SEED,
    })


def object_key(row):
    return row["taxonomy_id"], row["model_id"]


def attach_scores(measurements, path):
    scores = read_csv(path)
    by_key = {object_key(row): row for row in scores}
    if len(scores) != len(by_key) or by_key.keys() != {object_key(row) for row in measurements}:
        raise ValueError("Scores and measurements must have the same unique test object keys")
    if len({row["token"] for row in scores}) != len(scores):
        raise ValueError("Score tokens must be unique")
    for prefix in MODELS:
        field = f"{prefix}_f_pct"
        flags = f"{prefix}_low"
        ordered = sorted(scores, key=lambda row: (float(row[field]), row["token"]))
        for rank, row in enumerate(ordered, start=1):
            if not 0.0 <= float(row[field]) <= 100.0:
                raise ValueError(f"Invalid F score for {row['token']}")
            if int(row[flags]) != int(rank <= 60) or int(row[f"{prefix}_rank"]) != rank:
                raise ValueError(f"Bottom-60 selection differs for {row['token']}")
    for row in measurements:
        score = by_key[object_key(row)]
        if any(score[field] != row[field] for field in INPUT_FIELDS):
            raise ValueError(f"View, coordinates, or category differ for {object_key(row)}")
        if bool(int(score["strict_eligible"])) != (row["strict_eligible"] == "True"):
            raise ValueError(f"Strict eligibility differs for {object_key(row)}")
        for prefix in MODELS:
            for suffix in ("f_pct", "low"):
                field = f"{prefix}_{suffix}"
                row[field] = score[field]


def describe(values):
    q = np.quantile(values, (0, 0.10, 0.25, 0.50, 0.75, 0.90, 1))
    return {
        "mean": float(values.mean()),
        **dict(zip(("min", "p10", "p25", "median", "p75", "p90", "max"), map(float, q))),
    }


def center_by_category(values, categories):
    centered = np.empty_like(values, dtype=np.float64)
    for category in np.unique(categories):
        selected = categories == category
        centered[selected] = values[selected] - values[selected].mean()
    return centered


def pearson(left, right):
    left = left - left.mean()
    right = right - right.mean()
    scale = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / scale) if scale else None


def residualize(values, controls):
    coefficients, _, _, _ = np.linalg.lstsq(controls, values, rcond=None)
    return values - controls @ coefficients


def correlations(columns, categories, keep):
    categories = categories[keep]
    uniform = center_by_category(columns["uniform_support_r02"][keep], categories)
    count = center_by_category(np.log(columns["raw_unique_points"][keep]), categories)
    controls = np.column_stack((uniform, count))
    result = {}
    for prefix in MODELS:
        f = columns[f"{prefix}_f_pct"][keep]
        centered_f = center_by_category(f, categories)
        result[MODELS[prefix]] = {}
        for metric in GROUP_METRICS:
            x = columns[metric][keep]
            centered_x = center_by_category(x, categories)
            metrics = {
                "pearson": pearson(x, f),
                "category_centered_pearson": pearson(centered_x, centered_f),
            }
            if metric in ("raw_support_r02", "raw_largest_missing_r02"):
                remaining = residualize(np.column_stack((centered_x, centered_f)), controls)
                metrics["partial_pearson_with_uniform_support_and_point_count"] = pearson(
                    remaining[:, 0], remaining[:, 1]
                )
            result[MODELS[prefix]][metric] = metrics
    return result


def cohort_summary(columns, categories, keep, suspect_alignment):
    hyper = columns["hyper_low"] == 1
    simba = columns["simba_low"] == 1
    groups = {
        "all": keep,
        "hyper_low": keep & hyper,
        "simba_low": keep & simba,
        "both_low": keep & hyper & simba,
        "either_low": keep & (hyper | simba),
    }
    centered = {
        field: center_by_category(columns[field][keep], categories[keep])
        for field in GROUP_METRICS
    }
    summaries = {}
    for name, selected in groups.items():
        if not selected.any():
            continue
        values = {}
        for field in (*GROUP_METRICS, *(f"{prefix}_f_pct" for prefix in MODELS)):
            original = columns[field][selected]
            values[field] = {"mean": float(original.mean()), "median": float(np.median(original))}
            if field in centered:
                values[field]["mean_difference_from_category_baseline"] = float(
                    centered[field][selected[keep]].mean()
                )
        summaries[name] = {
            "objects": int(selected.sum()),
            "by_category": dict(sorted(Counter(categories[selected]).items())),
            "raw_to_gt_median_ge_0_02": int(np.count_nonzero(selected & suspect_alignment)),
            "metrics": values,
        }
    return summaries


def category_table(columns, categories, strict, scores):
    rows = []
    for category in np.unique(categories):
        selected = categories == category
        row = {
            "category": str(category),
            "objects": int(selected.sum()),
            "strict_objects": int(np.count_nonzero(selected & strict)),
            **{f"{field}_median": float(np.median(columns[field][selected])) for field in GROUP_METRICS},
        }
        if scores:
            for prefix in MODELS:
                row[f"{prefix}_low_objects"] = int(columns[f"{prefix}_low"][selected].sum())
                f = columns[f"{prefix}_f_pct"][selected]
                row[f"{prefix}_f_pct_mean"] = float(f.mean())
                row[f"{prefix}_f_support_r02_pearson"] = pearson(columns["raw_support_r02"][selected], f)
            row["both_low_objects"] = int(
                np.count_nonzero(columns["hyper_low"][selected] * columns["simba_low"][selected])
            )
        rows.append(row)
    return rows


def figure(path, columns, categories, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 3.9), layout="constrained")
    control_color, raw_color = "#425f8e", "#a64728"
    for prefix, label, color, marker in (
        ("raw", "Raw observation", raw_color, "o"),
        ("uniform", "Equal-count uniform GT", control_color, "s"),
    ):
        q25, median, q75 = 100 * np.quantile(
            [columns[f"{prefix}_support_{key}"] for key in RADII], (0.25, 0.50, 0.75), axis=1
        )
        radii = list(RADII.values())
        left.fill_between(radii, q25, q75, color=color, alpha=0.16, linewidth=0)
        left.plot(radii, median, marker=marker, label=label, color=color, linewidth=2)
    left.set(
        xlabel="Nearest-neighbor radius (PCN units)",
        ylabel="GT sites within radius (%)",
        ylim=(0, 104), xticks=list(RADII.values()),
    )
    left.set_title("Surface support across radii", loc="left", fontweight="bold", fontsize=11)
    left.legend(loc="upper left", frameon=False, fontsize=8.5)
    left.text(
        0.98, 0.04, "Median and interquartile range", ha="right",
        transform=left.transAxes, color="#495667", fontsize=8.5,
    )

    if scores:
        x = 100 * center_by_category(columns["raw_support_r02"], categories)
        bins = np.array_split(np.argsort(x, kind="stable"), 10)
        bx = [x[indices].mean() for indices in bins]
        for prefix, label, color, marker in (
            ("hyper", "Hyper-PCN", control_color, "o"),
            ("simba", "Simba", "#16735f", "s"),
        ):
            centered_f = center_by_category(columns[f"{prefix}_f_pct"], categories)
            by = [centered_f[indices].mean() for indices in bins]
            right.plot(bx, by, color=color, label=label, marker=marker, linewidth=2, markersize=4)
        right.axhline(0, color="#718095", linewidth=0.8, zorder=0)
        right.set(
            xlabel="Support at 0.02 minus category mean (pp)",
            ylabel="F@0.01 minus category mean (pp)",
        )
        right.set_title("Category-centered support and F", loc="left", fontweight="bold", fontsize=11)
        right.legend(loc="upper left", frameon=False, fontsize=8.5)
        right.text(
            0.98, 0.04, "120 test objects per point", ha="right",
            transform=right.transAxes, color="#495667", fontsize=8.5,
        )
    else:
        for pos, prefix, color in ((1, "raw", raw_color), (0, "uniform", control_color)):
            q25, median, q75 = 100 * np.quantile(columns[f"{prefix}_largest_missing_r02"], (0.25, 0.50, 0.75))
            right.hlines(pos, q25, q75, color=color, linewidth=4)
            right.scatter(median, pos, color=color, zorder=3)
        right.set(
            xlabel="Fraction of full GT in largest patch (%)",
            yticks=(0, 1), yticklabels=("Equal-count uniform GT", "Raw observation"),
            ylim=(-0.5, 1.5),
        )
        right.set_title("Largest unsupported patch at 0.02", loc="left", fontweight="bold", fontsize=11)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e8ef", linewidth=0.8)
        ax.set_axisbelow(True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def summarize(args):
    geometry_path = args.output_dir / PER_OBJECT_FILE
    protocol = json.loads((args.output_dir / PROTOCOL_FILE).read_text(encoding="utf-8"))
    if protocol["per_object_sha256"] != sha256(geometry_path):
        raise ValueError("Measurement file and protocol digest differ")
    rows = read_csv(geometry_path)
    categories = np.array([row["category"] for row in rows])
    strict = np.array([row["strict_eligible"] == "True" for row in rows])
    if (
        len({object_key(row) for row in rows}) != len(rows) or len(rows) != 1200
        or len(set(categories)) != 8 or set(Counter(categories).values()) != {150}
        or strict.sum() != 1189 or {row["view"] for row in rows} != {"0"}
    ):
        raise ValueError("Expected 1,200 unique fixed views in eight categories, 1,189 strict")
    geometry_fields = [field for field in rows[0] if field not in ID_FIELDS]
    if args.scores:
        attach_scores(rows, args.scores)
    columns = {
        field: np.array([float(row[field]) for row in rows])
        for field in rows[0] if field not in ID_FIELDS
    }
    if not all(np.isfinite(values).all() for values in columns.values()):
        raise ValueError("Nonfinite geometry or score values")
    columns["raw_support_deficit_r02"] = columns["uniform_support_r02"] - columns["raw_support_r02"]
    geometry_fields.append("raw_support_deficit_r02")

    suspect_alignment = columns["raw_to_gt_median"] >= RADII[MISSING_RADIUS]
    scopes = {"official": np.ones(len(rows), dtype=bool), "strict": strict, "raw_to_gt_median_lt_0_02": ~suspect_alignment}
    summary = {
        "measurements_sha256": protocol["per_object_sha256"],
        "raw_to_gt_median_ge_0_02": {
            "objects": int(suspect_alignment.sum()),
            "by_category": dict(sorted(Counter(categories[suspect_alignment]).items())),
        },
        "paired_uniform_comparison": {
            "raw_support_lower": {
                key: int(np.count_nonzero(columns[f"raw_support_{key}"] < columns[f"uniform_support_{key}"]))
                for key in RADII
            },
            "raw_largest_missing_r02_larger": int(np.count_nonzero(
                columns["raw_largest_missing_r02"] > columns["uniform_largest_missing_r02"]
            )),
        },
        "geometry": {
            name: {
                "objects": int(keep.sum()),
                "metrics": {field: describe(columns[field][keep]) for field in geometry_fields},
            }
            for name, keep in scopes.items()
        },
    }
    if args.scores:
        summary["scores_sha256"] = sha256(args.scores)
        summary["score_protocol"] = {
            "score": "Single-draw F@0.01 in percent from the paired score table.",
            "low": "Bottom 60 of 1,200 independently per model, ordered by F and then token. Sensitivity subsets retain the official low labels.",
            "category_centered_pearson": "Pearson after subtracting each within-scope category's mean from both the geometry feature and F.",
            "partial_pearson_with_uniform_support_and_point_count": "Pearson of category-centered feature and F residuals after linear adjustment for category-centered uniform GT support at 0.02 and log unique raw point count.",
            "mean_difference_from_category_baseline": "Within-cohort average of the measurement minus its within-scope category mean.",
            "checked_input_fields": INPUT_FIELDS,
        }
        summary["correlations"] = {
            name: correlations(columns, categories, keep) for name, keep in scopes.items()
        }
        summary["cohorts"] = {
            name: cohort_summary(columns, categories, keep, suspect_alignment)
            for name, keep in scopes.items()
        }
    write_json(args.output_dir / "visibility-summary.json", summary)
    write_csv(args.output_dir / "visibility-by-category.csv", category_table(columns, categories, strict, args.scores))
    if args.figure:
        figure(args.figure, columns, categories, args.scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    measurement = commands.add_parser("measure", help="Measure all official test views")
    measurement.add_argument("--data", required=True, type=Path)
    measurement.add_argument("--manifest", required=True, type=Path)
    measurement.add_argument("--exclusions", required=True, type=Path)
    measurement.add_argument("--workers", type=int, default=1)
    measurement.add_argument("--output-dir", type=Path, default=EVIDENCE)
    measurement.set_defaults(run=measure)

    aggregation = commands.add_parser("summarize", help="Summarize the measurements and optionally join F scores")
    aggregation.add_argument("--output-dir", type=Path, default=EVIDENCE)
    aggregation.add_argument("--scores", type=Path)
    aggregation.add_argument("--figure", type=Path)
    aggregation.set_defaults(run=summarize)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
