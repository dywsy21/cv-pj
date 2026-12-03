"""Verify archived seed-17 PCN flow point clouds and render the preselected test extremes."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial import cKDTree

from build_flow_matching_results import CASE_RULE, COLORS, METHODS, SEEDS, NFE, write_json
from build_pcn_results import digest, load_splits, need, read_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt


CAMERA = {"elevation": 20, "azimuth": -60, "projection": "orthographic", "coordinates": ["x", "z", "y"]}
CASE_ORDER = ("Input", "Q", "U", "D", "R", "GT")


def read_matched_clouds(archive, selection, test_order):
    cases = {case["object_key"]: {"selection": case, "clouds": {}, "snapshots": {}}
             for case in selection["cases"]}
    for variant, method in METHODS.items():
        run_id = "prior-s17" if method == "Q" else f"s{SEEDS[0]}-{variant}"
        directory = archive / "cases" / run_id
        exported = read_json(directory / "cases.json")
        evaluated = read_json(archive / "test" / run_id / "evaluation.json")
        fields = ("variant", "input_seed", "split", "input_view", "nfe", "selected_checkpoint_sha256",
                  "training_source_sha256", "knn_backend", "environment", "batch_size", "precision")
        need(all(exported[name] == evaluated[name] for name in fields),
             f"{directory}: case export provenance differs from test")
        need((exported["variant"], exported["input_seed"], exported["split"], exported["input_view"], exported["nfe"])
             == (variant, SEEDS[0], "test", 0, NFE[variant]), f"{directory}: unexpected case export protocol")
        need(exported["selected_checkpoint_sha256"] == selection["evaluation_checkpoints_sha256"][method],
             f"{directory}: unexpected snapshot checkpoint")
        records = {record["object_key"]: record for record in exported["cases"]}
        need(len(records) == len(exported["cases"]) and records.keys() == cases.keys(),
             f"{directory}: unexpected snapshot keys")
        for key, selected in cases.items():
            record = records[key]
            index = test_order.index(key)
            batch_size = exported["batch_size"]
            start = index // batch_size * batch_size
            need(record["strict_eligible"] and record["batch_object_keys"] == test_order[start:start + batch_size],
                 f"{key}: wrong evaluation batch")
            file = directory / f"{key.replace('/', '_')}.npz"
            need(file.name == record["file"] and digest(file) == record["sha256"], f"{file}: snapshot hash differs")
            with np.load(file, allow_pickle=False) as payload:
                arrays = {"Input": payload["input"], method: payload["prediction"], "GT": payload["gt"]}
            for name, points in arrays.items():
                count = selected["selection"]["valid_input_count"] if name == "Input" else 16_384
                need(points.shape == (count, 3) and points.dtype == np.float32 and np.isfinite(points).all(),
                     f"{file}: invalid {name} point array")
                if name in selected["clouds"]:
                    need(np.array_equal(selected["clouds"][name], points), f"{file}: {name} differs across methods")
                else:
                    selected["clouds"][name] = points
            selected["snapshots"][method] = {
                "path": str(file.relative_to(archive)), "sha256": record["sha256"],
                "checkpoint_sha256": exported["selected_checkpoint_sha256"], "nfe": exported["nfe"],
                "batch_object_keys": record["batch_object_keys"],
            }
    return [cases[case["object_key"]] for case in selection["cases"]]


def geometry_scores(clouds):
    reference = clouds["GT"]
    observed = clouds["Input"]
    gt_tree = cKDTree(reference)
    far_mask = cKDTree(observed).query(reference)[0] > 0.03
    far_count = int(far_mask.sum())
    results = {}
    for method in METHODS.values():
        points = clouds[method]
        predicted = cKDTree(points)
        pred_to_gt = gt_tree.query(points)[0]
        gt_to_pred = predicted.query(reference)[0]
        obs_to_pred = predicted.query(observed)[0]
        precision = float((pred_to_gt < 0.01).mean())
        recall = float((gt_to_pred < 0.01).mean())
        far_hits = int(((gt_to_pred < 0.01) & far_mask).sum())
        results[method] = {
            "cd_l1_raw": (float(pred_to_gt.mean()) + float(gt_to_pred.mean())) / 2,
            "precision_at_0_01": precision, "recall_at_0_01": recall,
            "f_at_0_01": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "input_fidelity_raw": float(obs_to_pred.mean()),
            "input_coverage_at_0_01": float((obs_to_pred < 0.01).mean()),
            "far_gt_count": far_count, "far_recalled_gt_count": far_hits,
            "far_recall_at_0_01": far_hits / far_count if far_count else None,
        }
    return results


def check_case_geometry(case):
    geometry = geometry_scores(case["clouds"])
    selection = case["selection"]
    for method, scores in geometry.items():
        archived = selection["metrics"][method]
        context = f"{selection['object_key']}/{method}"
        for metric in ("cd_l1_raw", "input_fidelity_raw"):
            need(abs(scores[metric] - archived[metric]) <= 2e-7, f"{context}: {metric} disagrees with the snapshot")
        for metric in ("precision_at_0_01", "recall_at_0_01", "f_at_0_01", "input_coverage_at_0_01"):
            denominator = selection["valid_input_count"] if metric.startswith("input_") else 16_384
            need(abs(scores[metric] - archived[metric]) <= 1 / denominator + 2e-7,
                 f"{context}: {metric} disagrees with the snapshot")
        need(abs(scores["far_gt_count"] - selection["far_gt_count"]) <= 1 and
             abs(scores["far_recalled_gt_count"] - archived["far_recalled_gt_count"]) <= 1,
             f"{context}: far counts disagree with the snapshot")
    return geometry


def common_limits(cases):
    points = np.concatenate([array for case in cases for array in case["clouds"].values()])[:, [0, 2, 1]]
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    midpoint = (lower + upper) / 2
    radius = max(float((upper - lower).max()) * 0.55, 1e-3)
    return np.stack((midpoint - radius, midpoint + radius), axis=1).tolist()


def plot_case(path, case, limits):
    selection = case["selection"]
    figure = plt.figure(figsize=(12.8, 3.15), facecolor="white")
    figure.subplots_adjust(left=0.012, right=0.988, bottom=0.035, top=0.68, wspace=0.02)
    names = {"Q": "Q · Frozen PCN", "U": "U · Uniform CFM", "D": "D · Distance CFM", "R": "R · Residual"}
    for index, name in enumerate(CASE_ORDER, 1):
        axis = figure.add_subplot(1, len(CASE_ORDER), index, projection="3d", proj_type="ortho")
        xyz = case["clouds"][name][:, [0, 2, 1]]
        axis.scatter(*xyz.T, s=0.65, c=COLORS.get(name, "#525a63"), alpha=0.7, linewidths=0, depthshade=False)
        axis.set(xlim=limits[0], ylim=limits[1], zlim=limits[2], box_aspect=(1, 1, 1))
        axis.view_init(elev=CAMERA["elevation"], azim=CAMERA["azimuth"])
        axis.set_axis_off()
        title = names.get(name, name)
        if name in selection["metrics"]:
            values = selection["metrics"][name]
            title += f"\nCD × 1000 {values['cd_l1_x1000']:.2f}    F {values['f_at_0_01_percent']:.1f}%"
        axis.set_title(title, fontsize=9, pad=1)
    figure.text(0.026, 0.93, f"{selection['tail'].capitalize()} D − U CD-L1 · {selection['category']}",
                fontsize=13, weight="bold")
    figure.text(0.026, 0.845, f"{selection['object_key']} · seed 17 · view 00 · "
                f"ΔCD × 1000 {selection['delta_cd_l1_x1000']:+.2f}", fontsize=9, color="#555d65")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split-evidence", type=Path, default=Path("artifacts/pcn/data"))
    parser.add_argument("--output", type=Path, help="Directory containing case-selection.json; defaults to archive/analysis")
    args = parser.parse_args()
    output = args.output or args.archive / "analysis"
    selection = read_json(output / "case-selection.json")
    keys, excluded, _, _ = load_splits(args.split_evidence)
    need((selection["rule"], selection["seed"], selection["split"], selection["cohort"], selection["population"])
         == (CASE_RULE, SEEDS[0], "test", "strict", len(keys["test"]) - len(excluded["test"])),
         "Unexpected case selection rule")
    cases = read_matched_clouds(args.archive, selection, list(keys["test"]))
    evidence = [check_case_geometry(case) for case in cases]
    limits = common_limits(cases)
    entries = []
    for case, scores in zip(cases, evidence):
        name = f"case-{case['selection']['tail']}.png"
        plot_case(output / name, case, limits)
        entries.append({**case["selection"], "image": name, "snapshots": case["snapshots"],
                        "scipy_geometry_scores": scores})
    write_json(output / "case-rendering.json", {
        **selection, "camera": CAMERA, "common_axis_limits": limits, "point_marker_size": 0.65, "cases": entries,
    })


if __name__ == "__main__":
    main()
