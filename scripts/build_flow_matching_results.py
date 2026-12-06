"""Verify and summarize the frozen-PCN flow-matching evaluation archive."""

import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean, median, stdev

from build_pcn_results import (
    AGGREGATIONS, CATEGORY_ORDER, METRICS, REFERENCE_WEIGHTS_SHA256,
    compare_measures, csv_rows, digest, evaluation_groups, load_splits,
    metric_means, near, need, read_json, save_csv, validate_membership,
)


VARIANTS = ("uniform", "distance", "residual")
METHODS = {"prior": "Q", "uniform": "U", "distance": "D", "residual": "R"}
SEEDS = (17, 29, 43)
EPOCHS = 10
NFE_SWEEP = (1, 2, 4, 8, 16)
NFE = {"prior": 0, "uniform": 8, "distance": 8, "residual": 1}
COLORS = {"Q": "#575f69", "U": "#24649b", "D": "#bd541d", "R": "#237965"}
STEPS_PER_EPOCH = 3_622
CONTRASTS = (("D", "U"), ("U", "R"), ("D", "R"))
CASE_RULE = "seed 17 strict test: extreme per-object D−U CD-L1, ties by ascending full object key"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_object_metrics(row, category):
    key = row["object_key"]
    need(key == f"{row['taxonomy_id']}/{row['model_id']}" and row["category"] == category, key)
    valid, far, recalled = (int(row[name]) for name in ("valid_input_count", "far_gt_count", "far_recalled_gt_count"))
    need(1 <= valid <= 2048 and 0 <= recalled <= far <= 16384, f"{key}: invalid metric denominator")
    need(near(row["far_recall_at_0_01"] or None, recalled / far if far else None), f"{key}: far recall differs")
    precision, recall = (float(row[f"{name}_at_0_01"]) for name in ("precision", "recall"))
    f_score = float(row["f_at_0_01"])
    need(all(0 <= v <= 1 for v in (precision, recall, f_score, float(row["input_coverage_at_0_01"]))),
         f"{key}: invalid metric fraction")
    expected_f = 2 * precision * recall / (precision + recall) if precision + recall else 0
    need(math.isclose(f_score, expected_f, abs_tol=2e-7), f"{key}: F-score differs")
    for field in ("cd_l1", "input_fidelity"):
        distance = float(row[f"{field}_raw"])
        need(math.isfinite(distance) and distance >= 0, f"{key}: invalid {field}")
        need(near(row[f"{field}_x1000"], distance * 1000), f"{key}: invalid {field} display units")
    need(near(row["f_at_0_01_percent"], f_score * 100), f"{key}: invalid F-score display units")


def verified_evaluation(directory, seed, variant, split, nfe, keys, excluded, hashes):
    report = read_json(directory / "evaluation.json")
    protocol = (variant, seed, split, 0, nfe, *hashes)
    fields = ("variant", "input_seed", "split", "input_view", "nfe", "split_sha256", "overlap_evidence_sha256")
    need(tuple(report[field] for field in fields) == protocol, f"{directory}: unexpected evaluation protocol")
    need(report["frozen_pcn_sha256"] == REFERENCE_WEIGHTS_SHA256, f"{directory}: incorrect frozen prior")
    objects = {row["object_key"]: row for row in csv_rows(directory / "per_object.csv")}
    for key, row in objects.items():
        check_object_metrics(row, keys[split][key])
    run_rows, category_rows = [], []
    for stratum, summary, categories in evaluation_groups(directory, report, keys[split], excluded[split]):
        rows = [row for row in objects.values() if eligible(row, stratum)]
        groups = defaultdict(list)
        for row in rows:
            groups[row["category"]].append(row)
        far_category_counts = {name: sum(int(row["far_gt_count"]) > 0 for row in group)
                               for name, group in groups.items()}
        far_objects = sum(far_category_counts.values())
        need(summary["far_eligible_objects"] == far_objects and
             summary["far_eligible_categories"] == sum(count > 0 for count in far_category_counts.values()),
             f"{directory}/{stratum}: far denominators differ")
        prefix = {"seed": seed, "method": METHODS[variant], "nfe": nfe, "split": split, "cohort": stratum}
        for aggregate in AGGREGATIONS:
            run_rows.append({
                **prefix, "aggregation": aggregate, "objects": summary["objects"],
                "far_eligible_objects": far_objects, "far_eligible_categories": summary["far_eligible_categories"],
                **summary[aggregate],
            })
        for row in categories:
            name = row["category"]
            need(int(row["far_eligible_objects"]) == far_category_counts[name],
                 f"{directory}/{stratum}/{name}: far denominator differs")
            category_rows.append({
                **prefix, "category": name, "objects": int(row["objects"]),
                "far_eligible_objects": far_category_counts[name],
                **{metric: float(row[metric]) if row[metric] else None for metric in METRICS},
            })
    return report, objects, run_rows, category_rows


def eligible(row, stratum):
    return stratum == "official" or row["strict_eligible"] == "True"


def verified_training(run, seed, variant, report, keys, excluded):
    settings = read_json(run / "run.json")["settings"]
    state = read_json(run / "state.json")
    need((settings["variant"], settings["seed"]) == (variant, seed), f"{run}: unexpected training config")
    need(settings["regime"] == "formal" and settings["epochs"] == EPOCHS and settings["train_batch_size"] == 8,
         f"{run}: unexpected training budget")
    need(settings["training_source_sha256"] == report["training_source_sha256"], f"{run}: test source differs")
    need(state["step"] == settings["total_steps"] == report["training_steps_completed"] == STEPS_PER_EPOCH * EPOCHS,
         f"{run}: incomplete training")
    need(state["train_objects_presented"] == 28_974 * EPOCHS, f"{run}: incomplete training population")
    validation = csv_rows(run / "validation.csv")
    expected_steps = list(range(STEPS_PER_EPOCH, STEPS_PER_EPOCH * EPOCHS + 1, STEPS_PER_EPOCH))
    need([int(row["step"]) for row in validation] == expected_steps, f"{run}: incomplete validation epochs")
    validation_objects = defaultdict(list)
    for row in csv_rows(run / "validation_objects.csv"):
        validation_objects[int(row["step"])].append(row)
    need(validation_objects.keys() == set(expected_steps), f"{run}: unexpected validation steps")
    best_so_far = math.inf
    for val in validation:
        context = f"{run}: epoch {val['epoch']}"
        official = validation_objects[int(val["step"])]
        validate_membership(official, keys["val"], excluded["val"], context)
        strict = [row for row in official if eligible(row, "strict")]
        need(int(val["val_objects"]) == len(official) and int(val["strict_val_objects"]) == len(strict), context)
        fields = ("fine_cd_l1_raw", "f_at_0_01")
        compare_measures(val, metric_means(official, fields), context)
        compare_measures(val, {f"strict_{name}": value for name, value in metric_means(strict, fields).items()}, context)
        score = float(val["selection_cd_l1_raw"])
        need(near(score, val["strict_fine_cd_l1_raw"]), f"{context}: selection used another score")
        improved = score < best_so_far
        need(val["best"] == str(improved), f"{context}: wrong running minimum flag")
        best_so_far = min(best_so_far, score)
    winner = min(validation, key=lambda row: float(row["selection_cd_l1_raw"]))
    step = int(winner["step"])
    need(step == state["best_step"] == report["selected_step"], f"{run}: selection differs from minimum strict CD")
    need(near(winner["strict_fine_cd_l1_raw"], state["best_val_cd_l1_raw"])
         and near(state["best_val_cd_l1_raw"], report["selected_val_cd_l1_raw"]),
         f"{run}: selected validation CD differs")
    need(int(winner["epoch"]) == state["best_epoch"] == report["selected_epoch"], f"{run}: selected epoch differs")
    checksum = report["selected_checkpoint_sha256"]
    checkpoint = run / state["best_checkpoint"]
    need(digest(checkpoint) == checksum, f"{run}: selected local checkpoint hash differs from evaluation")
    training = csv_rows(run / "training_epochs.csv")
    for rows in (training, validation):
        need([int(row["epoch"]) for row in rows] == list(range(1, EPOCHS + 1)), f"{run}: incomplete epochs")
        need([int(row["step"]) for row in rows] == expected_steps, f"{run}: incomplete steps")
    for row in training:
        need(int(row["objects"]) == 28_974 and math.isfinite(float(row["loss_raw"])),
             f"{run}: invalid epoch loss or population")
    steps = csv_rows(run / "train_steps.csv")
    need(int(steps[-1]["step"]) == state["step"], f"{run}: training log ends early")
    memory = [float(row["peak_cuda_mib"]) for row in steps if row["peak_cuda_mib"]]
    checkpoint_row = {
        "seed": seed, "method": METHODS[variant], "nfe": NFE[variant],
        "selected_epoch": int(winner["epoch"]), "selected_step": step,
        "strict_validation_objects": int(winner["strict_val_objects"]),
        "strict_validation_cd_l1_x1000": float(winner["strict_fine_cd_l1_raw"]) * 1000,
        "strict_validation_f_percent": float(winner["strict_f_at_0_01"]) * 100,
        "elapsed_seconds_including_validation": state["elapsed_seconds"],
        "median_logged_objects_per_second": median(float(row["objects_per_second"]) for row in steps),
        "max_logged_allocated_mib": max(memory) if memory else None,
        "trainable_parameters": settings["trainable_parameters"],
        "local_checkpoint": str(checkpoint.relative_to(run.parent.parent)), "checkpoint_sha256": checksum,
        "training_source_sha256": settings["training_source_sha256"],
    }
    return checkpoint_row, (training, validation, int(winner["epoch"])), settings


def validation_rows(archive, tests, keys, excluded, hashes):
    for seed in SEEDS:
        for variant in ("prior", *VARIANTS):
            method = METHODS[variant]
            budgets = NFE_SWEEP if method in ("U", "D") else (NFE[variant],)
            for nfe in budgets:
                run_id = f"prior-s{seed}" if method == "Q" else f"s{seed}-{variant}"
                if method in ("U", "D"):
                    run_id += f"-nfe{nfe}"
                report, _, rows, _ = verified_evaluation(
                    archive / "validation" / run_id, seed, variant, "val", nfe, keys, excluded, hashes,
                )
                test_report = tests[seed, method]
                for field in ("selected_checkpoint_sha256", "training_source_sha256", "selected_step"):
                    need(report[field] == test_report[field], f"{run_id}: validation and test {field} differ")
                yield from rows


def benchmark_rows(archive, tests, validation_keys, excluded):
    benchmark = archive / "benchmark"
    configurations = sorted(benchmark.glob("*/benchmark.json"))
    need(configurations, f"{benchmark}: missing model timings")
    rows, cohort, common_settings, seen = [], None, None, set()
    for path in configurations:
        report = read_json(path)
        seed, variant = report["input_seed"], report["variant"]
        method = METHODS[variant]
        test = tests[seed, method]
        fields = ("selected_checkpoint_sha256", "selected_step", "training_source_sha256", "precision")
        need(all(report[field] == test[field] for field in fields), f"{path}: benchmark checkpoint or implementation differs")
        need(report["split"] == "val" and (seed, method) not in seen, f"{path}: unexpected benchmark identity")
        seen.add((seed, method))
        batch_cohort = report["input_object_keys"]
        need(len(set(batch_cohort)) == len(batch_cohort) and batch_cohort, f"{path}: empty or repeated timing IDs")
        categories = defaultdict(int)
        for key in batch_cohort:
            need(key in validation_keys and key not in excluded, f"{path}: non-strict-validation timing object")
            categories[validation_keys[key]] += 1
        need(set(categories) == set(CATEGORY_ORDER) and len(set(categories.values())) == 1,
             f"{path}: benchmark lacks equal category counts")
        settings = {name: report[name] for name in ("environment", "knn_backend", "warmup_batches_per_configuration",
                                                     "repeats_per_batch", "timing")}
        if cohort is None:
            cohort, common_settings = batch_cohort, settings
        need(cohort == batch_cohort and common_settings == settings, f"{path}: unmatched timing environment or inputs")
        budget = NFE_SWEEP if method in ("U", "D") else (NFE[variant],)
        expected = set(product(budget, (1, 16)))
        recorded = csv_rows(path.with_name("benchmark.csv"))
        need(len(recorded) == len(report["results"]) == len(expected), f"{path}: incomplete timing table")
        for result, item in zip(report["results"], recorded):
            for name, value in result.items():
                matches = item[name] == value if name == "variant" else near(item[name] or None, value)
                need(matches, f"{path}: benchmark table differs from sidecar in {name}")
            nfe, batch_size = result["nfe"], result["batch_size"]
            need((nfe, batch_size) in expected, f"{path}: unexpected timing budget/batch")
            expected.remove((nfe, batch_size))
            need((result["variant"], result["input_seed"]) == (variant, seed), f"{path}: timing metadata differs")
            timed_objects = len(cohort) * settings["repeats_per_batch"]
            need(result["timed_objects"] == timed_objects == batch_size * result["timed_batches"],
                 f"{path}: timing population differs")
            need(0 < result["median_ms"] <= result["p95_ms"] and result["objects_per_second"] > 0,
                 f"{path}: invalid latency or throughput")
            rows.append({"method": method, **result})
    timed_seeds = {seed for seed, _ in seen}
    need(seen == set(product(timed_seeds, METHODS.values())), "Benchmark did not time all four methods on matched seeds")
    return rows, {"seeds": sorted(timed_seeds), "object_keys": cohort, **common_settings}


def assert_same_inputs(objects_by_method, label):
    first, *others = objects_by_method.values()
    shape_fields = ("input_view", "valid_input_count", "far_gt_count", "strict_eligible")
    for other in others:
        need(first.keys() == other.keys(), f"{label}: object IDs differ")
        for key, row in first.items():
            need(all(row[field] == other[key][field] for field in shape_fields),
                 f"{label}: paired input geometry or eligibility differs for {key}")


def selected_cases(objects_by_method):
    assert_same_inputs(objects_by_method, "Seed 17 qualitative selection")
    uniform, distance = (objects_by_method[method] for method in ("U", "D"))
    deltas = {
        key: float(distance[key]["cd_l1_raw"]) - float(row["cd_l1_raw"])
        for key, row in uniform.items() if eligible(row, "strict")
    }
    extremes = [
        ("minimum", min(deltas, key=lambda key: (deltas[key], key))),
        ("maximum", min(deltas, key=lambda key: (-deltas[key], key))),
    ]
    return [{
        "tail": tail, "object_key": key, "category": distance[key]["category"], "input_view": 0,
        "delta_cd_l1_raw": deltas[key], "delta_cd_l1_x1000": deltas[key] * 1000,
        "valid_input_count": int(distance[key]["valid_input_count"]),
        "far_gt_count": int(distance[key]["far_gt_count"]),
        "metrics": {method: {**{name: float(rows[key][name]) if rows[key][name] else None for name in METRICS},
                             "far_recalled_gt_count": int(rows[key]["far_recalled_gt_count"])}
                    for method, rows in objects_by_method.items()},
    } for tail, key in extremes]


def write_case_selection(output, objects_by_method, reports):
    cases = selected_cases(objects_by_method)
    write_json(output / "case-selection.json", {
        "rule": CASE_RULE, "seed": SEEDS[0], "split": "test", "cohort": "strict",
        "population": sum(eligible(row, "strict") for row in objects_by_method["U"].values()),
        "evaluation_checkpoints_sha256": {method: report["selected_checkpoint_sha256"]
                                          for method, report in reports.items()},
        "cases": cases,
    })
    return cases


def summarize(rows, group_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    for key, items in groups.items():
        group = dict(zip(group_fields, key))
        need(sorted(row["seed"] for row in items) == list(SEEDS), f"{group}: unexpected seed coverage")
        counts = ("objects", "far_eligible_objects", "far_eligible_categories")
        for field in counts:
            if field in items[0]:
                values = [row[field] for row in items]
                group[f"{field}_min"], group[f"{field}_max"] = min(values), max(values)
        for name in METRICS:
            values = [row[name] for row in items if row[name] is not None]
            group[f"{name}_mean"] = fmean(values) if values else None
            group[f"{name}_sample_sd"] = stdev(values) if len(values) > 1 else None
        yield {**group, "seeds": len(items)}


def paired_rows(rows, stratum_fields):
    groups = defaultdict(dict)
    for row in rows:
        groups[tuple(row[field] for field in stratum_fields)][row["method"]] = row
    for key, items in groups.items():
        pairs = CONTRASTS + tuple((method, "Q") for method in ("U", "D", "R")) if "Q" in items else CONTRASTS
        for after, before in pairs:
            left, right = items[after], items[before]
            values = {name: left[name] - right[name] if None not in (left[name], right[name]) else None
                      for name in METRICS}
            yield {**dict(zip(stratum_fields, key)), "contrast": f"{after}-{before}",
                   "objects": left["objects"], "far_eligible_objects": left["far_eligible_objects"], **values}


def per_object_pairs(objects, excluded):
    for seed, methods in objects.items():
        pairs = CONTRASTS + (("D", "Q"), ("U", "Q"), ("R", "Q"))
        for key, row in methods["U"].items():
            paired = {"seed": seed, "object_key": key, "category": row["category"],
                      "strict_eligible": key not in excluded, "valid_input_count": row["valid_input_count"],
                      "far_gt_count": row["far_gt_count"]}
            for after, before in pairs:
                a, b = methods[after][key], methods[before][key]
                for metric in ("cd_l1_x1000", "f_at_0_01_percent", "input_fidelity_x1000", "far_recall_at_0_01"):
                    paired[f"{after}-{before}_{metric}"] = float(a[metric]) - float(b[metric]) if a[metric] and b[metric] else None
            yield paired


def plot_curves(plt, output, curves):
    figure, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True, layout="constrained")
    for seed, (train_axis, cd_axis, f_axis) in zip(SEEDS, axes):
        for method in ("U", "D", "R"):
            training, validation, selected = curves[seed, method]
            epochs = [int(row["epoch"]) for row in training]
            color = COLORS[method]
            train_axis.plot(epochs, [float(row["loss_raw"]) for row in training], color=color, label=method, marker=".")
            for axis, key, scale in ((cd_axis, "fine_cd_l1_raw", 1000), (f_axis, "f_at_0_01", 100)):
                scores = [float(row[f"strict_{key}"]) * scale for row in validation]
                axis.plot(epochs, [float(row[key]) * scale for row in validation], color=color, linestyle="--", alpha=0.42)
                axis.plot(epochs, scores, color=color, marker=".")
                axis.scatter(selected, scores[selected - 1], color=color, marker="*", s=55, zorder=4)
        train_axis.set_ylabel(f"Seed {seed}")
    for axis, title in zip(axes[0], ("Training MSE", "Validation CD-L1 × 1000", "Validation F@0.01 (%)")):
        axis.set_title(title, fontsize=10)
    for axis in axes.flat:
        axis.grid(alpha=0.2)
        axis.spines[["right", "top"]].set_visible(False)
        axis.set_xticks(range(1, EPOCHS + 1))
    for axis in axes[-1]:
        axis.set_xlabel("Epoch")
    axes[0, 0].legend(frameon=False, ncols=3, fontsize=8)
    figure.suptitle("PCN · solid strict (797) · dashed official (800) · ★ selected by strict CD-L1")
    figure.savefig(output / "training-validation-curves.png", dpi=180)
    plt.close(figure)


def plot_categories(plt, output, summaries):
    table = {(row["category"], row["method"]): row for row in summaries if row["cohort"] == "strict"}
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
    for axis, key, label in zip(axes, ("cd_l1_x1000", "f_at_0_01_percent"), ("CD-L1 × 1000 ↓", "F@0.01 (%) ↑")):
        for offset, method in zip((-0.24, -0.08, 0.08, 0.24), ("Q", "U", "D", "R")):
            rows = [table[category, method] for category in CATEGORY_ORDER]
            axis.errorbar([row[f"{key}_mean"] for row in rows],
                          [index + offset for index in range(len(rows))],
                          xerr=[row[f"{key}_sample_sd"] for row in rows],
                          color=COLORS[method], fmt="o", markersize=4, capsize=2, label=method)
        axis.set_yticks(range(len(CATEGORY_ORDER)), CATEGORY_ORDER)
        axis.invert_yaxis()
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="x", alpha=0.22)
        axis.set_xlabel(label)
    axes[0].legend(frameon=False)
    figure.suptitle("Strict PCN test by category · Mean ± sample SD across seeds 17, 29, 43")
    figure.savefig(output / "strict-test-by-category.png", dpi=180)
    plt.close(figure)


def plot_validation_sweep(plt, output, summaries):
    values = [row for row in summaries if row["cohort"] == "strict" and row["aggregation"] == "category_macro"]
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), layout="constrained")
    for axis, key, label in zip(axes, ("cd_l1_x1000", "f_at_0_01_percent"), ("CD-L1 × 1000 ↓", "F@0.01 (%) ↑")):
        for method in ("Q", "U", "D", "R"):
            rows = sorted((row for row in values if row["method"] == method), key=lambda row: row["nfe"])
            axis.errorbar([row["nfe"] for row in rows], [row[f"{key}_mean"] for row in rows],
                          yerr=[row[f"{key}_sample_sd"] for row in rows], color=COLORS[method],
                          fmt="o-" if method in ("U", "D") else "o", markersize=4, capsize=3, label=method)
        axis.set(xlabel="Refinement NFE", ylabel=label, xticks=(0, *NFE_SWEEP))
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(alpha=0.22)
    axes[0].legend(frameon=False)
    figure.suptitle("Strict PCN validation · 8-category macro · mean ± seed sample SD")
    figure.savefig(output / "validation-nfe.png", dpi=180)
    plt.close(figure)


def plot_delta(plt, output, object_deltas):
    figure, axis = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
    by_seed = defaultdict(list)
    for row in object_deltas:
        if row["strict_eligible"]:
            by_seed[row["seed"]].append(row["D-U_cd_l1_x1000"])
    for seed, values in by_seed.items():
        order = sorted(values)
        axis.plot(order, [(i + 1) / len(order) for i in range(len(order))], label=f"Seed {seed}")
    axis.axvline(0, linewidth=1, color="#4d4d4d")
    axis.grid(alpha=0.2)
    axis.spines[["right", "top"]].set_visible(False)
    axis.legend(frameon=False)
    axis.set(xlabel="D − U per-object CD-L1 × 1000", ylabel="Cumulative fraction",
             title="Strict PCN test · negative values favor distance-shaped noise")
    figure.savefig(output / "strict-test-paired-cd.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Archive containing test/, runs/, validation/, and benchmark/")
    parser.add_argument("--split-evidence", type=Path, default=Path("artifacts/pcn/data"))
    parser.add_argument("--output", type=Path, help="Default: analysis/ under archive")
    parser.add_argument("--select-only", action="store_true", help="Select seed 17 tails as soon as U and D test finish")
    args = parser.parse_args()
    keys, excluded, hashes, _ = load_splits(args.split_evidence)
    output = args.output or args.archive / "analysis"
    output.mkdir(parents=True, exist_ok=True)

    variants = [(SEEDS[0], variant) for variant in ("uniform", "distance")] if args.select_only else [
        *product(SEEDS, ("prior", *VARIANTS)),
    ]
    reports, objects = {}, defaultdict(dict)
    run_rows, category_rows = [], []
    for seed, variant in variants:
        method = METHODS[variant]
        run_id = f"prior-s{seed}" if variant == "prior" else f"s{seed}-{variant}"
        result = verified_evaluation(args.archive / "test" / run_id, seed, variant, "test", NFE[variant],
                                     keys, excluded, hashes)
        reports[seed, method], objects[seed][method], runs, categories = result
        run_rows.extend(runs)
        category_rows.extend(categories)
    cases = write_case_selection(output, objects[SEEDS[0]],
                                 {method: reports[SEEDS[0], method] for method in objects[SEEDS[0]]})
    if args.select_only:
        for case in cases:
            print(case["tail"], case["object_key"])
        return

    checkpoints, curves, settings = [], {}, []
    weights = args.archive / "weights" / "best_l1_cd.pth"
    need(digest(weights) == REFERENCE_WEIGHTS_SHA256, "The local Q weights differ from the pinned public weights")
    for seed in SEEDS:
        report = reports[seed, "Q"]
        need(report["selected_checkpoint_sha256"] == REFERENCE_WEIGHTS_SHA256 and report["selected_step"] == 0,
             f"Q seed {seed}: unexpected public weights or optimizer step")
    write_json(output / "q-seed-parity.json", {
        "identical_per_object_csv": len({reports[seed, "Q"]["per_object_sha256"] for seed in SEEDS}) == 1,
        "per_object_sha256_by_seed": {seed: reports[seed, "Q"]["per_object_sha256"] for seed in SEEDS},
        "local_checkpoint": str(weights.relative_to(args.archive)), "checkpoint_sha256": REFERENCE_WEIGHTS_SHA256,
    })
    for seed, variant in product(SEEDS, VARIANTS):
        method = METHODS[variant]
        report = reports[seed, method]
        row, curves[seed, method], run_settings = verified_training(
            args.archive / "runs" / f"s{seed}-{variant}", seed, variant, report, keys, excluded,
        )
        checkpoints.append(row)
        log_settings = ("checkpoint_every_steps", "log_every_steps", "workers")
        settings.append({key: value for key, value in run_settings.items() if key not in ("seed", "variant", *log_settings)})
    need(all(setting == settings[0] for setting in settings), "Frozen training settings differ across the nine runs")
    need(len({report["training_source_sha256"] for report in reports.values()}) == 1, "Test sources differ")
    for seed, methods in objects.items():
        assert_same_inputs(methods, f"Seed {seed}")

    run_groups = ("split", "cohort", "aggregation")
    category_groups = ("split", "cohort", "category")
    run_pairs = list(paired_rows(run_rows, ("seed", *run_groups)))
    category_pairs = list(paired_rows(category_rows, ("seed", *category_groups)))
    category_summary = list(summarize(category_rows, (*category_groups, "method", "nfe")))
    validation = list(validation_rows(args.archive, reports, keys, excluded, hashes))
    validation_summary = list(summarize(validation, (*run_groups, "method", "nfe")))
    object_deltas = list(per_object_pairs(objects, excluded["test"]))
    benchmark, timing_scope = benchmark_rows(args.archive, reports, keys["val"], excluded["val"])
    write_json(output / "benchmark-scope.json", timing_scope)
    tables = {
        "test-runs": run_rows, "test-categories": category_rows, "test-checkpoints": checkpoints,
        "test-across-seeds": list(summarize(run_rows, (*run_groups, "method", "nfe"))),
        "test-categories-across-seeds": category_summary,
        "test-pairs": run_pairs, "test-pairs-across-seeds": list(summarize(run_pairs, (*run_groups, "contrast"))),
        "test-category-pairs": category_pairs,
        "test-category-pairs-across-seeds": list(summarize(category_pairs, (*category_groups, "contrast"))),
        "test-object-pairs": object_deltas,
        "validation-nfe-runs": validation, "validation-nfe-across-seeds": validation_summary,
        "benchmark": benchmark,
    }
    for name, rows in tables.items():
        save_csv(output / f"{name}.csv", rows)

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plot_curves(plt, output, curves)
    plot_categories(plt, output, category_summary)
    plot_validation_sweep(plt, output, validation_summary)
    plot_delta(plt, output, object_deltas)


if __name__ == "__main__":
    main()
