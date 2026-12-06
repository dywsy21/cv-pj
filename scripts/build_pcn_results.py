"""Verify and summarize the paired PCN runs from the archived CSV and JSON files."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from itertools import product
from pathlib import Path

SEEDS = (17, 29, 43)
VARIANTS = ("A", "B", "C")
SPLITS = ("train", "val", "test")
EVALUATION_SPLITS = ("val", "test")
COUNTS = {"train": 28_974, "val": 800, "test": 1_200}
STRATA = ("strict", "official")
AGGREGATIONS = ("category_macro", "sample_mean")
CONTRASTS = (("B", "A"), ("C", "B"))
METRICS = (
    "cd_l1_raw", "cd_l1_x1000",
    "precision_at_0_01", "recall_at_0_01", "f_at_0_01", "f_at_0_01_percent",
    "input_fidelity_raw", "input_fidelity_x1000", "input_coverage_at_0_01", "far_recall_at_0_01",
)
VAL_METRICS = ("fine_cd_l1_raw", "f_at_0_01")
COLORS = {"A": "#315b94", "B": "#9a5517", "C": "#08786a"}
EPOCHS = 10
STEPS_PER_EPOCH = 3_622
CATEGORY_ORDER = ("airplane", "cabinet", "car", "chair", "lamp", "sofa", "table", "watercraft")
REFERENCE_RUN = "qinglew-0step"
REFERENCE_WEIGHTS_SHA256 = "1ca77c1f9326d1445fbbadac5232f7a4c23513d2ea4e49bd7cde3f3cba32351a"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def near(left, right):
    if left is None or right is None:
        return left is right
    return math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-12)


def metric_means(rows, fields=METRICS):
    means = {}
    for field in fields:
        values = [float(row[field]) for row in rows if row[field] not in (None, "")]
        means[field] = statistics.fmean(values) if values else None
    return means


def compare_measures(actual, expected, context):
    for field, value in expected.items():
        observed = actual[field]
        need(near(observed if observed != "" else None, value), f"{context}: {field} disagrees")


def load_splits(data):
    manifest = data / "PCN.json"
    audit = data / "PCN-train-exclusions.json"
    sha = digest(manifest)
    evidence = read_json(audit)
    need(evidence["manifest_sha256"] == sha, "GT audit was made with another split list")
    keys = {split: {} for split in SPLITS}
    for group in read_json(manifest):
        taxonomy = group["taxonomy_id"]
        for split in SPLITS:
            for name in group[split]:
                model = name.rsplit("/", 1)[-1]
                key = f"{taxonomy}/{model}"
                need(key not in keys[split], f"Duplicate {split} key {key}")
                keys[split][key] = group["taxonomy_name"]
    need({split: len(rows) for split, rows in keys.items()} == COUNTS, "Unexpected split counts")
    need(len(set().union(*keys.values())) == sum(COUNTS.values()), "Repeated compound key across splits")

    exclusions = []
    for match in evidence["matches"]:
        train = match["train_key"]
        need(train in keys["train"], f"Unknown overlapping train key {train}")
        for item in match["holdout_matches"]:
            need(item["key"] in keys[item["split"]], f"Unknown holdout key {item['key']}")
            need(item["gt_sha256"] == match["gt_sha256"], f"GT hashes disagree for {item['key']}")
            exclusions.append({
                "holdout_split": item["split"], "holdout_key": item["key"], "train_key": train,
                "same_bare_model_id": item["model_id"] == match["train_model_id"],
                "gt_bytes": match["gt_bytes"], "gt_sha256": match["gt_sha256"],
                "holdout_archive_member": item["archive_member"],
                "train_archive_member": match["train_archive_member"],
            })
    excluded = {split: {row["holdout_key"] for row in exclusions if row["holdout_split"] == split} for split in SPLITS}
    need({split: len(rows) for split, rows in excluded.items()} == {"train": 0, "val": 3, "test": 11}, "Unexpected strict exclusions")
    return keys, excluded, (sha, digest(audit)), exclusions


def manifests(keys, excluded):
    for split in SPLITS:
        for key, category in keys[split].items():
            taxonomy, model = key.split("/")
            yield {
                "split": split, "category": category, "taxonomy_id": taxonomy, "model_id": model,
                "object_key": key, "strict_eligible": key not in excluded[split] if split != "train" else "",
                "partial_directory": f"{split}/partial/{key}",
                "partial_views": "00-07" if split == "train" else "00",
                "gt_path": f"{split}/complete/{key}.pcd",
            }


def validate_membership(rows, keys, excluded, context):
    values = {row["object_key"]: row for row in rows}
    need(len(values) == len(rows) and values.keys() == keys.keys(), f"{context}: unexpected object keys")
    actual = {key for key, row in values.items() if row["strict_eligible"] == "False"}
    need(actual == excluded, f"{context}: unexpected excluded keys")
    need(all(row["strict_eligible"] in ("True", "False") for row in rows), f"{context}: missing eligibility")


def validate_epochs(run, state, keys, excluded):
    rows = csv_rows(run / "validation.csv")
    expected_steps = list(range(STEPS_PER_EPOCH, STEPS_PER_EPOCH * EPOCHS + 1, STEPS_PER_EPOCH))
    need([int(row["step"]) for row in rows] == expected_steps, f"{run}: missing validation epochs")
    by_step = defaultdict(list)
    for row in csv_rows(run / "validation_objects.csv"):
        by_step[int(row["step"])].append(row)
    need(by_step.keys() == set(expected_steps), f"{run}: unexpected per-object validation steps")
    best = None
    for row, step in zip(rows, expected_steps):
        context = f"{run}: validation at {step}"
        items = by_step[step]
        validate_membership(items, keys, excluded, context)
        strict = [item for item in items if item["strict_eligible"] == "True"]
        need(int(row["val_objects"]) == len(items) and int(row["strict_val_objects"]) == len(strict), context)
        compare_measures(row, metric_means(items, VAL_METRICS), context)
        compare_measures(row, {f"strict_{k}": v for k, v in metric_means(strict, VAL_METRICS).items()}, context)
        score = float(row["selection_cd_l1_raw"])
        need(near(score, row["strict_fine_cd_l1_raw"]), f"{context}: selection used a different cohort")
        improved = best is None or score < float(best["selection_cd_l1_raw"])
        need(row["best"] == str(improved), f"{context}: best flag is inconsistent")
        if improved:
            best = row
    need(state["best_step"] == int(best["step"]), f"{run}: selected step is not the validation minimum")
    need(near(state["best_val_cd_l1_raw"], best["selection_cd_l1_raw"]), f"{run}: selected CD disagrees")
    need(near(state["best_val_f_at_0_01"], best["strict_f_at_0_01"]), f"{run}: selected F disagrees")
    return rows


def evaluation_groups(directory, report, keys, excluded):
    objects = csv_rows(directory / "per_object.csv")
    need(report["per_object_sha256"] == digest(directory / "per_object.csv"), f"{directory}: evaluation CSV hash differs")
    need(report["strict_excluded_keys"] == sorted(excluded), f"{directory}: unexpected exclusions in JSON")
    validate_membership(objects, keys, excluded, str(directory))
    need(all(row["category"] == keys[row["object_key"]] and int(row["input_view"]) == 0 for row in objects),
         f"{directory}: category or view disagrees with the manifest")

    for stratum in STRATA:
        is_strict = stratum == "strict"
        by_category_file = "by_category_strict.csv" if is_strict else "by_category.csv"
        categories = csv_rows(directory / by_category_file)
        summary = report["strict_summary" if is_strict else "summary"]
        items = [row for row in objects if row["strict_eligible"] == "True"] if is_strict else objects
        need(summary["objects"] == len(items), f"{directory}: wrong {stratum} count")
        groups = defaultdict(list)
        for item in items:
            groups[item["category"]].append(item)
        need({row["category"] for row in categories} == groups.keys() and len(categories) == len(groups),
             f"{directory}: missing or duplicate {stratum} category")
        for row in categories:
            group = groups[row["category"]]
            need(int(row["objects"]) == len(group), f"{directory}: {row['category']} count disagrees")
            compare_measures(row, metric_means(group), f"{directory}: {stratum}/{row['category']}")
        compare_measures(summary["sample_mean"], metric_means(items), f"{directory}: {stratum} per-object")
        compare_measures(summary["category_macro"], metric_means(categories), f"{directory}: {stratum} category macro")
        yield stratum, summary, categories


def read_evaluations(run, state, settings, keys, excluded):
    run_rows, category_rows, reports = [], [], {}
    for split in EVALUATION_SPLITS:
        directory = run / f"eval-{split}"
        report = read_json(directory / "evaluation.json")
        need(report["split"] == split and report["training_settings"] == settings, f"{directory}: wrong evaluation")
        need((report["variant"], report["input_seed"], report["input_view"]) == (settings["variant"], settings["seed"], 0),
             f"{directory}: unexpected evaluation variant, seed or view")
        need(report["source_sha256"] == settings["source_sha256"], f"{directory}: training and evaluation source differ")
        need(report["selected_step"] == state["best_step"], f"{directory}: evaluation used another selected step")
        reports[split] = report
        for stratum, summary, categories in evaluation_groups(directory, report, keys[split], excluded[split]):
            prefix = {"seed": settings["seed"], "variant": settings["variant"], "split": split, "stratum": stratum}
            for aggregate in AGGREGATIONS:
                run_rows.append({
                    **prefix, "aggregation": aggregate, "objects": summary["objects"],
                    "far_eligible_objects": summary["far_eligible_objects"], **summary[aggregate],
                })
            category_rows.extend({**prefix, **row} for row in categories)
    need(len({report["selected_checkpoint_sha256"] for report in reports.values()}) == 1,
         f"{run}: validation and test used different checkpoints")
    return run_rows, category_rows, reports["test"]


def collect(runs, keys, excluded, hashes):
    run_rows, category_rows, checkpoint_rows, config, curves = [], [], [], {}, {}
    for seed, variant in product(SEEDS, VARIANTS):
        run_id = f"s{seed}-{variant}"
        run = runs / run_id
        info = read_json(run / "run.json")
        settings = info["settings"]
        state = read_json(run / "state.json")
        config[seed, variant] = settings
        need((settings["seed"], settings["variant"]) == (seed, variant), f"{run}: run ID does not match settings")
        need((settings["split_sha256"], settings["overlap_evidence_sha256"]) == hashes, f"{run}: wrong data inputs")
        need(settings["validation_selection"] == "strict_val_cd_l1", f"{run}: wrong model selection")
        need((settings["steps"], state["step"]) == (STEPS_PER_EPOCH * EPOCHS,) * 2, f"{run}: incomplete run")
        need(settings["train_pool_size"] == state["train_unique_seen"] == COUNTS["train"], f"{run}: incomplete train coverage")
        validation = validate_epochs(run, state, keys["val"], excluded["val"])
        train = csv_rows(run / "train_steps.csv")
        need(int(train[-1]["step"]) == state["step"], f"{run}: train log ends early")
        curves[seed, variant] = (train, validation, state)
        summaries, categories, report = read_evaluations(run, state, settings, keys, excluded)
        run_rows.extend(summaries)
        category_rows.extend(categories)
        path = run / state["best_checkpoint"]
        checksum = report["selected_checkpoint_sha256"]
        local = path.is_file()
        if seed == SEEDS[0]:
            need(local, f"{run}: missing the delivered main-seed checkpoint")
        if local:
            need(digest(path) == checksum, f"{run}: checkpoint differs from the evaluated file")
        checkpoint_rows.append({
            "seed": seed, "variant": variant, "best_epoch": state["best_step"] // STEPS_PER_EPOCH,
            "best_step": state["best_step"], "best_val_strict_cd_l1_raw": state["best_val_strict_cd_l1_raw"],
            "best_val_strict_f_at_0_01": state["best_val_f_at_0_01"],
            "best_val_official_cd_l1_raw": state["best_val_official_cd_l1_raw"],
            "best_val_official_f_at_0_01": state["best_val_official_f_at_0_01"],
            "training_steps": state["step"], "unique_train_objects": state["train_unique_seen"],
            "elapsed_seconds_including_validation": state["elapsed_seconds"],
            "median_logged_objects_per_second": statistics.median(float(row["objects_per_second"]) for row in train),
            "max_logged_allocated_mib": max(float(row["peak_cuda_mib"]) for row in train),
            "source_sha256": settings["source_sha256"], "local_checkpoint": str(path.relative_to(runs)) if local else "",
            "evaluated_remote_checkpoint": report["selected_checkpoint"], "checkpoint_sha256": checksum,
        })
    controls = {"variant", "seed", "initial_local_sha256", "initial_shared_sha256"}
    baseline = {key: value for key, value in config[SEEDS[0], "A"].items() if key not in controls}
    for (seed, variant), settings in config.items():
        need({key: value for key, value in settings.items() if key not in controls} == baseline,
             f"s{seed}-{variant}: frozen training settings differ")
        need(settings["initial_shared_sha256"] == config[seed, "A"]["initial_shared_sha256"],
             f"s{seed}-{variant}: initialization differs for shared weights")
        if variant == "C":
            need(settings["initial_local_sha256"] == config[seed, "B"]["initial_local_sha256"],
                 f"s{seed}-C: local initialization differs from B")
    return run_rows, category_rows, checkpoint_rows, curves


def reference_rows(run, keys, excluded, hashes, formal_source):
    provenance = read_json(run / "provenance.json")
    need((provenance["optimizer_steps"], provenance["source"], provenance["upstream_checkpoint_sha256"]) ==
         (0, "upstream", REFERENCE_WEIGHTS_SHA256), f"{run}: wrong public reference provenance")
    need(provenance["source_sha256"] == formal_source, f"{run}: reference used a different evaluator source")
    for split in EVALUATION_SPLITS:
        directory = run / f"eval-{split}"
        report = read_json(directory / "evaluation.json")
        need(all(report[key] == value for key, value in provenance.items()), f"{directory}: provenance differs")
        need((report["split_sha256"], report["overlap_evidence_sha256"]) == hashes, f"{directory}: wrong data inputs")
        need(report["split"] == split and report["input_seed"] == SEEDS[0] and report["input_view"] == 0,
             f"{directory}: unexpected split, seed or view")
        for stratum, summary, _ in evaluation_groups(directory, report, keys[split], excluded[split]):
            for aggregate in AGGREGATIONS:
                yield {
                    "run": run.name, "checkpoint_sha256": REFERENCE_WEIGHTS_SHA256, "input_seed": report["input_seed"],
                    "split": split, "stratum": stratum, "aggregation": aggregate, "objects": summary["objects"],
                    "far_eligible_objects": summary["far_eligible_objects"], **summary[aggregate],
                }


def summarize(rows, key_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in key_fields)].append(row)
    output = []
    for group, items in groups.items():
        need(sorted(row["seed"] for row in items) == list(SEEDS), f"{group}: missing a paired seed")
        summary = {**dict(zip(key_fields, group)), "seeds": len(SEEDS), "objects_per_seed": items[0]["objects"]}
        for metric in METRICS:
            values = [float(row[metric]) for row in items if row[metric] not in (None, "")]
            summary[f"{metric}_mean"] = statistics.fmean(values) if values else None
            summary[f"{metric}_sample_sd"] = statistics.stdev(values) if len(values) > 1 else None
        output.append(summary)
    return output


def paired_rows(rows):
    groups = defaultdict(dict)
    for row in rows:
        keys = (row["seed"], row["split"], row["stratum"], row["aggregation"])
        groups[keys][row["variant"]] = row
    for (seed, split, stratum, aggregation), variants in groups.items():
        for later, earlier in CONTRASTS:
            delta = {metric: variants[later][metric] - variants[earlier][metric] for metric in METRICS}
            yield {"seed": seed, "split": split, "stratum": stratum, "aggregation": aggregation,
                   "contrast": f"{later}-{earlier}", "objects": variants[later]["objects"], **delta}


def plot_categories(plt, output, rows):
    data = {(row["category"], row["variant"]): row for row in rows if row["split"] == "test" and row["stratum"] == "strict"}
    names = CATEGORY_ORDER
    figure, axes = plt.subplots(1, 2, figsize=(11.1, 5), layout="constrained")
    ticks = range(len(names))
    for axis, metric, label in zip(axes, ("cd_l1_x1000", "f_at_0_01_percent"), ("CD-L1 × 1000 ↓", "F-score@0.01 (%) ↑")):
        for offset, variant in zip((-0.22, 0, 0.22), VARIANTS):
            means = [data[name, variant][f"{metric}_mean"] for name in names]
            deviations = [data[name, variant][f"{metric}_sample_sd"] for name in names]
            axis.errorbar(means, [x + offset for x in ticks], xerr=deviations, fmt="o", capsize=3,
                          color=COLORS[variant], markersize=4, label=variant)
        axis.set_yticks(list(ticks), names)
        axis.invert_yaxis()
        axis.set_xlabel(label)
        axis.grid(axis="x", alpha=0.22)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper right")
    figure.suptitle("Strict PCN test by category · mean ± sample SD over seeds 17, 29, 43")
    figure.savefig(output / "category-metrics.png", dpi=180)
    plt.close(figure)


def plot_curves(plt, output, curves):
    figure, axes = plt.subplots(len(SEEDS), 3, figsize=(12, 8.6), sharex="col", layout="constrained")
    for seed, (train_ax, cd_ax, f_ax) in zip(SEEDS, axes):
        for variant in VARIANTS:
            train, val, state = curves[seed, variant]
            color = COLORS[variant]
            by_epoch = defaultdict(list)
            for row in train:
                by_epoch[int(row["epoch"])].append(float(row["loss_raw"]))
            epochs = sorted(by_epoch)
            train_ax.plot(epochs, [statistics.fmean(by_epoch[epoch]) for epoch in epochs],
                          color=color, label=variant, marker=".", markersize=4)
            selected = state["best_step"] // STEPS_PER_EPOCH
            for axis, name in ((cd_ax, "fine_cd_l1_x1000"), (f_ax, "f_at_0_01_percent")):
                official = [float(row[name]) for row in val]
                strict = [float(row[f"strict_{name}"]) for row in val]
                axis.plot(epochs, official, color=color, linestyle="--", alpha=0.42)
                axis.plot(epochs, strict, color=color, marker=".", markersize=4)
                axis.scatter(selected, strict[selected - 1], color=color, marker="*", s=72, zorder=4)
        train_ax.set_ylabel(f"Seed {seed}")
        for axis in (train_ax, cd_ax, f_ax):
            axis.grid(alpha=0.2)
            axis.spines[["right", "top"]].set_visible(False)
            axis.set_xticks(range(1, EPOCHS + 1))
    for axis, title in zip(axes[0], ("Training loss · logged batch means",
                                    "Validation CD-L1 × 1000 ↓", "Validation F@0.01 (%) ↑")):
        axis.set_title(title, fontsize=10)
    for axis in axes[-1]:
        axis.set_xlabel("Epoch")
    axes[0, 0].legend(frameon=False, ncols=3)
    figure.suptitle("PCN fine-tuning · solid strict (797) · dashed official (800) · ★ selected by strict CD-L1")
    figure.savefig(output / "training-validation-curves.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path, help="Archive containing data/ and runs/s{seed}-{variant}/")
    args = parser.parse_args()
    root = args.artifact_root
    keys, excluded, hashes, exclusions = load_splits(root / "data")
    runs, categories, checkpoints, curves = collect(root / "runs", keys, excluded, hashes)
    reference = list(reference_rows(root / "runs" / REFERENCE_RUN, keys, excluded, hashes, checkpoints[0]["source_sha256"]))
    across = summarize(runs, ("split", "stratum", "aggregation", "variant"))
    category_across = summarize(categories, ("split", "stratum", "category", "taxonomy_id", "variant"))
    paired = list(paired_rows(runs))
    tables = root / "tables"
    figures = root / "figures"
    for directory in (figures, tables):
        directory.mkdir(parents=True, exist_ok=True)
    save_csv(root / "data" / "split-objects.csv", list(manifests(keys, excluded)))
    save_csv(root / "data" / "holdout-exclusions.csv", exclusions)
    save_csv(tables / "per-seed.csv", runs)
    save_csv(tables / "per-category-per-seed.csv", categories)
    save_csv(tables / "across-seeds.csv", across)
    save_csv(tables / "per-category-across-seeds.csv", category_across)
    save_csv(tables / "paired-per-seed.csv", paired)
    save_csv(tables / "paired-across-seeds.csv", summarize(paired, ("split", "stratum", "aggregation", "contrast")))
    save_csv(tables / "checkpoints.csv", checkpoints)
    save_csv(tables / "public-weight-reference.csv", reference)

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plot_categories(plt, figures, category_across)
    plot_curves(plt, figures, curves)
    print(f"Verified {len(checkpoints)} paired runs and wrote tables and figures in {root}")


if __name__ == "__main__":
    main()
