"""Rank on strict validation, lock six paired test streams, and verify their results."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import fmean, stdev
import shlex
import sys
import tempfile

import numpy as np

from pcn_experiment.data import CATEGORIES, PCNSplits
from pcn_experiment.runtime import sha256_file, write_json
from pcn_refine.formal_protocol import (
    ABLATION_ID, ABLATION_REGISTRATION_SHA256, AUDIT_SHA256, EVALUATION_SCHEMA, IDENTITY_FIELDS, LOCK_PATH, LOCK_SCHEMA,
    PRECISION,
    PREREGISTRATION_SHA256, REGISTRATION_SHA256, SECONDARY_REGISTRATION_SHA256, SEEDS, SPLIT_SHA256,
    STRICT_TARGET, TRAIN_OBJECTS, WEIGHTS_SHA256,
    below, evaluator_files, evaluator_source, locked_modes, read_lock, recipe_id, utc_now, utc_time,
)
from build_pcn_results import (
    CATEGORY_ORDER, csv_rows, evaluation_groups, metric_means, near, need, read_json, save_csv,
    validate_membership,
)


FOCUS = ("cd_l1_x1000", "f_at_0_01_percent", "input_fidelity_x1000", "far_recall_at_0_01")
PRIMARY = FOCUS[:2]
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261125
LEGACY_PRIOR_VAL_SHA256 = "7ce981e7545dd271ebd250a18c3e074ba34efb357058d21f2621e0c2473a35b7"


def stats(splits, split):
    return {record.key: CATEGORIES[record.taxonomy] for record in splits.records[split]}, splits.overlap_keys[split]


def validate_evaluation(directory, splits, split, seed, mode, *, legacy=False):
    path = directory / "evaluation.json"
    report = read_json(path)
    common = {
        "split": split, "input_seed": seed, "input_view": 0, "precision": PRECISION,
        "frozen_pcn_sha256": WEIGHTS_SHA256, "split_sha256": SPLIT_SHA256,
        "overlap_evidence_sha256": AUDIT_SHA256,
    }
    need(all(report[key] == value for key, value in common.items()), f"{directory}: wrong evaluation protocol")
    if legacy:
        need(mode == "prior" and split == "val" and report["variant"] == mode and report["nfe"] == 0
             and report["per_object_sha256"] == LEGACY_PRIOR_VAL_SHA256,
             f"{directory}: expected pinned archived-Q validation parity")
        report = {
            **report, "mode": "prior", "configuration_id": None, "gain": None, "knn_chunk": 1024,
        }
    else:
        start = directory / "evaluation-start.json"
        need(report["schema"] == EVALUATION_SCHEMA and report["mode"] == mode
             and report["start_receipt_sha256"] == sha256_file(start), f"{directory}: evaluation without matching start")
        need(all(report[key] == value for key, value in read_json(start).items()),
             f"{directory}: evaluation disagrees with its start receipt")
        need(utc_time(report["started_utc"]) <= utc_time(report["finished_utc"]) <= utc_now(),
             f"{directory}: invalid evaluation times")
    keys, excluded = stats(splits, split)
    grouped = dict((cohort, (summary, by_category)) for cohort, summary, by_category
                   in evaluation_groups(directory, report, keys, excluded))
    rows = {row["object_key"]: row for row in csv_rows(directory / "per_object.csv")}
    for key, row in rows.items():
        valid, far, hits = (int(row[field]) for field in (
            "valid_input_count", "far_gt_count", "far_recalled_gt_count",
        ))
        need(key == f"{row['taxonomy_id']}/{row['model_id']}" and 0 < valid <= 2048 and 0 <= hits <= far <= 16384,
             f"{directory}: invalid object identity or point counts for {key}")
        need(near(row["far_recall_at_0_01"] or None, hits / far if far else None),
             f"{directory}: invalid far recall for {key}")
        need(all(isfinite(float(row[name])) and float(row[name]) >= 0 for name in PRIMARY),
             f"{directory}: invalid primary metrics for {key}")
    for cohort, (summary, by_category) in grouped.items():
        eligible = [row for row in rows.values() if cohort == "official" or row["strict_eligible"] == "True"]
        far_counts = {cat: sum(row["category"] == cat and int(row["far_gt_count"]) > 0 for row in eligible)
                      for cat in CATEGORY_ORDER}
        need(summary["far_eligible_objects"] == sum(far_counts.values())
             and summary["far_eligible_categories"] == sum(val > 0 for val in far_counts.values())
             and all(int(row["far_eligible_objects"]) == far_counts[row["category"]] for row in by_category),
             f"{directory}: {cohort} far recall denominators differ")
    return {"report": report, "rows": rows, "groups": grouped, "directory": directory,
            "report_sha256": sha256_file(path)}


def same_inputs(left, right):
    first, second = left["report"], right["report"]
    fields = ("knn_backend", "knn_chunk", "batch_size", "precision")
    need(all(first[field] == second[field] for field in fields), "Paired scoring settings differ")
    need(first["environment"]["device_type"] == second["environment"]["device_type"]
         and first["environment"]["device_name"] == second["environment"]["device_name"],
         "Paired evaluations use different device types")
    need(first.get("data_root", second.get("data_root")) == second.get("data_root", first.get("data_root")),
         "Paired evaluations use different data directories")
    if "sampled_input_sha256" in first and "sampled_input_sha256" in second:
        need(first["sampled_input_sha256"] == second["sampled_input_sha256"], "Sampled inputs differ")
    fields = ("strict_eligible", "valid_input_count", "far_gt_count")
    need(left["rows"].keys() == right["rows"].keys()
         and all(all(row[field] == right["rows"][key][field] for field in fields)
                 for key, row in left["rows"].items()), "Paired object eligibility or point counts differ")


def verify_far_audit(result, prior):
    report = result["report"]["far_hit_audit"]
    directory = result["directory"]
    csv_path, npz_path = directory / "far-hit-audit.csv", directory / "far-hit-bitsets.npz"
    need(sha256_file(csv_path) == report["audit_csv_sha256"] and sha256_file(npz_path) == report["bits_archive_sha256"],
         f"{directory}: far evidence hashes differ")
    rows = csv_rows(csv_path)
    keys = list(result["rows"])
    slots = 16_384
    need(len(rows) == report["objects"] == len(keys) and report["gt_slots_per_object"] == slots
         and report["all_frozen_coordinates_bitwise_equal"] is True and report["bitorder"] == "little",
         f"{directory}: invalid far evidence metadata")
    with np.load(npz_path, allow_pickle=False) as archive:
        need(archive["object_keys"].tolist() == keys and [row["object_key"] for row in rows] == keys,
             f"{directory}: far evidence uses different objects or order")
        masks = [archive[name] for name in ("far_gt", "prior_hit", "secondary_hit")]
    need(all(mask.shape == (len(keys), slots // 8) and mask.dtype == np.uint8 for mask in masks),
         f"{directory}: far evidence is not packed uint8 per-slot data")
    far, original, gated = masks
    need(not (original & ~far).any() and not (gated & ~far).any(), f"{directory}: hits exist outside far GT")
    fields = ("far_gt_count", "prior_far_hits", "secondary_far_hits", "lost_prior_far_hits", "new_far_hits")
    populations = (far, original, gated, original & ~gated, gated & ~original)
    counts = np.stack([np.unpackbits(mask, axis=1, bitorder="little").sum(axis=1) for mask in populations], axis=1)
    for index, row in enumerate(rows):
        key = keys[index]
        original_row, current_row = prior["rows"][key], result["rows"][key]
        need([int(row[field]) for field in fields] == counts[index].tolist()
             and 0 <= int(row["frozen_prior_slots"]) <= slots
             and row["strict_eligible"] == current_row["strict_eligible"]
             and row["far_gt_count"] == original_row["far_gt_count"] == current_row["far_gt_count"]
             and row["prior_far_hits"] == original_row["far_recalled_gt_count"]
             and row["secondary_far_hits"] == current_row["far_recalled_gt_count"],
             f"{directory}: far bitsets, audit and paired scores disagree for {key}")
    summaries = {}
    for cohort in ("strict", "official"):
        eligible = [index for index, row in enumerate(rows) if cohort == "official" or row["strict_eligible"] == "True"]
        population = counts[eligible, :]
        summaries[cohort] = {
            "objects": len(eligible), "objects_with_prior_hit": int((population[:, 1] > 0).sum()),
            "objects_with_lost_prior_far_hit": int((population[:, 3] > 0).sum()),
            "frozen_prior_slots": sum(int(rows[index]["frozen_prior_slots"]) for index in eligible),
            **{field: int(population[:, index].sum()) for index, field in enumerate(fields)},
        }
    need(all(report[field] == summaries["official"][field] for field in (
        "objects_with_lost_prior_far_hit", "lost_prior_far_hits",
    )), f"{directory}: far preservation summary disagrees")
    return {"bitsets_sha256": report["bits_archive_sha256"], "audit_csv_sha256": report["audit_csv_sha256"], **summaries}


def require_recorded_validation(run, spec, state, splits):
    """Independently select the earliest minimum of recorded strict object-mean CD."""
    validation = csv_rows(run / "validation.csv")
    validation = [row for row in validation if int(row["step"]) > 0]
    numbers = [int(row["step"]) for row in validation]
    need(numbers and numbers == sorted(set(numbers)) and numbers[-1] <= state["step"],
         f"{run}: invalid validation steps")
    keys, excluded = stats(splits, "val")
    objects = defaultdict(list)
    for row in csv_rows(run / "validation_objects.csv"):
        objects[int(row["step"])].append(row)
    need(set(numbers) == objects.keys(), f"{run}: incomplete per-object validation history")
    steps_per_epoch = spec["steps_per_epoch"]
    eligible_steps = set(range(steps_per_epoch, state["step"] + 1, steps_per_epoch))
    need(eligible_steps and eligible_steps.issubset(numbers), f"{run}: missing complete-epoch validation")
    eligible = []
    for row in validation:
        step = int(row["step"])
        group = objects[step]
        validate_membership(group, keys, excluded, f"{run}: validation at {step}")
        need(all(item["taxonomy_id"] == item["object_key"].split("/", 1)[0] for item in group),
             f"{run}: validation category mismatch at step {step}")
        strict = [item for item in group if item["strict_eligible"] == "True"]
        score = metric_means(strict, ("fine_cd_l1_raw",))["fine_cd_l1_raw"]
        need(isfinite(score) and near(row["strict_fine_cd_l1_raw"], score)
             and int(row["val_objects"]) == len(group) and int(row["strict_val_objects"]) == len(strict),
             f"{run}: summary differs from strict object scores at step {step}")
        if step in eligible_steps:
            eligible.append({**row, "recomputed_strict_fine_cd_l1_raw": score})
    return min(eligible, key=lambda row: (row["recomputed_strict_fine_cd_l1_raw"], int(row["step"])))

def verify_snapshot(snapshot, expected_files):
    manifest = snapshot / "SHA256SUMS"
    digest = sha256_file(manifest)
    need(digest == snapshot.name, f"{snapshot}: source manifest hash differs from snapshot name")
    files = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        checksum, name = line.split(maxsplit=1)
        files[Path(name.removeprefix("*")).as_posix()] = checksum
    need(all(files.get(name) == checksum and sha256_file(below(snapshot, name)) == checksum
             for name, checksum in expected_files.items()), f"{snapshot}: a verified source file differs")
    return digest


def training_launches(root, run, spec):
    launches = []
    successful_sources = {}
    for argv in sorted((root / "status").glob("train-*/attempt-*/argv.txt")):
        command = shlex.split(argv.read_text(encoding="utf-8"))
        if "--output" not in command or Path(command[command.index("--output") + 1]).resolve() != run:
            continue
        attempt = argv.parent
        if not (attempt / "exit.tsv").is_file():
            continue
        _, stopped, code = (attempt / "exit.tsv").read_text(encoding="utf-8").strip().split("\t")
        if code != "0":
            continue
        _, submitted, gpu, source = (attempt / "submit.tsv").read_text(encoding="utf-8").strip().split("\t")
        snapshot = Path(source).resolve()
        need(snapshot.parent == root / "source", f"{attempt}: training snapshot lies outside the round")
        if snapshot not in successful_sources:
            modules = ["model.py", "objective.py", "runtime.py", "train.py"]
            if (snapshot / "pcn_refine/measured_surface.py").is_file():
                modules.insert(0, "measured_surface.py")
            digest = hashlib.sha256()
            files = {}
            for name in modules:
                relative = f"pcn_refine/{name}"
                raw = (snapshot / relative).read_bytes()
                digest.update(name.encode("utf-8"))
                digest.update(raw)
                files[relative] = hashlib.sha256(raw).hexdigest()
            need(digest.hexdigest() == spec["training_source_sha256"], f"{attempt}: actual training code disagrees")
            successful_sources[snapshot] = verify_snapshot(snapshot, files)
        saved = (attempt / "source-manifest.sha256").read_text(encoding="utf-8").split()[0]
        need(saved == successful_sources[snapshot], f"{attempt}: runner did not use the same source manifest")
        launches.append({
            "status_path": str(attempt.relative_to(root)), "gpu": gpu, "submitted_utc": submitted,
            "exit_utc": stopped, "source_snapshot": str(snapshot.relative_to(root)), "manifest_sha256": saved,
            "receipts_sha256": {name: sha256_file(attempt / name)
                                for name in ("argv.txt", "submit.tsv", "start.tsv", "exit.tsv", "source-manifest.sha256")},
        })
    need(launches, f"{run}: no successful training launch receipt in this round")
    return launches



def validate_training(root, result, splits):
    report = result["report"]
    run = Path(report["run"]).resolve()
    need(run.is_relative_to(root / "runs"), f"{run}: training run lies outside this round")
    from pcn_refine.runtime import MODEL_VERSION

    spec = read_json(run / "run.json")["settings"]
    state = read_json(run / "state.json")
    epochs, completed_steps = report["training_epochs_completed"], report["training_steps_completed"]
    presented = TRAIN_OBJECTS * epochs
    batch_size = spec["batch_size"]
    winner = require_recorded_validation(run, spec, state, splits)
    chosen_step = int(winner["step"])
    checkpoint = run / f"checkpoints/step-{chosen_step:08d}.pt"
    training_steps = csv_rows(run / "train_steps.csv")
    need(len(training_steps) > 1, f"{run}: training log is missing full-data evidence")
    final = training_steps[-1]
    need(
        (spec["variant"], spec["seed"], spec["regime"]) == (report["variant"], report["input_seed"], "full")
        and spec["split_sha256"] == SPLIT_SHA256 and spec["overlap_evidence_sha256"] == AUDIT_SHA256
        and spec["steps_per_epoch"] == ceil(TRAIN_OBJECTS / batch_size)
        and spec["model_version"] == MODEL_VERSION
        and epochs == spec["epochs"] and epochs >= 1 and spec["training_objects"] == TRAIN_OBJECTS
        and spec["frozen_pcn_sha256"] == WEIGHTS_SHA256 and report["training_settings"] == spec
        and report["training_source_sha256"] == spec["training_source_sha256"]
        and int(final["step"]) == completed_steps and int(final["train_objects_presented"]) == presented
        and all(isfinite(float(row["cfm_mse"])) for row in training_steps)
        and any(float(row["cfm_mse"]) > 0 for row in training_steps)
        and state["train_objects_presented"] == presented and state["training_unique_objects_seen"] == TRAIN_OBJECTS
        and state["step"] == spec["total_steps"] == completed_steps == spec["steps_per_epoch"] * epochs
        and report["training_objects_presented"] == presented and report["training_unique_objects_seen"] == TRAIN_OBJECTS,
        f"{run}: training metadata does not show completed full-data training",
    )
    need(checkpoint == Path(report["selected_checkpoint"]).resolve()
         and report["selected_step"] == chosen_step
         and report["checkpoint_training_unique_objects_seen"] == TRAIN_OBJECTS
         and report["selected_checkpoint_sha256"] == sha256_file(checkpoint),
         f"{run}: candidate did not use the training run's selected checkpoint")
    files = ("run.json", "state.json", "validation.csv", "validation_objects.csv", "train_steps.csv")
    return {
        "run": str(run.relative_to(root)), "checkpoint": str(checkpoint.relative_to(root)),
        "checkpoint_sha256": report["selected_checkpoint_sha256"],
        "trained_steps": completed_steps, "trained_epochs": epochs,
        "train_objects_presented": presented, "train_unique_objects": TRAIN_OBJECTS,
        "training_settings": spec, "strict_weight_selection": winner,
        "training_launches": training_launches(root, run, spec),
        "training_receipts_sha256": {name: sha256_file(run / name) for name in files},
    }


def validation_directory(root, value):
    path = below(root, value)
    need(path.is_relative_to(root / "validation"), f"Expected a directory inside this round's validation: {value}")
    return path


def seed_paths(mapping):
    need(set(mapping) == {str(seed) for seed in SEEDS}, "Each configuration must contain seeds 17, 29 and 43")
    return [(seed, mapping[str(seed)]) for seed in SEEDS]


def validation_flow(root, splits, mapping, mode, configuration_id):
    results = {}
    source = evaluator_source()
    for seed, name in seed_paths(mapping):
        result = validate_evaluation(validation_directory(root, name), splits, "val", seed, mode)
        report = result["report"]
        need(report["configuration_id"] == configuration_id and report["nfe"] > 0
             and report["evaluator_source_sha256"] == source,
             f"{name}: unexpected solver or scoring source")
        results[seed] = result
    return results


def validation_rank(root, splits, spec, prereg, registration):
    paired_prior = {}
    prereg_time = max(utc_time(prereg["preregistered_utc"]), utc_time(registration["registered_utc"]))
    for seed, name in seed_paths(spec["prior_validation"]):
        directory = validation_directory(root, name)
        legacy = not (directory / "evaluation-start.json").exists()
        result = validate_evaluation(directory, splits, "val", seed, "prior", legacy=legacy)
        report = result["report"]
        need(report["per_object_sha256"] == LEGACY_PRIOR_VAL_SHA256 and report["nfe"] == 0
             and report["selected_step"] == 0 and report["selected_checkpoint_sha256"] == WEIGHTS_SHA256,
             f"{name}: Q did not reproduce the pinned legacy validation scores")
        paired_prior[seed] = result

    configurations = []
    training_by_run = {}
    for item in spec["configurations"]:
        name = recipe_id(item["id"])
        need(all(entry["id"] != name for entry in configurations), f"Repeated configuration ID {name}")
        flow = validation_flow(root, splits, item["validation"], "flow", name)
        training, recipes = {}, set()
        for seed, result in flow.items():
            same_inputs(paired_prior[seed], result)
            report = result["report"]
            need(utc_time(report["started_utc"]) >= prereg_time and isfinite(report["gain"]) and report["gain"] > 0,
                 f"{name}: unexpected scoring time or gain")
            checkpoint = report["selected_checkpoint_sha256"]
            training_key = (report["run"], checkpoint)
            if training_key not in training_by_run:
                training_by_run[training_key] = validate_training(root, result, splits)
            training[seed] = training_by_run[training_key]
            recipes.add((report["variant"], report["nfe"], report["gain"]))
        need(len(recipes) == 1, f"{name}: recipes differ across seeds")
        variant, nfe, gain = recipes.pop()
        need(variant != "velocity", "The velocity-only ablation is separate from primary recipe selection")
        parameters = [
            {key: value for key, value in train["training_settings"].items() if key not in ("seed",)}
            for train in training.values()
        ]
        need(all(param == parameters[0] for param in parameters[1:]), f"{name}: training recipes differ across seeds")
        prior_macro = macro_over_seeds(paired_prior, "strict")
        macro = macro_over_seeds(flow, "strict")
        delta = difference(macro, prior_macro)
        entry = {
            "id": name, "variant": variant, "nfe": nfe, "gain": gain,
            "strict_validation_macro": macro, "strict_validation_flow_minus_q": delta,
            "strict_validation_joint_win": joint_win(delta),
            "validation": {seed: validation_receipt(root, item) for seed, item in flow.items()},
            "training": training,
        }
        configurations.append(entry)
    need(configurations, "List at least one completed three-seed configuration")
    configurations.sort(key=lambda row: (
        not row["strict_validation_joint_win"], row["strict_validation_macro"][PRIMARY[0]],
        -row["strict_validation_macro"][PRIMARY[1]], row["nfe"], row["id"],
    ))
    return configurations, paired_prior


def validation_receipt(root, result):
    directory, report = result["directory"], result["report"]
    receipt = {
        "directory": str(directory.relative_to(root)), "evaluation_sha256": result["report_sha256"],
        "per_object_sha256": report["per_object_sha256"],
    }
    if "finished_utc" in report:
        receipt["evaluation_snapshot_manifest_sha256"] = report["evaluation_snapshot_manifest_sha256"]
        receipt["finished_utc"] = report["finished_utc"]
        receipt["started_utc"] = report["started_utc"]
    else:
        receipt["legacy"] = True
        receipt["evaluation_file_mtime_utc"] = datetime.fromtimestamp(
            (directory / "evaluation.json").stat().st_mtime, tz=timezone.utc,
        ).isoformat()
    return receipt


def macro_over_seeds(results, cohort):
    return {metric: fmean(item["groups"][cohort][0]["category_macro"][metric] for item in results.values())
            for metric in FOCUS}


def difference(left, right):
    return {metric: left[metric] - right[metric] if left[metric] is not None and right[metric] is not None else None
            for metric in FOCUS}


def joint_win(delta):
    return delta[PRIMARY[0]] < 0 and delta[PRIMARY[1]] > 0


def durable_create(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".selection-lock.", delete=False,
                                     encoding="utf-8") as stream:
        pending = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            pending.chmod(0o440)
            os.link(pending, path)
        finally:
            pending.unlink()


def test_target(report, seed, training, data_root):
    identifier = report["configuration_id"] or "prior"
    return {
        **{field: report[field] for field in IDENTITY_FIELDS},
        "output": f"test/{identifier}-s{seed}", "run": training.get("run"), "checkpoint": training.get("checkpoint"),
        "training_receipts_sha256": training.get("training_receipts_sha256", {}),
        "data_root": report.get("data_root") or data_root,
        "device_type": report["environment"]["device_type"], "device_name": report["environment"]["device_name"],
    }


def verified_ablation(args, splits, prior, registration):
    root = args.round_root
    results = validation_flow(root, splits, read_json(args.ablation_validation), "ablation", ABLATION_ID)
    registered = utc_time(registration["registered_utc"])
    training = {}
    for seed, item in results.items():
        same_inputs(prior[seed], item)
        report = item["report"]
        spec = report["training_settings"]
        need(utc_time(report["started_utc"]) >= registered
             and (report["variant"], report["nfe"], report["gain"]) == ("velocity", 4, 1.0)
             and spec["endpoint_weight"] == 0 and spec["surface_weight"] == 0,
             f"Seed {seed}: ablation uses an auxiliary objective, wrong solver or pre-registration scoring")
        training[seed] = validate_training(root, item, splits)
    recipes = [{key: value for key, value in run["training_settings"].items() if key != "seed"}
               for run in training.values()]
    need(all(recipe == recipes[0] for recipe in recipes[1:]), "Velocity ablation training differs across seeds")
    macro = macro_over_seeds(results, "strict")
    return results, training, {
        "registration": {"sha256": ABLATION_REGISTRATION_SHA256, **registration},
        "configuration_id": ABLATION_ID, "validation_spec_sha256": sha256_file(args.ablation_validation),
        "strict_validation_macro": macro,
        "strict_validation_ablation_minus_q": difference(macro, macro_over_seeds(prior, "strict")),
        "validation": {seed: validation_receipt(root, item) for seed, item in results.items()},
        "training": training,
    }


def lock_selection(args, splits, prereg, registration, secondary_registration, ablation_registration,
                   configurations, prior):
    root = args.round_root
    selected = configurations[0]
    lock_path = root / LOCK_PATH
    need(not lock_path.exists(), f"Selection already locked at {lock_path}")
    test = root / "test"
    need(not test.exists() or (test.is_dir() and not any(test.iterdir())),
         "The current round already contains test outputs or attempts")
    zero_mapping = read_json(args.zero_velocity_validation)
    zero = validation_flow(root, splits, zero_mapping, "zero_velocity", selected["id"])
    secondary_id = recipe_id(f"{selected['id']}-far-preserving")
    secondary = validation_flow(root, splits, read_json(args.secondary_validation), "secondary", secondary_id)
    secondary_macro = macro_over_seeds(secondary, "strict")
    secondary_delta = difference(secondary_macro, macro_over_seeds(prior, "strict"))
    ablation, ablation_training, ablation_receipt = verified_ablation(args, splits, prior, ablation_registration)
    targets, zero_receipts, secondary_receipts, evaluated_secondary = {}, {}, {}, {}
    secondary_registered = utc_time(secondary_registration["registered_utc"])
    validation_snapshots = {candidate["evaluation_snapshot_manifest_sha256"]
                            for run in configurations for candidate in run["validation"].values()}
    for seed in SEEDS:
        q = prior[seed]
        z = zero[seed]
        candidate = validate_evaluation(
            below(root, selected["validation"][seed]["directory"]), splits, "val", seed, "flow",
        )
        need(candidate["report_sha256"] == selected["validation"][seed]["evaluation_sha256"],
             f"Seed {seed}: validation evidence changed while locking")
        basic = ("variant", "configuration_id", "input_seed", "input_view", "nfe", "selected_step",
                 "selected_checkpoint_sha256")
        same_inputs(candidate, z)
        same_inputs(q, z)
        zreport, candidate_report = z["report"], candidate["report"]
        actual_parity = zreport["zero_velocity_parity"]
        need(zreport["gain"] == 0 and actual_parity["bitwise_equal"] and actual_parity["objects"] == 800
             and all(zreport[field] == candidate_report[field] for field in basic)
             and zreport["per_object_sha256"] == q["report"]["per_object_sha256"],
             f"Seed {seed}: zero-velocity solver did not reproduce frozen Q")
        zero_receipts[seed] = {**validation_receipt(root, z), **actual_parity}
        companion = secondary[seed]
        same_inputs(candidate, companion)
        same_inputs(q, companion)
        companion_report = companion["report"]
        need(utc_time(companion_report["started_utc"]) >= secondary_registered and all(
            companion_report[field] == candidate_report[field] for field in (*basic, "gain") if field != "configuration_id"
        ), f"Seed {seed}: secondary differs from the primary checkpoint/solver or preceded registration")
        secondary_receipts[seed] = {
            **validation_receipt(root, companion), **verify_far_audit(companion, q),
        }
        validation_snapshots.update((zreport["evaluation_snapshot_manifest_sha256"],
                                     companion_report["evaluation_snapshot_manifest_sha256"]))
        evaluated_secondary[seed] = companion_report
        ablation_report = ablation[seed]["report"]
        validation_snapshots.add(ablation_report["evaluation_snapshot_manifest_sha256"])
        targets[f"prior-s{seed}"] = test_target(q["report"], seed, {}, candidate_report["data_root"])
        targets[f"flow-s{seed}"] = test_target(candidate_report, seed, selected["training"][seed], None)
        targets[f"ablation-s{seed}"] = test_target(ablation_report, seed, ablation_training[seed], None)
    contains_original_hits = all(receipt["official"]["lost_prior_far_hits"] == 0
                                 for receipt in secondary_receipts.values())
    secondary_admitted = contains_original_hits and joint_win(secondary_delta)
    if secondary_admitted:
        for seed, companion in evaluated_secondary.items():
            targets[f"secondary-s{seed}"] = test_target(companion, seed, selected["training"][seed], None)
    need(len({target["output"] for target in targets.values()}) == len(targets), "Test target directories collide")
    need(len(validation_snapshots) == 1, "Selected validation streams ran on different exact source snapshots")
    snapshot_sha = validation_snapshots.pop()
    evaluated_files = evaluator_files()
    if snapshot_sha is not None:
        verify_snapshot(below(root, f"source/{snapshot_sha}"), evaluated_files)
    locked = {
        "schema": LOCK_SCHEMA, "locked_utc": utc_now().isoformat(), "paired_seeds": list(SEEDS),
        "preregistration": {"sha256": PREREGISTRATION_SHA256, **prereg},
        "candidate_registration": {"sha256": REGISTRATION_SHA256, **registration},
        "evaluator_source_sha256": evaluator_source(), "evaluator_file_sha256": evaluated_files,
        "evaluation_snapshot_manifest_sha256": snapshot_sha,
        "selection_tool_sha256": sha256_file(Path(__file__)),
        "validation_spec_sha256": sha256_file(args.spec), "zero_velocity_spec_sha256": sha256_file(args.zero_velocity_validation),
        "split_sha256": splits.sha256, "overlap_evidence_sha256": splits.overlap_evidence_sha256,
        "frozen_pcn_sha256": WEIGHTS_SHA256, "fixed_strict_targets": STRICT_TARGET,
        "selection_scope": (
            "This round had an empty test output directory at selection. The formal evaluator "
            "requires this lock before it can construct and score a test dataset. Underlying PCN "
            "files and previously archived test results exist outside this round."
        ),
        "selected_configuration_id": selected["id"], "configurations_ranked": configurations,
        "validation_prior": {seed: validation_receipt(root, item) for seed, item in prior.items()},
        "strict_validation_prior_macro": macro_over_seeds(prior, "strict"),
        "validation_zero_velocity": zero_receipts, "test_targets": targets, "velocity_ablation": ablation_receipt,
        "far_secondary": {
            "registration": {"sha256": SECONDARY_REGISTRATION_SHA256, **secondary_registration},
            "validation_spec_sha256": sha256_file(args.secondary_validation),
            "configuration_id": secondary_id, "admitted": secondary_admitted,
            "contains_original_far_hits": contains_original_hits,
            "strict_validation_macro": secondary_macro, "strict_validation_secondary_minus_q": secondary_delta,
            "strict_validation_joint_win": joint_win(secondary_delta), "validation": secondary_receipts,
        },
    }
    durable_create(lock_path, locked)
    print(f"Locked {selected['id']} at {lock_path}\nSHA-256 {sha256_file(lock_path)}")
    print(f"Far-preserving companion admitted: {secondary_admitted}")


def paired_bootstrap(prior, flow, cohort):
    """Generate a paired percentile interval over objects, conditional on the fixed seeds."""
    random = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.zeros((BOOTSTRAP_REPLICATES, len(PRIMARY)))
    objects = prior[SEEDS[0]]["rows"]
    for category in CATEGORY_ORDER:
        keys = sorted(key for key, row in objects.items() if row["category"] == category
                      and (cohort == "official" or row["strict_eligible"] == "True"))
        delta = np.array([
            [fmean(float(flow[seed]["rows"][key][metric]) - float(prior[seed]["rows"][key][metric])
                   for seed in SEEDS) for metric in PRIMARY]
            for key in keys
        ])
        # Keep the pair and both metric values together, with one index across all seeds.
        draws += delta[random.integers(len(keys), size=(BOOTSTRAP_REPLICATES, len(keys)))].mean(axis=1)
    bounds = np.percentile(draws / len(CATEGORY_ORDER), [2.5, 97.5], axis=0)
    return {metric: {"lower_95": float(bounds[0, idx]), "upper_95": float(bounds[1, idx])}
            for idx, metric in enumerate(PRIMARY)}


def flatten_delta(cohort, aggregation, seed, q, flow, *, category=None, taxonomy=None):
    original, refined = ({metric: float(row[metric]) if row[metric] not in (None, "") else None for metric in FOCUS}
                         for row in (q, flow))
    prefix = {
        "cohort": cohort, "aggregation": aggregation, "seed": seed,
        "taxonomy_id": taxonomy, "category": category,
        "objects": int(q["objects"]), "far_eligible_objects": int(q["far_eligible_objects"]),
    }
    delta = difference(refined, original)
    scores = {}
    for label, metrics in (("q", original), ("flow", refined), ("flow_minus_q", delta)):
        scores.update({f"{label}_{metric}": value for metric, value in metrics.items()})
    return {**prefix, **scores}


def paired_tables(prior, flow):
    seed_table, class_table = [], []
    values = {}
    for cohort in ("strict", "official"):
        for seed in SEEDS:
            baseline, q_categories = prior[seed]["groups"][cohort]
            candidate, flow_categories = flow[seed]["groups"][cohort]
            for aggregation in ("category_macro", "sample_mean"):
                q = {**baseline, **baseline[aggregation]}
                refined = {**candidate, **candidate[aggregation]}
                seed_table.append(flatten_delta(cohort, aggregation, seed, q, refined))
            by_taxonomy = {row["taxonomy_id"]: row for row in flow_categories}
            for q in q_categories:
                tax = q["taxonomy_id"]
                class_table.append(flatten_delta(
                    cohort, "per_class", seed, q, by_taxonomy[tax], category=q["category"], taxonomy=tax,
                ))
        relevant = [row for row in seed_table if row["cohort"] == cohort and row["aggregation"] == "category_macro"]
        q, refined = macro_over_seeds(prior, cohort), macro_over_seeds(flow, cohort)
        values[cohort] = {
            "objects_per_seed": relevant[0]["objects"], "category_macro_q": q, "category_macro_flow": refined,
            "category_macro_flow_minus_q": difference(refined, q),
            "sample_sd_paired_seed_delta": {
                metric: stdev(row[f"flow_minus_q_{metric}"] for row in relevant) for metric in FOCUS
            },
            "paired_bootstrap": paired_bootstrap(prior, flow, cohort),
        }
    classes = defaultdict(list)
    for row in class_table:
        classes[row["cohort"], row["taxonomy_id"]].append(row)
    for items in classes.values():
        shared = items[0]
        combined = {key: value for key, value in shared.items() if not key.startswith(("q_", "flow_"))}
        combined["seed"] = "mean"
        for field in shared.keys() - combined.keys():
            vals = [row[field] for row in items if row[field] is not None]
            combined[field] = fmean(vals) if vals else None
        class_table.append(combined)
    return seed_table, class_table, values


def locked_comparison(output, results, mode):
    seeds, classes, values = paired_tables(results["prior"], results[mode])
    for table_name, table in (("seed", seeds), ("category", classes)):
        save_csv(output / f"{mode}-test-by-{table_name}.csv", [
            {key.replace("flow_", f"{mode}_"): value for key, value in row.items()} for row in table
        ])
    return {
        "cohorts": {
            cohort: {key.replace("flow", mode): val for key, val in summary.items()}
            for cohort, summary in values.items()
        },
        "strict_paired_directions_met": joint_win(values["strict"]["category_macro_flow_minus_q"]),
        "official_paired_directions_met": joint_win(values["official"]["category_macro_flow_minus_q"]),
    }


def report_test(args, splits):
    root = args.round_root
    _, lock, lock_sha = read_lock(root / LOCK_PATH)
    results = {mode: {} for mode in locked_modes(lock)}
    evidence, secondary_evidence = {}, {}
    for seed in SEEDS:
        for mode in results:
            name = f"{mode}-s{seed}"
            target = lock["test_targets"][name]
            item = validate_evaluation(below(root, target["output"]), splits, "test", seed, mode)
            report = item["report"]
            need(
                all(report[field] == target[field] for field in IDENTITY_FIELDS)
                and report["data_root"] == target["data_root"]
                and report["environment"]["device_type"] == target["device_type"]
                and report["environment"]["device_name"] == target["device_name"]
                and report["selection_lock_sha256"] == lock_sha
                and report["evaluator_source_sha256"] == lock["evaluator_source_sha256"]
                and report["evaluation_snapshot_manifest_sha256"] == lock["evaluation_snapshot_manifest_sha256"]
                and utc_time(report["started_utc"]) > utc_time(lock["locked_utc"]),
                f"{name}: test evaluation does not match the locked validation selection",
            )
            if mode != "prior":
                training = lock["velocity_ablation"] if mode == "ablation" else lock["configurations_ranked"][0]
                selected = training["training"][str(seed)]
                need(report["training_settings"] == selected["training_settings"]
                     and report["training_steps_completed"] == selected["trained_steps"]
                     and report["training_epochs_completed"] == selected["trained_epochs"]
                     and report["training_unique_objects_seen"] == selected["train_unique_objects"],
                     f"{name}: run provenance changed after locking")
            results[mode][seed] = item
            evidence[name] = validation_receipt(root, item)
        for mode in results.keys() - {"prior"}:
            same_inputs(results["prior"][seed], results[mode][seed])
        if "secondary" in results:
            secondary_evidence[seed] = verify_far_audit(results["secondary"][seed], results["prior"][seed])
    seed_table, class_table, values = paired_tables(results["prior"], results["flow"])
    strict, official = values["strict"], values["official"]
    strict_scores = strict["category_macro_flow"]
    targets_met = (
        strict_scores[PRIMARY[0]] < STRICT_TARGET[PRIMARY[0]]
        and strict_scores[PRIMARY[1]] > STRICT_TARGET[PRIMARY[1]]
    )
    strict_wins = joint_win(strict["category_macro_flow_minus_q"])
    official_wins = joint_win(official["category_macro_flow_minus_q"])
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "test-by-seed.csv", seed_table)
    save_csv(args.output / "test-by-category.csv", class_table)
    result = {
        "schema": 1, "locked_configuration_id": lock["selected_configuration_id"],
        "selection_lock_sha256": lock_sha, "paired_seeds": list(SEEDS),
        "fixed_strict_targets": STRICT_TARGET, "fixed_strict_targets_met": targets_met,
        "strict_paired_directions_met": strict_wins, "official_paired_directions_met": official_wins,
        "accuracy_goal_achieved": targets_met and official_wins,
        "cohorts": values, "test_evidence": evidence,
        "bootstrap": {
            "method": "percentile, objects resampled within fixed categories; one object draw across paired methods, both metrics and all three fixed seeds",
            "scope": "object sampling conditional on the three trained seeds and eight PCN categories",
            "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
        },
    }
    ablation = locked_comparison(args.output, results, "ablation")
    result["velocity_ablation"] = {"configuration_id": lock["velocity_ablation"]["configuration_id"], **ablation}
    if "secondary" in results:
        secondary = locked_comparison(args.output, results, "secondary")
        result["secondary"] = {
            "admitted": True, "configuration_id": lock["far_secondary"]["configuration_id"], **secondary,
            "contains_original_far_hits": all(item["official"]["lost_prior_far_hits"] == 0
                                              for item in secondary_evidence.values()),
            "far_hit_evidence": secondary_evidence,
        }
    else:
        result["secondary"] = {"admitted": False, "validation": lock["far_secondary"]}
    write_json(args.output / "test-summary.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


def selected_weight(args, splits):
    run = args.run.resolve()
    settings = read_json(run / "run.json")["settings"]
    state = read_json(run / "state.json")
    weight = require_recorded_validation(run, settings, state, splits)
    step = int(weight["step"])
    checkpoint = run / f"checkpoints/step-{step:08d}.pt"
    if args.path_only:
        need(checkpoint.is_file(), f"No saved validation weight at {checkpoint}")
        print(checkpoint)
    else:
        print(json.dumps({
            "run": str(run), "checkpoint": str(checkpoint), "sha256": sha256_file(checkpoint),
            "selected_step": step, "strict_validation": weight,
        }, indent=2, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    weights = sub.add_parser("weights", help="find the first minimum strict-797 CD at a complete epoch")
    weights.add_argument("--run", required=True, type=Path)
    weights.add_argument("--path-only", action="store_true")
    rank = sub.add_parser("rank", help="rank complete three-seed recipes from validation")
    lock = sub.add_parser("lock", help="create the one-shot selection lock after zero-velocity validation")
    for command in (rank, lock):
        command.add_argument("--round-root", type=Path, required=True)
        command.add_argument("--spec", required=True, type=Path)
        command.add_argument("--preregistration", required=True, type=Path)
        command.add_argument("--candidate-registration", required=True, type=Path)
    lock.add_argument("--zero-velocity-validation", type=Path, required=True)
    lock.add_argument("--far-secondary-registration", type=Path, required=True)
    lock.add_argument("--secondary-validation", type=Path, required=True)
    lock.add_argument("--ablation-registration", type=Path, required=True)
    lock.add_argument("--ablation-validation", type=Path, required=True)
    rank.add_argument("--output", required=True, type=Path)
    test = sub.add_parser("report", help="verify and summarize the selected test streams after lock")
    test.add_argument("--round-root", required=True, type=Path)
    test.add_argument("--output", required=True, type=Path)

    args = parser.parse_args(argv)
    try:
        splits = PCNSplits(args.split_file, args.overlap_evidence)
        need((splits.sha256, splits.overlap_evidence_sha256) == (SPLIT_SHA256, AUDIT_SHA256),
             "Expected the pinned data split and overlap audit")
        if args.command == "weights":
            selected_weight(args, splits)
            return
        args.round_root = args.round_root.resolve()
        if args.command == "report":
            report_test(args, splits)
            return
        need(sha256_file(args.preregistration) == PREREGISTRATION_SHA256, "Selection preregistration differs")
        need(sha256_file(args.candidate_registration) == REGISTRATION_SHA256, "Candidate registration differs")
        prereg, registration = read_json(args.preregistration), read_json(args.candidate_registration)
        spec = read_json(args.spec)
        configurations, prior = validation_rank(args.round_root, splits, spec, prereg, registration)
        if args.command == "rank":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, {
                "ranked_utc": utc_now().isoformat(), "strict_validation_prior_macro": macro_over_seeds(prior, "strict"),
                "configurations_ranked": configurations,
            })
            print(configurations[0]["id"])
        else:
            need(sha256_file(args.far_secondary_registration) == SECONDARY_REGISTRATION_SHA256,
                 "Far-preserving companion registration differs")
            need(sha256_file(args.ablation_registration) == ABLATION_REGISTRATION_SHA256,
                 "Velocity ablation registration differs")
            secondary_registration = read_json(args.far_secondary_registration)
            ablation_registration = read_json(args.ablation_registration)
            lock_selection(args, splits, prereg, registration, secondary_registration, ablation_registration,
                           configurations, prior)
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
