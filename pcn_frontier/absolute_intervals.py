"""Derive absolute PCN intervals from previously published score tables."""

import argparse
from pathlib import Path
from statistics import stdev

import numpy as np

from pcn_frontier import release, research_release
from pcn_frontier.adapter import CATEGORIES, COUNTS, SEEDS, read_json
from pcn_frontier.compare import bootstrap_deltas, read_evaluation, validate_pair
from pcn_frontier.evaluate import PRIMARY
from pcn_frontier.selection import LOCK, ROLES, TRACKS, attest_target, put_once


REPLICATES = 10_000
BOOTSTRAP_SEED = 20261126
STUDY_LOCK_SHA256 = "ad296db8f1a2d437e9291329e54458d97ad6a6b2965b5a138f1a4a723757d18d"


def thresholds(objective, point, interval):
    lower = {metric: interval[metric]["lower_95"] for metric in PRIMARY}
    upper = {metric: interval[metric]["upper_95"] for metric in PRIMARY}
    return {
        edge: research_release.reference_comparisons(objective, values)
        for edge, values in (("point", point), ("lower_95", lower), ("upper_95", upper))
    }


def estimates(layout, scored, objective):
    values = {
        category: np.asarray([[[rows[key][metric] for metric in PRIMARY] for rows in scored] for key in keys])
        for category, keys in layout.items()
    }
    per_category = {category: rows.mean(axis=1).mean(axis=0) for category, rows in values.items()}
    macro = dict(zip(PRIMARY, np.mean(list(per_category.values()), axis=0).tolist()))
    # Identical ordered object/class layouts and seed reproduce the same draws for every fixed role and aggregate.
    intervals = bootstrap_deltas(values, REPLICATES, BOOTSTRAP_SEED)
    return {
        "category_macro": macro,
        "category_macro_ci95": intervals["category_macro"],
        "by_taxonomy": {
            key: {"name": CATEGORIES[key], "objects": len(layout[key]), "point": dict(zip(PRIMARY, value.tolist())),
                  "ci95": intervals["by_taxonomy"][key]}
            for key, value in per_category.items()
        },
        "literature_thresholds_at_point_and_marginal_limits": thresholds(objective, macro, intervals["category_macro"]),
    }


def interval_tables(roles, split, objective):
    if not roles:
        return {}
    template = next(iter(roles.values()))["rows"]
    for role in roles.values():
        if role["evaluation"]["split"] != split:
            raise ValueError("Wrong scoring scope for the requested interval report")
        validate_pair(template, role["rows"])
    groups = {}
    for name, role in roles.items():
        groups.setdefault((role["track"], role["role"]), []).append(name)
    result = {}
    for index, (cohort, summary) in enumerate((("official", "summary"), ("strict", "strict_summary"))):
        layout = {category: sorted(key for key, row in template.items()
                                    if row["taxonomy_id"] == category and (index == 0 or row["strict_eligible"]))
                  for category in CATEGORIES}
        if sum(map(len, layout.values())) != COUNTS[split][index] or not all(layout.values()):
            raise ValueError("Missing objects or classes in the absolute-score cohort")
        individual = {}
        for name, role in roles.items():
            values = estimates(layout, [role["rows"]], objective)
            recorded = role["evaluation"][summary]["category_macro"]
            if any(abs(values["category_macro"][key] - recorded[key]) > 1e-10 for key in PRIMARY):
                raise ValueError(f"Absolute {cohort} score disagrees with the signed table at {name}")
            individual[name] = values
        aggregates = {}
        for (track, role), names in groups.items():
            ordered = sorted(names, key=lambda name: roles[name]["seed"])
            if tuple(roles[name]["seed"] for name in ordered) != SEEDS:
                continue
            values = estimates(layout, [roles[name]["rows"] for name in ordered], objective)
            values["seeds"] = list(SEEDS)
            values["individual_role_ids"] = ordered
            values["category_macro_sample_sd_across_seeds"] = {
                key: stdev(individual[name]["category_macro"][key] for name in ordered) for key in PRIMARY
            }
            aggregates[f"{track}/{role}"] = values
        result[cohort] = {"objects": COUNTS[split][index], "fixed_roles": individual, "three_fixed_seed_means": aggregates}
    return result


def collect_score(roles, track, role, seed, directory, evaluation, rows, model_sha):
    name = f"{track}/{role}-s{seed}"
    if name in roles:
        raise ValueError(f"Duplicate score for {name}")
    roles[name] = {
        "track": track, "role": role, "seed": seed, "checkpoint_sha256": model_sha,
        "evaluation": evaluation, "rows": rows,
        "evidence": {"evaluation": release.file_identity(directory / "evaluation.json"),
                     "per_object": release.file_identity(directory / "per_object.csv")},
    }


def validation_scores(root):
    roles = {}
    checkpoints = set()
    for seed in SEEDS:
        seed_checkpoints = set()
        for role in ROLES:
            directory = root / f"seed-{seed}" / role
            evaluation, rows = read_evaluation(directory)
            producer = evaluation["producer"]
            checkpoint = producer["checkpoint_sha256"]
            if (producer["training_seed"], producer["role"]) != (seed, role) or not checkpoint:
                raise ValueError(f"The validation producer is not {role}/seed-{seed}")
            seed_checkpoints.add(checkpoint)
            collect_score(roles, "validation", role, seed, directory, evaluation, rows, checkpoint)
        if len(seed_checkpoints) != 1 or checkpoints & seed_checkpoints:
            raise ValueError("Validation requires one paired checkpoint per seed and three distinct seed checkpoints")
        checkpoints.update(seed_checkpoints)
    return roles


def original_scores(publication, root, lock_sha, selected, failures):
    scores_path = release.checked_file({"path": str(root / release.SCORES),
                                        "sha256": publication["scoring_sealed_sha256"]})
    scores = read_json(scores_path)
    reported = publication["results"]
    if (set(reported) != set(selected) - set(failures) or set(scores["scores"]) != set(reported)
            or scores["release_lock_sha256"] != lock_sha):
        raise ValueError("Published original tracks and scored tracks differ")
    roles = {}
    for track, result in reported.items():
        track_root, lock, track_sha = selected[track]
        if track == "public-release" and track_sha != research_release.PUBLIC_LOCK:
            raise ValueError("This is not the registered public selection")
        for name, target in lock["targets"].items():
            path = release.target_path(track_root, name)
            release.checked_file({"path": str(path / "scoring-complete.json"), "sha256": scores["scores"][track][name]})
            evaluation, rows, _ = attest_target(path, lock, track_sha, target)
            role, seed = target["role"], target["seed"]
            stored = result["metrics_by_role_and_seed"][role][str(seed)]
            if (stored["official"] != evaluation["summary"]["category_macro"]
                    or stored["strict"] != evaluation["strict_summary"]["category_macro"]
                    or evaluation["raw_inputs_gt_sha256"] != scores["raw_inputs_gt_sha256"]):
                raise ValueError(f"Changed original published scores for {track}/{name}")
            collect_score(roles, track, role, seed, path / "metrics", evaluation, rows,
                          target["inference"].get("checkpoint_sha256"))
    return roles


def study_scores(roles, result, root, original_root, original_sha):
    if "metrics" not in result and "completed_role_scores" not in result:
        state = result.get("state")
        if result.get("original_release_lock_sha256") != original_sha:
            raise ValueError("An unavailable research result must identify the same official release")
        if state == "unavailable":
            unavailable = release.checked_file({"path": str(root / research_release.UNAVAILABLE),
                                                "sha256": result["evidence_sha256"]})
            contents = read_json(unavailable)
            if result != {"state": state, "evidence_sha256": result["evidence_sha256"], **contents}:
                raise ValueError("The research prediction unavailability receipt differs from publication")
            release.checked_file(contents["decision"]["receipt"])
        elif state == "not_locked_when_original_closed":
            attachment = root.parent / "formal-release-handoff-v1/research-attachment.json"
            if read_json(attachment) != result:
                raise ValueError("The official attachment decision differs from publication")
        else:
            raise ValueError(f"Unexpected published research state: {state}")
        return state, list(research_release.ROLES)
    release.checked_file({"path": str(root / LOCK), "sha256": STUDY_LOCK_SHA256})
    lock = read_json(root / LOCK)
    saved_path = root / ("research-report.json" if "metrics" in result else research_release.SCORE_INCOMPLETE)
    if read_json(saved_path) != result or Path(lock["original_release_root"]) != original_root:
        raise ValueError("Published independent results do not match the registered workspace")
    common_path = release.checked_file({"path": str(root / research_release.COMMON), "sha256": result["common_sha256"]})
    common = read_json(common_path)
    prediction = research_release.read_prediction(root, STUDY_LOCK_SHA256, original_sha)
    if (common["original_release_lock_sha256"], common["research_lock_sha256"], prediction["run_id"]) != (
            original_sha, STUDY_LOCK_SHA256, result["run_id"]):
        raise ValueError("The disclosed research scores belong to different predictions")
    if "metrics" in result:
        seal_path = release.checked_file({"path": str(root / release.SCORES), "sha256": result["scores_sha256"]})
        seals = read_json(seal_path)["scores"]
        if set(seals) != set(research_release.ROLES) or set(result["metrics"]) != set(seals):
            raise ValueError("Incomplete independent publication marked as fully scored")
        expected = {role: entry["evaluation_sha256"] for role, entry in seals.items()}
        reported = result["metrics"]
    else:
        release.checked_file(result["decision"]["receipt"])
        release.checked_file({"path": str(root / research_release.PREDICTIONS), "sha256": result["predictions_sha256"]})
        expected = {role: entry["evaluation"]["sha256"] for role, entry in result["completed_role_scores"].items()}
        reported = result["completed_role_scores"]
        if set(expected) - set(research_release.ROLES):
            raise ValueError("Unknown role in the disclosed partial scores")
    start = research_release.check_score_start(root, common, prediction) if expected else None
    for role, digest in expected.items():
        out = root / "run/score" / role
        release.checked_file({"path": str(out / "evaluation.json"), "sha256": digest})
        evaluation, rows = research_release.check_score(root, role, start, prediction)
        if (reported[role]["official1200"] != evaluation["summary"]["category_macro"]
                or reported[role]["strict1189"] != evaluation["strict_summary"]["category_macro"]):
            raise ValueError(f"Changed independent published scores for {role}")
        model = "carrier" if role == "Qstar" else role.removesuffix("-off")
        collect_score(roles, research_release.STUDY, role, research_release.SEED, out, evaluation, rows,
                      lock["models"][model]["sha256"])
    missing = sorted(set(research_release.ROLES) - expected.keys())
    return "scoring_incomplete" if missing else "scored", missing


def published_scores(path, expected_sha):
    if not path.is_file():
        raise FileNotFoundError("The common official publication has not been written")
    path = release.checked_file({"path": str(path.resolve(strict=True)), "sha256": expected_sha})
    if path.name != "official-results.json" or path.parent.name != "formal-release-handoff-v1":
        raise ValueError("Use the actual common publication under the official dispatcher workspace")
    record = read_json(path)
    core_path = release.checked_file(record["original_core_report"])
    core = read_json(core_path)
    root = core_path.parent
    original, digest, selected, failures = release.read_release(root)
    published = record["original_release"]
    if (core_path.name != "release-report.json" or root != path.parent.parent / "formal-joint-release-v1"
            or "scope" in core or original["plan"]["sha256"] != research_release.MAIN_PLAN
            or digest != core["release_lock_sha256"] or published["release_lock_sha256"] != digest
            or core["scoring_sealed_sha256"] != published["scoring_sealed_sha256"]
            or published["qualification_decisions"] != original["tracks"] or record["schema"] != 1):
        raise ValueError("The publication is not the real official joint release")
    roles = original_scores(published, root, digest, selected, failures)
    study_root = root.parent / "formal-short-warp-s17-v1"
    study, missing = study_scores(roles, record["independent_research"], study_root, root, digest)
    states = {}
    for track in TRACKS:
        if track in published["results"]:
            states[track] = {"state": "scored", "missing_roles": []}
        else:
            status = "prediction_unavailable" if track in failures else original["tracks"][track]["state"]
            states[track] = {"state": status, "missing_roles": [f"{role}-s{seed}" for role in ROLES for seed in SEEDS]}
    states[research_release.STUDY] = {"state": study, "missing_roles": missing}
    return roles, states, release.checked_file(record["literature_reference"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--validation", type=Path, help="Previously scored validation root with seed-N/role folders")
    source.add_argument("--published", type=Path, help="Already published official-results.json")
    parser.add_argument("--publication-sha256")
    parser.add_argument("--reference", type=Path, help="Frozen literature reference for validation runs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.validation is not None:
        if args.reference is None or args.publication_sha256 is not None:
            parser.error("--validation requires --reference and no publication SHA")
        split, roles = "val", validation_scores(args.validation)
        states = {"validation": {"state": "scored", "missing_roles": []}}
        reference, publication = args.reference, None
    else:
        if args.publication_sha256 is None or args.reference is not None:
            parser.error("--published requires the existing publication SHA and uses its reference")
        split = "test"
        roles, states, reference = published_scores(args.published, args.publication_sha256)
        publication = release.file_identity(args.published)
        if publication["sha256"] != args.publication_sha256:
            raise ValueError("The common publication changed while deriving intervals")
    reference_identity = release.file_identity(reference)
    if reference_identity["sha256"] != research_release.LITERATURE_REFERENCE:
        raise ValueError("Absolute interval reporting requires the frozen two-decimal literature reference")
    result = {
        "schema": 1, "scope": "published-official-scores" if split == "test" else "validation-only",
        "source_publication": publication, "literature_reference": reference_identity,
        "states": states, "official_and_strict_sizes": list(COUNTS[split]),
        "bootstrap": {"replicates": REPLICATES, "seed": BOOTSTRAP_SEED,
                      "interpretation": "Marginal object-resampling intervals conditional on the fixed models and classes."},
        "scores": {name: {**role["evidence"], "checkpoint_sha256": role["checkpoint_sha256"]}
                   for name, role in roles.items()},
        "cohorts": interval_tables(roles, split, read_json(reference)),
    }
    put_once(args.output, result)


if __name__ == "__main__":
    main()
