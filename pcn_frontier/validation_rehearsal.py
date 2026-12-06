"""Exercise the joint release on eight real validation scans with temporary weights."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
from uuid import uuid4

from . import evaluate, locked_bridge, release
from .adapter import (
    CATEGORIES, Sample, SEEDS, appearances, array_sha256, atomic_json, get_prediction, load_complete,
    load_partial, official_splits, read_json, sha256_file, write_csv,
)
from .compare import validate_pair
from .selection import (
    ROLES, TRACKS, assert_zero_velocity, check_start, check_timeline, exclusive_execution, execution_intent,
    frozen_files, paired_configurations, put_once, token_digest,
)


PURPOSE = "validation-only-rehearsal"
LOCK = "rehearsal-lock.json"
SCOPE = "validation-scope.json"
TARGETS = {f"{role}-s{seed}": (role, seed) for seed in SEEDS for role in ROLES}


def prepare(root, data_root, split_file, overlap_evidence):
    with exclusive_execution(root):
        if (root / LOCK).exists() or (root / release.RELEASE_LOCK).exists():
            raise FileExistsError("Use a fresh private directory for a new rehearsal")
        data_root, split_file, overlap_evidence = (
            path.resolve(strict=True) for path in (data_root, split_file, overlap_evidence)
        )
        splits = official_splits(split_file, overlap_evidence)
        eligible = [sample for sample in appearances(splits, "val") if sample.key not in splits.overlap_keys["val"]]
        samples = [next(sample for sample in eligible if sample.taxonomy == taxonomy) for taxonomy in CATEGORIES]
        opaque, private = root / "blind", root / "score-only"
        opaque.mkdir(exist_ok=True)
        private.mkdir(exist_ok=True)
        _, manifest_sha, mapping_sha, rows = locked_bridge.prepare_requests(samples, data_root, opaque, private)
        if len({row["raw_pcd_sha256"] for row in rows}) != len(CATEGORIES):
            raise ValueError("The rehearsal requires eight distinct raw scans")
        scope = {
            "schema": 1, "scope": PURPOSE, "split": "val", "objects": len(CATEGORIES),
            "cohort": "first strict-eligible val view00 in manifest order for each of the eight categories",
            "data_root": str(data_root), "split_file": release.file_identity(split_file),
            "overlap_evidence": release.file_identity(overlap_evidence),
            "input_manifest_sha256": manifest_sha, "score_only_map_sha256": mapping_sha,
        }
        put_once(root / SCOPE, scope)
        return scope


def table(path, fields):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != fields:
            raise ValueError(f"Unexpected fields in {path}")
        return list(reader)


def raw_inputs(root, scope):
    manifest = root / "blind/input/inputs.csv"
    if sha256_file(manifest) != scope["input_manifest_sha256"]:
        raise ValueError("Changed anonymous validation manifest")
    rows = table(manifest, locked_bridge.INPUT_COLUMNS)
    if len(rows) != len(CATEGORIES) or len({row["raw_pcd_sha256"] for row in rows}) != len(rows):
        raise ValueError("Expected eight distinct one-view raw inputs")
    for index, row in enumerate(rows):
        path = manifest.parent / row["file"]
        if row["file"] != f"scan-{index:04d}.pcd" or path.is_symlink() or sha256_file(path) != row["raw_pcd_sha256"]:
            raise ValueError(f"Changed anonymous validation scan {index}")
    return manifest, rows


def read_scope(root):
    scope = read_json(root / SCOPE)
    if (scope["scope"], scope["split"], scope["objects"]) != (PURPOSE, "val", len(CATEGORIES)):
        raise ValueError("Only the eight-object validation rehearsal is supported")
    return scope


def restricted_dataset(scope):
    return {
        "root": scope["data_root"], "split_file": scope["split_file"]["path"],
        "overlap_evidence": scope["overlap_evidence"]["path"],
        "integrity_sha256": scope["score_only_map_sha256"],
    }


def track_selection(root, track, definition, scope, locked_utc):
    if not definition["candidate_family"].strip() or not definition["temporary_reason"].strip():
        raise ValueError(f"Missing temporary rehearsal provenance for {track}")
    if set(definition["targets"]) != TARGETS.keys():
        raise ValueError(f"All nine validation targets must be declared for {track}")
    targets = {}
    dataset = restricted_dataset(scope)
    for target_id, value in definition["targets"].items():
        role, seed = TARGETS[target_id]
        worker = Path(value["worker_specification"]).resolve(strict=True)
        config = read_json(worker)
        files = list(dict.fromkeys([str(worker), config["command"][0], *config["dependency_files"]]))
        tracked = frozen_files(root, files)
        inference = value["inference"]
        if inference["input_key"] != release.CONTENT_KEY:
            raise ValueError(f"Wrong anonymity key for {track}/{target_id}")
        if (inference["nfe"], inference["gain"]) != {
            "prior": (0, 0), "zero_velocity": (4, 0), "flow": (4, 1),
        }[role]:
            raise ValueError(f"Unexpected solver setting for the rehearsed {track}/{target_id}")
        if role != "prior" and inference["checkpoint_sha256"] not in tracked.values():
            raise ValueError(f"Missing real frozen model weight for {track}/{target_id}")
        argv, env = locked_bridge.worker_profile(worker, {"dataset": dataset}, tracked)
        if any(str(root / "score-only") in item or "rehearsal-lock.json" in item for item in (*argv, *env.values())):
            raise ValueError("A worker must receive only anonymous inputs and its role configuration")
        receipt = value["model_receipt"]
        if Path(receipt).name != receipt or not receipt.endswith(".json"):
            raise ValueError("The model receipt must be a JSON file in its prediction directory")
        targets[target_id] = {
            "id": target_id, "role": role, "seed": seed, "worker_specification": str(worker), "frozen_files": tracked,
            "model_receipt": receipt, "inference": inference,
            "provenance": {"inference_protocol": definition["inference_protocol"]},
        }
    paired_configurations(targets)
    checkpoints = {str(seed): targets[f"flow-s{seed}"]["inference"]["checkpoint_sha256"] for seed in SEEDS}
    if len(set(checkpoints.values())) != len(SEEDS):
        raise ValueError(f"Three independent real checkpoint files required for {track}")
    return {
        "scope": PURPOSE, "track": track, "locked_utc": locked_utc, "dataset": dataset, "targets": targets,
        "candidate_family": definition["candidate_family"], "temporary_reason": definition["temporary_reason"],
        "checkpoint_sha256_by_seed": checkpoints,
        "model_evidence": [release.file_identity(file) for file in definition["model_evidence"]],
    }


def control_sources():
    return [
        release.file_identity(file) for file in [
            Path(__file__), Path(release.__file__), Path(locked_bridge.__file__),
            *(Path(__file__).with_name(name) for name in ("adapter.py", "compare.py", "evaluate.py", "selection.py")),
        ]
    ]


def freeze(root, spec_path):
    with exclusive_execution(root):
        if (root / release.RELEASE_LOCK).exists():
            raise ValueError("An official joint release and a validation rehearsal cannot share a directory")
        scope = read_scope(root)
        raw_inputs(root, scope)
        if sha256_file(root / "score-only/map.csv") != scope["score_only_map_sha256"]:
            raise ValueError("Changed score-only validation roster before freezing")
        spec = read_json(spec_path)
        if spec["schema"] != 1 or spec["scope"] != PURPOSE or set(spec["tracks"]) != set(TRACKS):
            raise ValueError("The spec must declare both temporary rehearsal tracks")
        path = root / LOCK
        previous = read_json(path) if path.is_file() else {}
        locked_utc = previous.get("decision_utc", evaluate.utc_now())
        selections = {}
        for track in TRACKS:
            lock = track_selection(root, track, spec["tracks"][track], scope, locked_utc)
            track_root = root / "tracks" / track
            track_root.mkdir(parents=True, exist_ok=True)
            track_lock = track_root / LOCK
            put_once(track_lock, lock)
            selections[track] = {
                "state": "rehearsal_only", "candidate_family": lock["candidate_family"],
                "temporary_reason": lock["temporary_reason"], "checkpoint_sha256_by_seed": lock["checkpoint_sha256_by_seed"],
                "selection_lock_sha256": sha256_file(track_lock), "model_evidence": lock["model_evidence"],
            }
        frozen = {
            "schema": 1, "scope": PURPOSE, "release_group_id": previous.get("release_group_id", uuid4().hex),
            "decision_utc": locked_utc, "tracks": selections, "real_validation_objects": len(CATEGORIES),
            "formal_selection_eligible": False, "official_test_geometry_read": False,
            "scope_json_sha256": sha256_file(root / SCOPE), "specification": release.file_identity(spec_path),
            "sources": control_sources(), "metric_sources": evaluate.source_files(),
        }
        put_once(path, frozen)
        return frozen


def read_joint(root):
    path = root / LOCK
    frozen = read_json(path)
    if (frozen["scope"] != PURPOSE or set(frozen["tracks"]) != set(TRACKS)
            or sha256_file(root / SCOPE) != frozen["scope_json_sha256"]):
        raise ValueError("There is no matching two-track validation rehearsal")
    if (control_sources() != frozen["sources"] or evaluate.source_files() != frozen["metric_sources"]):
        raise ValueError("The frozen joint and scoring code has changed")
    selected = {}
    for track, decision in frozen["tracks"].items():
        track_root = root / "tracks" / track
        track_lock = track_root / LOCK
        digest = sha256_file(track_lock)
        if digest != decision["selection_lock_sha256"]:
            raise ValueError(f"Changed validation lock for {track}")
        selected[track] = (track_root, read_json(track_lock), digest)
    return frozen, sha256_file(path), selected, {}


def target_path(track_root, target):
    return track_root / "targets" / target


def output_path(track_root, target):
    return target_path(track_root, target) / "model-output"


def predictions(directory, rows):
    required = {f"{row['raw_pcd_sha256']}.npy" for row in rows}
    if {path.name for path in directory.glob("*.npy")} != required:
        raise ValueError(f"Missing, extra or incorrectly named prediction outputs in {directory}")
    return [
        (row["raw_pcd_sha256"], array_sha256(locked_bridge.content_prediction(directory, row["raw_pcd_sha256"])))
        for row in rows
    ]


def inference_target(track_root, target, lock, lock_sha, root, scope, *, verify):
    path = target_path(track_root, target["id"])
    model_output = output_path(track_root, target["id"])
    manifest, inputs = raw_inputs(root, scope)
    start_path, input_path, sealed_path = (
        path / name for name in ("started.json", "input-ready.json", "inference-complete.json")
    )
    intent = execution_intent(lock, lock_sha, target)
    if not verify and not start_path.exists():
        put_once(start_path, {**intent, "run_id": uuid4().hex, "started_utc": evaluate.utc_now()})
    start = read_json(start_path)
    check_start(start, intent)
    input_identity = {
        "started_sha256": sha256_file(start_path), "run_id": start["run_id"],
        "tokens_sha256": sha256_file(manifest),
        "raw_partials_sha256": token_digest((row["file"], row["raw_pcd_sha256"]) for row in inputs),
    }
    if not verify and not input_path.exists():
        put_once(input_path, {**input_identity, "inputs_ready_utc": evaluate.utc_now()})
    prepared = read_json(input_path)
    if any(prepared.get(name) != value for name, value in input_identity.items()):
        raise ValueError("Validation inputs differ from the first target attempt")
    tracked = target["frozen_files"]
    if tracked != frozen_files(root, tracked):
        raise ValueError(f"Changed model files for {lock['track']}/{target['id']}")
    if not verify and not sealed_path.exists():
        model_output.mkdir(exist_ok=True)
        workspace = root / "blind" / "workspace" / lock["track"] / target["id"]
        workspace.mkdir(parents=True, exist_ok=True)
        argv, env = locked_bridge.worker_profile(target["worker_specification"], lock, tracked)
        completed = {p.name: sha256_file(p) for p in model_output.glob("*.npy")}
        with (path / "worker.log").open("ab") as log:
            subprocess.run([*argv, "--inputs", str(manifest), "--output", str(model_output)], cwd=workspace,
                           env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
        if any(sha256_file(model_output / name) != digest for name, digest in completed.items()):
            raise ValueError(f"The resumed target altered published prediction bytes: {target['id']}")
        if tracked != frozen_files(root, tracked):
            raise ValueError(f"The role changed frozen files: {lock['track']}/{target['id']}")
        raw_inputs(root, scope)
    identity = {
        **start, "tokens_sha256": prepared["tokens_sha256"], "raw_partials_sha256": prepared["raw_partials_sha256"],
        "input_ready_sha256": sha256_file(input_path),
        "prediction_xyz_sha256": token_digest(predictions(model_output, inputs)),
        "model_receipt_sha256": sha256_file(model_output / target["model_receipt"]),
    }
    if not verify and not sealed_path.exists():
        put_once(sealed_path, {**identity, "inference_finished_utc": evaluate.utc_now()})
    sealed = read_json(sealed_path)
    if any(sealed.get(name) != value for name, value in identity.items()):
        raise ValueError(f"Sealed predictions differ for {lock['track']}/{target['id']}")
    check_timeline(start["started_utc"], prepared["inputs_ready_utc"], sealed["inference_finished_utc"])
    return sealed


def score_target(path, track, target, root, scope, lock_sha, inference, workers):
    prediction_seal = read_json(root / release.PREDICTIONS)
    score_start = read_json(root / release.SCORE_START)
    registered = prediction_seal["predictions"]
    if (set(registered) != set(TRACKS) or any(set(rows) != TARGETS.keys() for rows in registered.values())
            or score_start["prediction_seal_sha256"] != sha256_file(root / release.PREDICTIONS)
            or registered[track][target]["inference_receipt_sha256"] != sha256_file(path / "inference-complete.json")):
        raise ValueError("Every real validation prediction must be jointly sealed before opening ground truth")
    check_timeline(inference["inference_finished_utc"], prediction_seal["sealed_utc"], score_start["first_scoring_utc"])
    mapping = root / "score-only/map.csv"
    if sha256_file(mapping) != scope["score_only_map_sha256"]:
        raise ValueError("Changed validation identity mapping")
    private_rows = table(mapping, locked_bridge.MAPPING_COLUMNS)
    _, anonymous_rows = raw_inputs(root, scope)
    if [{key: row[key] for key in locked_bridge.INPUT_COLUMNS} for row in private_rows] != anonymous_rows:
        raise ValueError("The private val roster cannot be joined to the frozen anonymous manifest")
    samples = [Sample.parse(row["token"]) for row in private_rows]
    if any(sample.split != "val" for sample in samples) or {sample.taxonomy for sample in samples} != CATEGORIES.keys():
        raise ValueError("The scorer may open exactly one real validation object per category")
    data = Path(scope["data_root"])
    started = evaluate.utc_now()
    check_timeline(score_start["first_scoring_utc"], started)

    def measure(item):
        sample, identity = item
        raw_path = sample.partial_path(data)
        if sha256_file(raw_path) != identity["raw_pcd_sha256"]:
            raise ValueError("The official validation scan changed after staging")
        partial, gt = load_partial(data, sample), load_complete(data, sample)
        prediction = locked_bridge.content_prediction(path / "model-output", identity["raw_pcd_sha256"])
        return {
            "token": sample.token, "object_key": sample.key, "model_id": sample.model, "taxonomy_id": sample.taxonomy,
            "category": CATEGORIES[sample.taxonomy], "strict_eligible": True, "input_view": 0,
            "raw_partial_sha256": identity["raw_pcd_sha256"], "raw_partial_xyz_sha256": array_sha256(partial),
            "gt_pcd_sha256": sha256_file(sample.complete_path(data)), "prediction_xyz_sha256": array_sha256(prediction),
            **evaluate.object_metrics(prediction, gt, partial),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(measure, zip(samples, private_rows, strict=True)))
    summary, categories = evaluate.summarize(rows)
    metrics = path / "metrics"
    metrics.mkdir(exist_ok=True)
    output_table = metrics / "per_object.csv"
    write_csv(output_table, rows, evaluate.OBJECT_FIELDS)
    receipt = {
        "schema": 1, "scope": PURPOSE, "split": "val", "selection_lock_sha256": lock_sha, "run_id": inference["run_id"],
        "per_object_sha256": sha256_file(output_table), "prediction_xyz_sha256": inference["prediction_xyz_sha256"],
        "summary": summary, "categories": categories, "started_utc": started, "finished_utc": evaluate.utc_now(),
        "raw_inputs_gt_sha256": token_digest((r["token"], r["raw_partial_sha256"] + r["gt_pcd_sha256"]) for r in rows),
    }
    atomic_json(metrics / "evaluation.json", receipt, exclusive=True)


def attest_target(path, lock, digest, target, *, seal=False):
    start = read_json(path / "started.json")
    check_start(start, execution_intent(lock, digest, target))
    inference_path = path / "inference-complete.json"
    inference = read_json(inference_path)
    evaluation_path = path / "metrics/evaluation.json"
    result = read_json(evaluation_path)
    metrics = path / "metrics/per_object.csv"
    prepared = read_json(path / "input-ready.json")
    if (result["scope"] != PURPOSE or result["split"] != "val" or sha256_file(metrics) != result["per_object_sha256"]
            or result["selection_lock_sha256"] != digest or result["run_id"] != start["run_id"]
            or any(inference.get(key) != value for key, value in start.items())
            or result["prediction_xyz_sha256"] != inference["prediction_xyz_sha256"]
            or inference["input_ready_sha256"] != sha256_file(path / "input-ready.json")
            or prepared["started_sha256"] != sha256_file(path / "started.json")
            or prepared["run_id"] != start["run_id"] or prepared["tokens_sha256"] != inference["tokens_sha256"]):
        raise ValueError(f"Bad validation score binding {lock['track']}/{target['id']}")
    check_timeline(start["started_utc"], prepared["inputs_ready_utc"], inference["inference_finished_utc"],
                   result["started_utc"], result["finished_utc"])
    score = {
        "status": "verified", "run_id": start["run_id"], "selection_lock_sha256": digest,
        "inference_complete_sha256": sha256_file(inference_path), "evaluation_sha256": sha256_file(evaluation_path),
        "score_started_utc": result["started_utc"], "score_finished_utc": result["finished_utc"],
    }
    rows = {}
    for row in table(metrics, evaluate.OBJECT_FIELDS):
        row["strict_eligible"] = row["strict_eligible"] == "True"
        for key in (*evaluate.PRIMARY, "prediction_hit_count", "gt_hit_count"):
            row[key] = float(row[key])
        rows[row["object_key"]] = row
    if len(rows) != len(CATEGORIES) or not all(row["strict_eligible"] for row in rows.values()):
        raise ValueError("Invalid rehearsal score roster")
    summary, _ = evaluate.summarize(rows.values(), evaluate.PRIMARY)
    if any(summary["category_macro"][key] != result["summary"]["category_macro"][key] for key in evaluate.PRIMARY):
        raise ValueError("Rehearsal primary metrics disagree with the retained per-object scores")
    if token_digest((r["token"], r["raw_partial_sha256"] + r["gt_pcd_sha256"]) for r in rows.values()) != result["raw_inputs_gt_sha256"]:
        raise ValueError("Rehearsal paired raw and ground truth fingerprints changed")
    if token_digest((r["raw_partial_sha256"], r["prediction_xyz_sha256"]) for r in rows.values()) != inference["prediction_xyz_sha256"]:
        raise ValueError("The per-object scores do not attest the sealed validation predictions")
    if seal:
        put_once(path / "scoring-complete.json", score)
    elif read_json(path / "scoring-complete.json") != score:
        raise ValueError(f"Changed scoring attestation for {target['id']}")
    return result, rows, score


def assert_zero_before_scoring(root, selected):
    _, inputs = raw_inputs(root, read_scope(root))
    for track_root, lock, _ in selected.values():
        for seed in SEEDS:
            prior = predictions(output_path(track_root, f"prior-s{seed}"), inputs)
            zero = predictions(output_path(track_root, f"zero_velocity-s{seed}"), inputs)
            if prior != zero:
                raise ValueError(f"Rehearsal prior and disabled outputs differ for {lock['track']}/{seed}")


def report_track(track_root, *, joint):
    if not joint:
        raise ValueError("A validation rehearsal must be reported jointly")
    lock_path = track_root / LOCK
    lock = read_json(lock_path)
    roles, scores = {}, {}
    for seed in SEEDS:
        roles[seed], scores[str(seed)] = {}, {}
        for role in ROLES:
            target = f"{role}-s{seed}"
            result, rows, _ = attest_target(target_path(track_root, target), lock, sha256_file(lock_path), lock["targets"][target])
            roles[seed][role] = rows
            scores[str(seed)][role] = result["summary"]["category_macro"]
        assert_zero_velocity(roles[seed]["prior"], roles[seed]["zero_velocity"])
        validate_pair(roles[seed]["prior"], roles[seed]["flow"])
    return {"scope": PURPOSE, "track": lock["track"], "objects": len(CATEGORIES),
            "metrics_by_seed_and_role": scores, "all_positive_nfe_controls_match_prior_bits": True}


class PlannedPause(Exception):
    """Stop after a completed target so the same command can exercise recovery."""


def execution(root, pause_after=None):
    completed = 0

    def run_target(track_root, target_id, workers, *, phase):
        nonlocal completed
        lock_path = track_root / LOCK
        lock = read_json(lock_path)
        target = lock["targets"][target_id]
        lock_sha, scope = sha256_file(lock_path), read_scope(root)
        path = target_path(track_root, target_id)
        with exclusive_execution(path):
            pending = not (path / "inference-complete.json").is_file()
            inference = inference_target(track_root, target, lock, lock_sha, root, scope, verify=phase != "predict")
            advanced = phase == "predict" and pending
            if phase == "score":
                if not (path / "metrics/evaluation.json").is_file():
                    score_target(path, lock["track"], target_id, root, scope, lock_sha, inference, workers)
                attest_target(path, lock, lock_sha, target, seal=True)
                advanced = True
            if advanced:
                completed += 1
                if completed == pause_after:
                    files = [path / "started.json", path / "inference-complete.json"]
                    if phase == "score":
                        files.append(path / "scoring-complete.json")
                    put_once(root / f"planned-pause-{phase}.json", {
                        "phase": phase, "track": lock["track"], "target": target_id, "run_id": inference["run_id"],
                        "published_files": [release.file_identity(file) for file in files],
                        "predictions": [dict(release.file_identity(file), inode=file.stat().st_ino)
                                        for file in sorted(output_path(track_root, target_id).glob("*.npy"))],
                    })
                    raise PlannedPause(f"Paused after sealing real {phase} target {lock['track']}/{target_id}")
        return inference

    def load(path):
        state = read_joint(path)
        if (root / release.PREDICTIONS).is_file() and not (root / release.SCORES).is_file():
            assert_zero_before_scoring(root, state[2])
        return state

    return release.JointExecution(load, target_path, run_target, attest_target, report_track)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    sub = parser.add_subparsers(dest="operation", required=True)
    preparation = sub.add_parser("prepare")
    for argument in ("data-root", "split-file", "overlap-evidence"):
        preparation.add_argument(f"--{argument}", type=Path, required=True)
    sub.add_parser("freeze").add_argument("--spec", type=Path, required=True)
    for phase in ("predict", "score"):
        step = sub.add_parser(phase)
        step.add_argument("--workers", type=int, choices=range(1, 9), default=4)
        step.add_argument("--pause-after-targets", type=int, choices=range(1, 18))
    sub.add_parser("report")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.operation == "prepare":
        result = prepare(root, args.data_root, args.split_file, args.overlap_evidence)
    elif args.operation == "freeze":
        result = freeze(root, args.spec)
    elif args.operation == "report":
        result = release.report_release(root, execution=execution(root))
    else:
        runner = release.predict_release if args.operation == "predict" else release.score_release
        try:
            result = runner(root, args.workers, execution=execution(root, args.pause_after_targets))
        except PlannedPause as error:
            parser.exit(75, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
