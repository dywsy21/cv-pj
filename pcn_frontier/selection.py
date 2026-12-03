"""Commit a PCN validation selection, execute the locked test, and recompute paired results."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import fmean
import subprocess
import sys
from uuid import uuid4

import numpy as np
import scipy

from .adapter import (
    ARCHIVE_SHA256, COUNTS, OVERLAP_SHA256, PRODUCER, SEEDS, SPLIT_SHA256, appearances, array_sha256, atomic_json,
    atomic_text, get_prediction, official_splits, read_json, sha256_file,
)
from .compare import paired_results, read_evaluation, validate_pair
from .evaluate import PRIMARY, score_cache, source_files, utc_now


LOCK = "selection-lock.json"
GROUP = "test"
ROLES = ("prior", "zero_velocity", "flow")
TRACKS = ("public-release", "clean")
EXECUTION_SCHEMA = 2
ENVIRONMENT = ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "OMP_NUM_THREADS",
               "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG", "TRITON_CACHE_DIR",
               "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR", "PYTORCH_CUDA_ALLOC_CONF")


def inside(root, value):
    value = Path(value)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError(f"Expected a path relative to the running round: {value}")
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes the running round: {value}")
    return path


def outside_or_inside(root, value):
    path = Path(value)
    return path.resolve(strict=True) if path.is_absolute() else inside(root, value)


def frozen_files(root, values):
    if len(set(values)) != len(values):
        raise ValueError("Repeated frozen file")
    return {value: sha256_file(outside_or_inside(root, value)) for value in values}


def evaluator_identity():
    root = Path(__file__).resolve().parent
    return {
        "metric_files": source_files(),
        "control_files": {f"pcn_frontier/{name}": sha256_file(root / name) for name in ("compare.py", "selection.py")},
        "runtime": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__},
    }


def verify_data(paths):
    root = Path(paths["root"]).resolve(strict=True)
    split_path = Path(paths["split_file"]).resolve(strict=True)
    overlap_path = Path(paths["overlap_evidence"]).resolve(strict=True)
    integrity_path = root / "integrity.json"
    recorded = read_json(integrity_path)
    if recorded["archive_sha256"] != ARCHIVE_SHA256 or recorded["manifest_sha256"] != SPLIT_SHA256:
        raise ValueError("Extracted data integrity receipt does not identify the released PCN archive")
    splits = official_splits(split_path, overlap_path)
    return root, splits, {
        "root": str(root), "split_file": str(split_path), "overlap_evidence": str(overlap_path),
        "split_sha256": SPLIT_SHA256, "overlap_sha256": OVERLAP_SHA256,
        "archive_sha256": ARCHIVE_SHA256, "integrity_sha256": sha256_file(integrity_path),
    }


def validate_objective(objective):
    for metric, operator in zip(PRIMARY, ("<", ">")):
        criterion = objective[metric]
        threshold = criterion["threshold"]
        reference = criterion["reference"]
        value_scale = criterion["reported_to_metric_scale"]
        if (
            criterion["operator"] != operator or not np.isfinite(threshold) or threshold <= 0
            or not reference["method"] or not reference["table"] or not reference["url"].startswith("https://")
            or "other_metric_reported_in_reference" not in reference
            or not isinstance(reference["decimal_places"], int) or not 0 <= reference["decimal_places"] <= 8
            or value_scale != (100 if metric == PRIMARY[1] else 1)
            or (metric == PRIMARY[1] and threshold >= 100)
        ):
            raise ValueError(f"Invalid published frontier criterion for {metric}")


def verify_provenance(track, target):
    provenance = target["provenance"]
    if (
        provenance["pcn_original_partial_views"] != [0]
        or provenance["inference_protocol"] not in ("single-pass", "single-partial-tta", "single-partial-ensemble")
        or not provenance["prior_training_data"] or not provenance["checkpoint_selection_splits"]
        or not provenance["evidence"]
    ):
        raise ValueError("A target must disclose training, selection, evidence and the single original PCN view")
    if track == "clean" and (
        set(provenance["prior_training_data"]) != {"PCN official train"}
        or not set(provenance["checkpoint_selection_splits"]).issubset({"train", "val", "fixed_step"})
        or provenance.get("checkpoint_selection_evidence_verified") is not True
    ):
        raise ValueError("The clean track requires train-only PCN lineage and verified test-independent weight selection")
    return provenance


def validate_target(root, data_root, track, target, evaluator):
    role, seed = target["role"], target["seed"]
    if role not in ROLES or seed not in SEEDS or target["id"] != f"{role}-s{seed}":
        raise ValueError("Targets must uniquely identify a declared role and paired seed")
    val = inside(root, target["validation"])
    summary, rows = read_evaluation(val)
    if summary["split"] != "val" or summary["selection_lock_sha256"] is not None or summary["data_root"] != str(data_root):
        raise ValueError("Selection requires a full unlocked validation from the same data root")
    if summary["score_source_files"] != evaluator["metric_files"]:
        raise ValueError(f"Rescore {val} using the current frozen metrics before selection")
    profile_bytes = (json.dumps(summary["producer"], sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if hashlib.sha256(profile_bytes).hexdigest() != summary["producer_sha256"]:
        raise ValueError(f"Producer profile must use the canonical metadata serialization at {val}")
    command = target["command"]
    if not command or any(not isinstance(argument, str) or not argument for argument in command):
        raise ValueError("Target must provide an immutable subprocess argv")
    if not Path(command[0]).is_absolute():
        raise ValueError("Use the exact executable path for locked inference")
    if not inside(root, target["working_directory"]).is_dir():
        raise ValueError("Working directory does not exist")
    if not target["frozen_files"]:
        raise ValueError("Declare the files supplying candidate code and weights")
    environment = target.get("environment", {})
    if any(
        name not in ENVIRONMENT or not isinstance(value, str) or "\0" in value
        for name, value in environment.items()
    ):
        raise ValueError("Unexpected target environment entry")
    if any(not isinstance(argument, str) or "\0" in argument for argument in command):
        raise ValueError("Invalid subprocess argument")
    provenance = verify_provenance(track, target)
    verify_scope = target["inference"]
    if not isinstance(verify_scope["nfe"], int) or verify_scope["nfe"] < 0 or not np.isfinite(verify_scope["gain"]):
        raise ValueError("NFE and gain must be fixed")
    if role == "prior" and (verify_scope["nfe"], verify_scope["gain"]) != (0, 0):
        raise ValueError("The frozen prior uses zero inference steps and zero gain")
    if role == "zero_velocity" and (verify_scope["nfe"] <= 0 or verify_scope["gain"] != 0):
        raise ValueError("The zero-velocity control uses the same positive NFE with zero gain")
    if role == "flow" and (verify_scope["nfe"] <= 0 or verify_scope["gain"] <= 0):
        raise ValueError("Flow targets must use positive inference steps and gain")
    return {
        "id": target["id"], "role": role, "seed": seed,
        "validation": target["validation"], "validation_receipt_sha256": sha256_file(val / "evaluation.json"),
        "validation_per_object_sha256": summary["per_object_sha256"], "validation_producer_sha256": summary["producer_sha256"],
        "validation_profile": summary["producer"],
        "strict_validation_macro": summary["strict_summary"]["category_macro"],
        "validation_raw_inputs_gt_sha256": summary["raw_inputs_gt_sha256"],
        "provenance": provenance, "inference": verify_scope,
        "command": command, "working_directory": target["working_directory"], "environment": environment,
        "frozen_files": frozen_files(root, list(dict.fromkeys([command[0], *target["frozen_files"]]))),
    }, rows


def assert_zero_velocity(prior_rows, zero_rows):
    validate_pair(prior_rows, zero_rows)
    for key, row in prior_rows.items():
        if row["prediction_xyz_sha256"] != zero_rows[key]["prediction_xyz_sha256"]:
            raise ValueError(f"Zero velocity did not preserve prior coordinate bits for {key}")


def paired_configurations(targets):
    for seed in SEEDS:
        prior, zero, flow = (targets[f"{role}-s{seed}"] for role in ROLES)
        if (
            {key: value for key, value in zero["inference"].items() if key != "gain"}
            != {key: value for key, value in flow["inference"].items() if key != "gain"}
        ):
            raise ValueError(f"Solver identity differs between flow and zero velocity at seed {seed}")
        for field in ("provider", "provider_spec_sha256", "sampling_seed"):
            if field not in prior["inference"] or any(
                item["inference"].get(field) != prior["inference"][field] for item in (zero, flow)
            ):
                raise ValueError(f"Prior {field} differs for paired seed {seed}")
        if any(
            item["provenance"]["inference_protocol"] != prior["provenance"]["inference_protocol"]
            for item in (zero, flow)
        ):
            raise ValueError(f"Prior preprocessing/TTA scopes differ for paired seed {seed}")


def validation_policy(spec, metrics):
    """Benchmark admission is protocol-based. Explicit legacy research gates still apply."""
    legacy_gate = spec.get("validation_gate", {})
    diagnostics = spec.get("validation_diagnostics", {})
    if not isinstance(legacy_gate, dict) or not isinstance(diagnostics, dict):
        raise ValueError("Validation diagnostics and research gate settings must be objects")
    if legacy_gate and diagnostics:
        raise ValueError("Choose either validation diagnostics or an explicitly enforced research gate")
    configuration = legacy_gate or diagnostics
    cd_gain = metrics["prior"][PRIMARY[0]] - metrics["flow"][PRIMARY[0]]
    f_gain = metrics["flow"][PRIMARY[1]] - metrics["prior"][PRIMARY[1]]
    checks = {}
    minimum_delta = configuration.get("minimum_cd_improvement", 0.0 if legacy_gate else None)
    if legacy_gate and minimum_delta is None:
        raise ValueError("minimum_cd_improvement cannot be null in an explicit research gate")
    if minimum_delta is not None:
        if not np.isfinite(minimum_delta) or minimum_delta < 0:
            raise ValueError("minimum_cd_improvement must be finite and nonnegative")
        checks["paired_cd_improvement"] = cd_gain > minimum_delta
    maximum_cd = configuration.get("flow_cd_upper_bound")
    if maximum_cd is not None:
        if not np.isfinite(maximum_cd):
            raise ValueError("flow_cd_upper_bound must be finite")
        checks["absolute_cd"] = metrics["flow"][PRIMARY[0]] < maximum_cd
    if configuration.get("require_f_improvement"):
        checks["paired_f_improvement"] = f_gain > 0
    if legacy_gate:
        for check, description in (("paired_cd_improvement", "paired CD"), ("absolute_cd", "absolute CD"),
                                   ("paired_f_improvement", "F-score")):
            if checks.get(check) is False:
                raise ValueError(f"Strict held-out validation did not pass the preregistered {description} criterion")
    return {
        "admission": "explicit_research_gate" if legacy_gate else "protocol_only",
        "settings": configuration, "paired_cd_gain": cd_gain, "paired_f_gain_pp": f_gain,
        "diagnostic_check_passed": checks,
    }


def freeze(root, spec_path):
    if (root / LOCK).exists():
        raise FileExistsError("This round already has a selection lock")
    if (root / GROUP).exists() and any((root / GROUP).iterdir()):
        raise ValueError("A new round must have no test outputs before its lock")
    spec = read_json(spec_path)
    if spec["schema"] != 1 or spec["track"] not in TRACKS or tuple(spec["seeds"]) != SEEDS:
        raise ValueError("Expected frontier schema 1, benchmark track and seeds 17, 29, 43")
    scope = spec.get("execution_scope", "standalone")
    if scope not in ("standalone", "joint"):
        raise ValueError("Unknown test execution scope")
    validate_objective(spec["objective"])
    data_root, _, dataset = verify_data(spec["dataset"])
    evaluator = evaluator_identity()
    targets, rows = {}, {}
    for definition in spec["targets"]:
        target, scores = validate_target(root, data_root, spec["track"], definition, evaluator)
        if target["id"] in targets:
            raise ValueError(f"Target declared more than once: {target['id']}")
        targets[target["id"]], rows[target["id"]] = target, scores
    expected = {f"{role}-s{seed}" for role in ROLES for seed in SEEDS}
    if set(targets) != expected or len({target["validation_raw_inputs_gt_sha256"] for target in targets.values()}) != 1:
        raise ValueError("The full locked roles and seeds must share every validation raw input and target")
    paired_configurations(targets)
    for seed in SEEDS:
        assert_zero_velocity(rows[f"prior-s{seed}"], rows[f"zero_velocity-s{seed}"])
        validate_pair(rows[f"prior-s{seed}"], rows[f"flow-s{seed}"])
    val = {
        role: {
            metric: fmean(targets[f"{role}-s{seed}"]["strict_validation_macro"][metric] for seed in SEEDS)
            for metric in PRIMARY
        } for role in ROLES
    }
    validation = validation_policy(spec, val)
    locked = {
        "schema": 1, "track": spec["track"], "seeds": list(SEEDS),
        "objective": spec["objective"], "validation_gate": spec.get("validation_gate", {}),
        "validation_diagnostics": validation, "strict_validation_macro": val,
        "specification_sha256": sha256_file(spec_path), "dataset": dataset, "evaluator": evaluator,
        "targets": targets, "locked_utc": utc_now(), "execution_receipts_schema": EXECUTION_SCHEMA,
        "execution_scope": scope,
    }
    atomic_json(root / LOCK, locked, exclusive=True)
    return sha256_file(root / LOCK)


def read_lock(root):
    payload = (root / LOCK).read_bytes()
    lock = json.loads(payload)
    locked = utc_timestamp(lock["locked_utc"])
    if (
        lock["schema"] != 1 or lock["track"] not in TRACKS or tuple(lock["seeds"]) != SEEDS
        or lock.get("execution_receipts_schema", 1) not in (1, EXECUTION_SCHEMA)
        or lock.get("execution_scope", "standalone") not in ("standalone", "joint")
        or locked > datetime.now(timezone.utc)
    ):
        raise ValueError("Invalid frontier selection lock")
    validate_objective(lock["objective"])
    dataset = lock["dataset"]
    if (dataset["archive_sha256"], dataset["split_sha256"], dataset["overlap_sha256"]) != (ARCHIVE_SHA256, SPLIT_SHA256, OVERLAP_SHA256):
        raise ValueError("The lock does not identify the canonical PCN dataset")
    expected = {f"{role}-s{seed}" for role in ROLES for seed in SEEDS}
    if set(lock["targets"]) != expected:
        raise ValueError("Unexpected targets in a frontier lock")
    paired_configurations(lock["targets"])
    return lock, hashlib.sha256(payload).hexdigest()


def load_execution_lock(root):
    lock, digest = read_lock(root)
    if lock["evaluator"] != evaluator_identity():
        raise ValueError("Evaluator source or runtime differs from the lock")
    data_root, splits, dataset = verify_data(lock["dataset"])
    if dataset != lock["dataset"]:
        raise ValueError("Dataset receipt differs from the lock")
    return lock, digest, data_root, splits


@contextmanager
def exclusive_execution(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def assert_target_files(root, target):
    expected = target["frozen_files"]
    if frozen_files(root, expected) != expected:
        raise ValueError(f"Model source or weights differ from the selection lock for {target['id']}")
    val = inside(root, target["validation"])
    if (
        sha256_file(val / "evaluation.json") != target["validation_receipt_sha256"]
        or sha256_file(val / "per_object.csv") != target["validation_per_object_sha256"]
    ):
        raise ValueError(f"Validation evidence changed for {target['id']}")


def put_once(path, payload):
    try:
        atomic_json(path, payload, exclusive=True)
    except FileExistsError:
        if read_json(path) != payload:
            raise ValueError(f"Cannot resume using changed identity at {path}") from None


def prediction_digest(samples, cache):
    digest = hashlib.sha256()
    for sample in samples:
        xyz_sha = array_sha256(get_prediction(cache, sample))
        digest.update(sample.token.encode() + b"\0" + bytes.fromhex(xyz_sha))
    return digest.hexdigest()


def utc_timestamp(value):
    try:
        stamp = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError("Expected a recorded UTC timestamp") from None
    if stamp.utcoffset() != timezone.utc.utcoffset(stamp):
        raise ValueError("Expected a recorded UTC timestamp")
    return stamp


def check_timeline(*values):
    times = tuple(map(utc_timestamp, values))
    if times[-1] > datetime.now(timezone.utc) or any(first > following for first, following in zip(times, times[1:])):
        raise ValueError("Test execution evidence is out of chronological order")


def token_digest(pairs):
    digest = hashlib.sha256()
    for token, sha in pairs:
        digest.update(token.encode() + b"\0" + bytes.fromhex(sha))
    return digest.hexdigest()


def partial_digest(samples, root):
    return token_digest((sample.token, sha256_file(sample.partial_path(root))) for sample in samples)


def execution_intent(lock, lock_sha, target):
    files = json.dumps(target["frozen_files"], sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema": EXECUTION_SCHEMA, "selection_lock_sha256": lock_sha, "target_id": target["id"],
        "inference": target["inference"], "locked_utc": lock["locked_utc"],
        "frozen_files_sha256": hashlib.sha256(files).hexdigest(),
        "dataset_integrity_sha256": lock["dataset"]["integrity_sha256"],
    }


def check_start(start, intent):
    if (any(start.get(name) != value for name, value in intent.items())
            or not re.fullmatch(r"[0-9a-f]{32}", str(start.get("run_id")))):
        raise ValueError(f"Missing or changed start authorization for {intent['target_id']}")
    check_timeline(intent["locked_utc"], start.get("started_utc"))


def prepared_inputs(output, start, samples, data_root, tokens, *, existing=False):
    path = output / "input-ready.json"
    expected = {
        "schema": EXECUTION_SCHEMA, "run_id": start["run_id"],
        "started_sha256": sha256_file(output / "started.json"), "tokens_sha256": sha256_file(tokens),
        "raw_partials_sha256": partial_digest(samples, data_root),
    }
    if not existing and not path.exists():
        prepared = {**expected, "inputs_ready_utc": utc_now()}
        check_timeline(start["started_utc"], prepared["inputs_ready_utc"])
        put_once(path, prepared)
    prepared = read_json(path)
    if any(prepared.get(name) != value for name, value in expected.items()):
        raise ValueError("The canonical test inputs have changed since the first attempt")
    check_timeline(start["started_utc"], prepared.get("inputs_ready_utc"))
    return prepared


def attest_target(path, lock, lock_sha, target, *, seal=False):
    start = read_json(path / "started.json")
    inference = read_json(path / "inference-complete.json")
    receipt, rows = read_evaluation(path / "metrics")
    tokens_digest = hashlib.sha256("".join(f"{row['token']}\n" for row in rows.values()).encode()).hexdigest()
    if (
        start.get("selection_lock_sha256") != lock_sha or start.get("target_id") != target["id"]
        or start.get("inference") != target["inference"]
        or receipt["selection_lock_sha256"] != lock_sha or receipt["split"] != "test"
        or receipt["producer_sha256"] != target["validation_producer_sha256"]
        or any(inference.get(key) != value for key, value in start.items())
        or inference["prediction_xyz_sha256"] != receipt["predictions_sha256"]
        or inference["tokens_sha256"] != tokens_digest
    ):
        raise ValueError(f"Test receipt does not attest the locked target {target['id']}")

    if lock.get("execution_receipts_schema", 1) == 1:
        return receipt, rows, {"status": "legacy_missing_timeline"}

    check_start(start, execution_intent(lock, lock_sha, target))
    prepared_path = path / "input-ready.json"
    prepared = read_json(prepared_path)
    raw_digest = token_digest((row["token"], row["raw_partial_sha256"]) for row in rows.values())
    input_and_gt_digest = token_digest((row["token"], row["raw_partial_sha256"] + row["gt_pcd_sha256"])
                                      for row in rows.values())
    output_digest = token_digest((row["token"], row["prediction_xyz_sha256"]) for row in rows.values())
    if (
        prepared.get("schema") != EXECUTION_SCHEMA or prepared.get("run_id") != start["run_id"]
        or prepared.get("started_sha256") != sha256_file(path / "started.json")
        or prepared.get("tokens_sha256") != tokens_digest or prepared.get("raw_partials_sha256") != raw_digest
        or inference.get("input_ready_sha256") != sha256_file(prepared_path)
        or inference.get("raw_partials_sha256") != raw_digest or inference["prediction_xyz_sha256"] != output_digest
        or receipt["raw_inputs_gt_sha256"] != input_and_gt_digest
    ):
        raise ValueError(f"Test input or output fingerprints differ for {target['id']}")
    check_timeline(lock["locked_utc"], start["started_utc"], prepared.get("inputs_ready_utc"),
                   inference.get("inference_finished_utc"), receipt.get("started_utc"), receipt.get("finished_utc"))
    scored = {
        "schema": EXECUTION_SCHEMA, "run_id": start["run_id"], "selection_lock_sha256": lock_sha,
        "inference_complete_sha256": sha256_file(path / "inference-complete.json"),
        "evaluation_sha256": sha256_file(path / "metrics/evaluation.json"),
        "score_started_utc": receipt["started_utc"], "score_finished_utc": receipt["finished_utc"],
    }
    if seal:
        put_once(path / "scoring-complete.json", scored)
    elif read_json(path / "scoring-complete.json") != scored:
        raise ValueError(f"Final score cannot be bound to the same execution for {target['id']}")
    return receipt, rows, {"status": "verified", **scored}


def run_target(root, target_id, workers, *, phase="both"):
    if phase not in ("both", "predict", "verify", "score"):
        raise ValueError(f"Unknown target execution phase: {phase}")
    lock, lock_sha, data_root, splits = load_execution_lock(root)
    if lock.get("execution_receipts_schema", 1) != EXECUTION_SCHEMA:
        raise ValueError("Historical locks require their frozen executor. The report command can read their receipts.")
    if lock.get("execution_scope") == "joint" and phase == "both":
        raise ValueError("This lock requires the joint release predict and score commands")
    if target_id not in lock["targets"]:
        raise ValueError(f"Undeclared test target {target_id}")
    target = lock["targets"][target_id]
    assert_target_files(root, target)
    output = root / GROUP / target_id
    inference_receipt = output / "inference-complete.json"
    existing = phase in ("verify", "score")
    if existing and not inference_receipt.is_file():
        raise FileNotFoundError(f"No sealed inference for {target_id}")
    with exclusive_execution(output):
        if phase != "verify" and (output / "scoring-complete.json").exists():
            raise FileExistsError(f"Test is already complete for {target_id}")
        started_path = output / "started.json"
        intent = execution_intent(lock, lock_sha, target)
        if not existing and not started_path.exists():
            put_once(started_path, {**intent, "run_id": uuid4().hex, "started_utc": utc_now()})
        start = read_json(started_path)
        check_start(start, intent)
        samples = appearances(splits, "test")
        tokens = output / "test-view00.txt"
        canonical_tokens = "".join(f"{sample.token}\n" for sample in samples)
        if not existing and not tokens.exists():
            atomic_text(tokens, canonical_tokens)
        if tokens.read_text(encoding="utf-8") != canonical_tokens:
            raise ValueError("Canonical test roster changed during execution")
        # The inference driver receives only the published partial tree. Scoring opens GT after inference.
        partial_path = output / "input-only/test/partial"
        actual = data_root / "test/partial"
        if not existing and not partial_path.is_symlink() and not partial_path.exists():
            partial_path.parent.mkdir(parents=True, exist_ok=True)
            partial_path.symlink_to(actual, target_is_directory=True)
        if not partial_path.is_symlink() or partial_path.resolve() != actual.resolve():
            raise ValueError(f"Unexpected test input tree at {partial_path}")
        prepared = prepared_inputs(output, start, samples, data_root, tokens, existing=existing)
        cache = output / "predictions"
        if not existing:
            cache.mkdir(exist_ok=True)
            put_once(cache / PRODUCER, target["validation_profile"])
        if sha256_file(cache / PRODUCER) != target["validation_producer_sha256"]:
            raise ValueError("Test producer profile bytes differ from the fully scored validation profile")
        env = {
            "PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
            **target["environment"],
            "PCN_FRONTIER_SELECTION_LOCK": str(root / LOCK),
            "PCN_FRONTIER_SELECTION_LOCK_SHA256": lock_sha,
            "PCN_FRONTIER_TEST_TARGET": target_id,
            "PCN_FRONTIER_TEST_RUN_ID": start["run_id"],
            "PCN_FRONTIER_TEST_INPUT_ROOT": str(output / "input-only"),
            "PCN_FRONTIER_TEST_TOKENS": str(tokens),
            "PCN_FRONTIER_TEST_CACHE": str(cache),
        }
        new_inference = not inference_receipt.is_file()
        if existing and new_inference:
            raise FileNotFoundError(f"No sealed inference for {target_id}")
        if new_inference:
            if (output / "metrics/evaluation.json").exists():
                raise ValueError("An existing test score is missing its sealed inference receipt")
            with (output / "inference.log").open("ab") as log:
                subprocess.run(
                    target["command"], cwd=inside(root, target["working_directory"]), env=env, check=True,
                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                )
            if (sha256_file(tokens) != prepared["tokens_sha256"]
                    or partial_digest(samples, data_root) != prepared["raw_partials_sha256"]):
                raise ValueError("Canonical test inputs changed during inference")
        assert_target_files(root, target)
        if sha256_file(cache / PRODUCER) != target["validation_producer_sha256"]:
            raise ValueError("Inference changed the locked cache identity")
        identity = {
            **start, "tokens_sha256": prepared["tokens_sha256"], "raw_partials_sha256": prepared["raw_partials_sha256"],
            "input_ready_sha256": sha256_file(output / "input-ready.json"),
            "prediction_xyz_sha256": prediction_digest(samples, cache),
        }
        if new_inference:
            put_once(inference_receipt, {**identity, "inference_finished_utc": utc_now()})
        sealed = read_json(inference_receipt)
        if any(sealed.get(name) != value for name, value in identity.items()):
            raise ValueError("Sealed test inference differs from the current inputs or predictions")
        check_timeline(prepared["inputs_ready_utc"], sealed.get("inference_finished_utc"))
        if phase in ("predict", "verify"):
            return sealed
        if not (output / "metrics/evaluation.json").exists():
            score_cache(data_root, samples, splits.overlap_keys["test"], cache, output / "metrics", workers,
                        lock_sha256=lock_sha)
        receipt, _, _ = attest_target(output, lock, lock_sha, target, seal=True)
        return receipt


def report(root, *, joint=False):
    lock, lock_sha = read_lock(root)
    if lock.get("execution_scope") == "joint" and not joint:
        raise ValueError("This lock requires the joint release report command")
    roles = {role: {} for role in ROLES}
    metrics = {role: {} for role in ROLES}
    raw_digests = set()
    execution = {}
    for target_id, target in lock["targets"].items():
        path = root / GROUP / target_id
        receipt, rows, execution[target_id] = attest_target(path, lock, lock_sha, target)
        raw_digests.add(receipt["raw_inputs_gt_sha256"])
        roles[target["role"]][target["seed"]] = rows
        metrics[target["role"]][target["seed"]] = {
            cohort: receipt[summary]["category_macro"]
            for cohort, summary in (("official", "summary"), ("strict", "strict_summary"))
        }
    if len(raw_digests) != 1:
        raise ValueError("Locked metrics do not share identical canonical input and ground-truth fingerprints")
    run_ids = [record["run_id"] for record in execution.values() if record["status"] == "verified"]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Independent test targets cannot share the same execution ID")
    for seed in SEEDS:
        assert_zero_velocity(roles["prior"][seed], roles["zero_velocity"][seed])
    paired = paired_results(roles["prior"], roles["flow"])
    scores = {metric: fmean(metrics["flow"][seed]["official"][metric] for seed in SEEDS) for metric in PRIMARY}
    objective = lock["objective"]
    comparisons = {}
    for metric, score in scores.items():
        reference = objective[metric]
        limit = reference["threshold"]
        rounding = 0.5 * 10 ** (-reference["reference"]["decimal_places"]) * reference["reported_to_metric_scale"]
        lower_is_better = reference["operator"] == "<"
        conservative_limit = limit - rounding if lower_is_better else limit + rounding
        paired_delta = paired["official"]["category_macro_delta"]["mean_across_seeds"][metric]
        comparisons[metric] = {
            "score": score,
            "threshold": limit,
            "threshold_full_rounding_interval": conservative_limit,
            "exceeds_displayed_reference": score < limit if lower_is_better else score > limit,
            "exceeds_full_rounding_interval": score < conservative_limit if lower_is_better else score > conservative_limit,
            "paired_point_estimate_improved": paired_delta < 0 if lower_is_better else paired_delta > 0,
        }
    joint = all(comparison["exceeds_displayed_reference"] for comparison in comparisons.values())
    paired_joint = all(comparison["paired_point_estimate_improved"] for comparison in comparisons.values())
    payload = {
        "schema": 2, "track": lock["track"], "selection_lock_sha256": lock_sha,
        "execution_timeline_verified": all(record["status"] == "verified" for record in execution.values()),
        "execution_evidence": execution,
        "validation_diagnostics": lock.get("validation_diagnostics"),
        "objective": objective, "metrics_by_role_and_seed": metrics, "zero_velocity_bitwise": True,
        "paired_flow_minus_prior": paired, "flow_official_macro": scores, "reference_comparisons": comparisons,
        "joint_reference_exceeded": joint,
        "joint_full_rounding_interval_exceeded": all(comparison["exceeds_full_rounding_interval"] for comparison in comparisons.values()),
        "joint_paired_point_estimate_improved": paired_joint,
        "clean_track_joint_reference_and_paired_gain": lock["track"] == "clean" and joint and paired_joint,
        "public_release_track_joint_reference_and_paired_gain": lock["track"] == "public-release" and joint and paired_joint,
    }
    atomic_json(root / GROUP / "report.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    sub = parser.add_subparsers(dest="operation", required=True)
    freeze_parser = sub.add_parser("freeze")
    freeze_parser.add_argument("--spec", type=Path, required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--target", required=True)
    run_parser.add_argument("--workers", type=int, default=8)
    sub.add_parser("report")
    args = parser.parse_args()
    root = args.round_root.resolve(strict=True)
    if args.operation == "freeze":
        print(freeze(root, args.spec))
    elif args.operation == "run":
        run_target(root, args.target, args.workers)
    else:
        summary = report(root)
        print(json.dumps(summary["reference_comparisons"], indent=2))


if __name__ == "__main__":
    main()
