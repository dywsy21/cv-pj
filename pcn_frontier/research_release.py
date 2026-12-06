"""Lock and execute the separate, single-seed short-warp benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from uuid import uuid4

from . import release as joint
from .adapter import (
    COUNTS, appearances, array_sha256, atomic_json, bind_cache, get_prediction,
    put_prediction, read_json, sha256_file,
)
from .compare import paired_results, read_evaluation, validate_pair
from .evaluate import PRIMARY, score_cache, utc_now
from .locked_bridge import content_prediction, prepare_requests, worker_profile
from .selection import (
    LOCK, assert_zero_velocity, check_timeline, evaluator_identity, exclusive_execution,
    frozen_files, put_once, token_digest, validate_objective, verify_data,
)


STUDY = "short-warp-s17"
SEED = 17
ROLES = ("Qstar", "A-off", "B-off", "A", "B")
FIELD_CALLS = 4
POSTPROCESS_STEPS = 3
TRAIN_UPDATES = 1280
TRAIN_OBJECTS = 5120
MAIN_PLAN = "f60a25d3629ffde25dd4b05346931f716a12aa571abdeb1d1a3401248a19c9a3"
PUBLIC_LOCK = "620f3a9522e76c19c60e4aa9ff76651ef1788c5c08cc1b70fed74cffe568b763"
PROSPECTIVE_GATE = "0def3f20cd5198dd8c7c7de61e6600d760a239d6e52a5080e12ea431f9741c76"
STUDY_PLAN = "df891690dc2e2439b9087eb6f872bce2e862393cb441b86ab7f26e9ad31d7a2a"
LITERATURE_REFERENCE = "a174850ff25a587c9bb021b05bd6afd7f56acf5d629ec80b18c3983a431c72e9"
EXPOSURE = "public_author_test_selected_upstream"
EVIDENCE = (
    "study_plan", "prospective_gate", "validation_timeline", "validation_summary", "validation_rows",
    "validation_raw_seal", "validation_mls_seal", "validation_bitwise_replay", "training_audit",
    "train_A", "train_B", "native_rehearsal", "core_plan", "public_selection_lock", "literature_reference",
)
PREDICTIONS = "research-predictions-sealed.json"
UNAVAILABLE = "research-prediction-unavailable.json"
COMMON = "common-prediction-seal.json"
REVEAL = "common-release-report.json"
SCORE_INCOMPLETE = "research-score-incomplete.json"


def json_value(value):
    return json.loads(json.dumps(value, allow_nan=False))


def validation_admission(summary):
    strict = summary["results"]["strict797"]["MLS"]["paired"]
    pairs = {}
    for name in ("B_minus_A", "B_minus_Qstar"):
        cd = strict[name]["cd"]
        f_score = strict[name]["f_pct"]
        for metric in (cd, f_score):
            low, high = metric["ci95"]
            if metric["objects"] != COUNTS["val"][1] or not low <= metric["delta"] <= high:
                raise ValueError(f"Invalid strict validation interval for {name}")
        pairs[name] = {"cd_ci95": cd["ci95"], "f_pp_ci95": f_score["ci95"]}
    cd_advantage = all(row["cd_ci95"][1] < 0 and row["f_pp_ci95"][0] >= -0.05 for row in pairs.values())
    f_advantage = all(row["f_pp_ci95"][0] > 0 and row["cd_ci95"][1] <= 0.015 for row in pairs.values())
    gates = {"CD_advantage_and_F_noninferiority": cd_advantage, "F_advantage_and_CD_noninferiority": f_advantage}
    if not any(gates.values()) or summary["qualify"] is not True or summary["frozen_booleans"] != gates:
        raise ValueError("The fixed pair did not meet its preregistered validation criteria")
    return {"strict797": pairs, "gates": gates}


def canonical_identity(root, specification):
    spec = read_json(specification)
    if (spec["schema"], spec["study"], spec["seed"], spec["upstream_exposure"]) != (1, STUDY, SEED, EXPOSURE):
        raise ValueError("Expected the independent public-upstream seed-17 study")
    directory = Path(spec["original_release_root"])
    if not directory.is_absolute() or directory != directory.resolve() or directory == root:
        raise ValueError("The unchanged original release needs a separate absolute root")
    _, _, dataset = verify_data(spec["dataset"])
    paths = {name: joint.checked_file(spec["evidence"][name]) for name in EVIDENCE}
    for name, expected in (("core_plan", MAIN_PLAN), ("public_selection_lock", PUBLIC_LOCK),
                           ("prospective_gate", PROSPECTIVE_GATE), ("study_plan", STUDY_PLAN),
                           ("literature_reference", LITERATURE_REFERENCE)):
        if spec["evidence"][name]["sha256"] != expected:
            raise ValueError(f"Changed preregistration or original selection evidence: {name}")
    public = read_json(paths["public_selection_lock"])
    if public["dataset"] != dataset or public["track"] != "public-release" or public["execution_scope"] != "joint":
        raise ValueError("The inherited carrier must come from the originally locked public track")
    validate_objective(spec["objective"])
    if spec["objective"] != read_json(paths["literature_reference"]):
        raise ValueError("This study uses the frozen displayed and conservative literature comparisons")
    if set(spec["models"]) != {"carrier", "A", "B"}:
        raise ValueError("The study binds exactly the carrier and two original final students")
    models = {role: joint.checked_file(record) for role, record in spec["models"].items()}
    model_sha = {role: item["sha256"] for role, item in spec["models"].items()}
    if len(set(model_sha.values())) != 3 or model_sha["carrier"] != public["targets"]["flow-s17"]["inference"]["checkpoint_sha256"]:
        raise ValueError("Carrier and students have unexpected weight identities")
    training = {}
    for role in ("A", "B"):
        record = read_json(paths[f"train_{role}"])
        identity = dict(record["identity"])
        if (record["complete"] is not True or record["actual_step"] != TRAIN_UPDATES
                or record["checkpoint_sha256"] != model_sha[role] or identity.pop("role") != role
                or identity["seed"] != SEED or identity["objects"] != TRAIN_OBJECTS
                or identity["frozen_carrier_sha256"] != model_sha["carrier"]):
            raise ValueError(f"Unexpected fixed training endpoint: {role}")
        training[role] = identity
    if training["A"] != training["B"]:
        raise ValueError("The two students do not have the same recorded training identity")
    summary = read_json(paths["validation_summary"])
    checks = {"paired_table_sha256": "validation_rows", "input_prediction_receipt_sha256": "validation_raw_seal",
              "input_final_mls_receipt_sha256": "validation_mls_seal"}
    if (any(summary[name] != spec["evidence"][key]["sha256"] for name, key in checks.items())
            or summary["sample_weights_sha256"] != {role: model_sha[role] for role in ("A", "B")}):
        raise ValueError("Validation scores differ from the frozen coordinates, rows, or weights")
    check_timeline(summary["final_mls_sealed_utc"], summary["gt_association_opened_utc"], utc_now())
    admission = validation_admission(summary)
    rehearsal = read_json(paths["native_rehearsal"])
    coordinates = rehearsal["independent_cold_single_vs_batch_final_coordinates"]
    if (set(coordinates) != set(ROLES) or not all(row["bitwise"] is True for row in coordinates.values())
            or rehearsal["renamed_and_recovered_coordinate_equality"] is not True
            or rehearsal["input_labels_or_scoring_files_observed_in_syscall_trace"]):
        raise ValueError("Require the real validation-only native and resume proof for all five roles")
    profile_path = joint.checked_file(spec["native_profile"])
    profile = read_json(profile_path)
    if ({role: Path(value["path"]).resolve() for role, value in profile["students"].items()}
            != {role: models[role] for role in ("A", "B")} or
            {role: value["sha256"] for role, value in profile["students"].items()}
            != {role: model_sha[role] for role in ("A", "B")}):
        raise ValueError("The anonymous worker profile names different students")
    carrier_path = joint.checked_file(profile["carrier_profile"])
    carrier = read_json(carrier_path)
    carrier_weight = carrier["checkpoints"][str(SEED)]
    postprocess = carrier["postprocessing"]
    if (joint.file_identity(carrier_weight["path"]) != spec["models"]["carrier"]
            or carrier_weight["sha256"] != model_sha["carrier"]
            or carrier["input_key"] != joint.CONTENT_KEY or carrier.get("validation_parent_snapshot")
            or carrier["sampling_seed"] != SEED or carrier["nfe"] != FIELD_CALLS or carrier["solver"] != "euler"
            or postprocess["steps"] != POSTPROCESS_STEPS
            or postprocess["sha256"] != public["targets"]["flow-s17"]["inference"]["mls_sha256"]):
        raise ValueError("The worker profile must generate the original carrier from raw content")
    tracked = spec["worker_files"]
    if not tracked or any(not Path(value).is_absolute() for value in tracked) or frozen_files(root, tracked) != tracked:
        raise ValueError("Missing or changed worker files")
    worker_path = joint.checked_file(spec["worker_spec"])
    command, _ = worker_profile(worker_path, {"dataset": dataset}, tracked)
    if (command[-4:] != ["--profile", str(profile_path), "--target", "all"]
            or not any(Path(item).is_absolute() and tracked.get(item) == profile["worker_sha256"] for item in command)
            or any(tracked.get(str(path)) != sha256_file(path) for path in (*models.values(), worker_path, profile_path, carrier_path))):
        raise ValueError("Lock the exact five-role command, code, and profiles")
    for name, path in spec["runtime_scratch"].items():
        if name not in ("TMPDIR", "XDG_CACHE_HOME") or not Path(path).resolve().is_relative_to(root / "runtime"):
            raise ValueError("Runtime scratch must remain inside the independent workspace")
    if not Path(profile["cache_root"]).resolve().is_relative_to(root / "runtime"):
        raise ValueError("The formal content cache must be private to this newly registered run")
    return {
        **spec, "dataset": dataset, "roles": list(ROLES), "counts": list(COUNTS["test"]),
        "input_key": joint.CONTENT_KEY, "evaluator": evaluator_identity(),
        "input_view": 0, "solver": "euler", "carrier_field_calls": FIELD_CALLS,
        "student_field_calls": {role: 0 if role == "Qstar" else FIELD_CALLS for role in ROLES},
        "mls_steps": POSTPROCESS_STEPS, "validation_admission": admission,
        "executor_sha256": sha256_file(Path(__file__)), "joint_executor_sha256": sha256_file(Path(joint.__file__)),
        "specification": joint.file_identity(specification),
    }


def freeze(root, specification, audit):
    with exclusive_execution(root):
        if (root / LOCK).exists() or (root / "run").exists():
            raise FileExistsError("This independent run already has an identity")
        identity = canonical_identity(root, specification)
        receipt = read_json(audit)
        if (receipt["verdict"] != "pass" or receipt["study"] != STUDY
                or receipt["specification_sha256"] != identity["specification"]["sha256"]):
            raise ValueError("The independent pre-freeze review must bind this exact specification")
        for evidence in receipt["evidence"]:
            joint.checked_file(evidence)
        if not receipt["evidence"]:
            raise ValueError("The review lacks an independently addressable receipt")
        locked = utc_now()
        check_timeline(receipt["reviewed_utc"], locked)
        result = {**identity, "locked_utc": locked, "independent_review": joint.file_identity(audit)}
        atomic_json(root / LOCK, result, exclusive=True)
        return result


def read_lock(root):
    lock = read_json(root / LOCK)
    draft = joint.checked_file(lock["specification"])
    expected = canonical_identity(root, draft)
    if any(lock.get(key) != value for key, value in expected.items()):
        raise ValueError("The independent selection lock no longer matches its exact static evidence")
    joint.checked_file(lock["independent_review"])
    check_timeline(lock["locked_utc"], utc_now())
    return lock, sha256_file(root / LOCK)


def original_context(lock):
    root = Path(lock["original_release_root"])
    release, digest, selected, failures = joint.read_release(root)
    public = release["tracks"]["public-release"]
    if (release["plan"]["sha256"] != MAIN_PLAN or release["dataset"] not in (None, lock["dataset"])
            or public["state"] == "selected" and public["selection_lock_sha256"] != PUBLIC_LOCK):
        raise ValueError("Original qualified decisions do not match the independent enrollment")
    return root, release, digest, selected, failures


def prepared(root, lock, start):
    data_root, splits, _ = verify_data(lock["dataset"])
    samples = appearances(splits, "test")
    if len(samples) != COUNTS["test"][0] or len(set(samples)) != len(samples) or any(sample.view for sample in samples):
        raise ValueError("The full unique official view00 roster is required")
    opaque = root / "run/opaque"
    private = root / "run/private"
    opaque.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    manifest, opaque_sha, private_sha, rows = prepare_requests(samples, data_root, opaque, private)
    ordered_tokens = "".join(f"{sample.token}\n" for sample in samples).encode()
    bindings = {"run_id": start["run_id"], "opaque_manifest_sha256": opaque_sha, "private_map_sha256": private_sha,
                "raw_partials_sha256": token_digest((row["token"], row["raw_pcd_sha256"]) for row in rows),
                "tokens_sha256": hashlib.sha256(ordered_tokens).hexdigest(), "official_count": len(samples)}
    put_once(root / "run/inputs-sealed.json", bindings)
    return samples, manifest, rows, bindings, splits.overlap_keys["test"]


def seal_worker(lock, results, samples, rows, bindings, canonical_cache):
    fingerprints = list(dict.fromkeys(row["raw_pcd_sha256"] for row in rows))
    expected_names = {f"{key}.npy" for key in fingerprints}
    completion = read_json(results / ".complete.json")
    roles = set(lock["roles"])
    if (completion["profile_sha256"] != lock["native_profile"]["sha256"]
            or completion["manifest_sha256"] != bindings["opaque_manifest_sha256"] or completion["rows"] != len(rows)
            or completion["distinct_raw_sha256"] != len(fingerprints) or set(completion["coordinate_digests"]) != roles):
        raise ValueError("The worker did not complete all declared roles over the anonymous input")
    for role in ROLES:
        if {item.name for item in (results / role).glob("*.npy")} != expected_names:
            raise ValueError(f"Unexpected anonymous roster for {role}")
    expected_students = {name: lock["models"][name]["sha256"] for name in ("A", "B")}
    carrier = lock["models"]["carrier"]["sha256"]
    coordinate_shas = {role: {} for role in ROLES}
    sidecar_shas = {role: {} for role in ROLES}
    for key in fingerprints:
        prior = None
        for role in ROLES:
            folder = results / role
            path = folder / ".receipts" / f"{key}.json"
            if path.is_symlink():
                raise ValueError("Anonymous sidecars must be regular files")
            row = read_json(path)
            points = content_prediction(folder, key)
            post = array_sha256(points)
            calls = lock["student_field_calls"][role]
            if (row["target"] != role or row["profile_sha256"] != lock["native_profile"]["sha256"]
                    or row["raw_pcd_sha256"] != key or row["carrier_weight_sha256"] != carrier
                    or row["student_weights_sha256"] != expected_students or row["seed"] != SEED
                    or row["student_step"] != TRAIN_UPDATES or row["sample_input_count"] != 1 or row["native_input_batch"] != 1
                    or row["carrier_velocity_calls"] != FIELD_CALLS or row["student_velocity_calls"].get(role, 0) != calls
                    or row["total_velocity_calls"] != FIELD_CALLS + calls or row["postprocess_steps"] != POSTPROCESS_STEPS
                    or row["gain"] != (0 if role.endswith("-off") else 1) or row["cloud_sha256"]["xyz"] != post):
                raise ValueError(f"Inconsistent one-scan worker evidence for {role}/{key}")
            if prior is None:
                prior = (row["qstar_preMLS_sha256"], post, row["parents_sha256"], row["raw_xyz_sha256"])
                if row["raw_endpoint_sha256"] != prior[0]:
                    raise ValueError("The Qstar role did not return the shared carrier")
            if ((row["qstar_preMLS_sha256"], row["parents_sha256"], row["raw_xyz_sha256"]) != (prior[0], *prior[2:])
                    or role.endswith("-off") and (row["raw_endpoint_sha256"], post) != prior[:2]):
                raise ValueError(f"Different shared carrier or non-identity positive-NFE OFF for {role}/{key}")
            coordinate_shas[role][key] = post
            sidecar_shas[role][key] = sha256_file(path)
    index = {}
    for role in ROLES:
        values = coordinate_shas[role]
        anonymous = token_digest((key, values[key]) for key in fingerprints)
        # The anonymous worker digests raw SHA bytes, without the canonical token separator.
        worker_digest = hashlib.sha256(b"".join(bytes.fromhex(key + values[key]) for key in fingerprints)).hexdigest()
        if completion["coordinate_digests"][role] != worker_digest:
            raise ValueError(f"Changed anonymous coordinate digest for {role}")
        cache = canonical_cache / role
        bind_cache(cache, {"study": STUDY, "role": role, "seed": SEED, "input_key": joint.CONTENT_KEY,
                           "weight_sha256": {"carrier": carrier, **expected_students},
                           "runtime_profile_sha256": lock["native_profile"]["sha256"]})
        pairs = []
        for sample, row in zip(samples, rows, strict=True):
            key = row["raw_pcd_sha256"]
            if not sample.cache_path(cache).is_file():
                put_prediction(cache, sample, content_prediction(results / role, key))
            if array_sha256(get_prediction(cache, sample)) != values[key]:
                raise ValueError(f"The mapped {role} output changed for {sample.token}")
            pairs.append((sample.token, values[key]))
        index[role] = {"prediction_xyz_sha256": token_digest(pairs), "anonymous_coordinates_sha256": anonymous,
                       "sidecars_sha256": token_digest(sidecar_shas[role].items())}
    return index


def predict(root):
    with exclusive_execution(root):
        lock, digest = read_lock(root)
        original, release, release_digest, _, _ = original_context(lock)
        if (root / PREDICTIONS).is_file():
            return read_prediction(root, digest, release_digest)
        if (root / UNAVAILABLE).exists() or (original / joint.SCORE_START).exists():
            raise ValueError("Prediction cannot begin after a closure or the original scoring phase")
        start_path = root / "run/started.json"
        identity = {"research_lock_sha256": digest, "original_release_lock_sha256": release_digest}
        if not start_path.exists():
            put_once(start_path, {**identity, "run_id": uuid4().hex, "started_utc": utc_now()})
        start = read_json(start_path)
        if any(start[name] != value for name, value in identity.items()):
            raise ValueError("The same research execution cannot switch either lock")
        check_timeline(max(lock["locked_utc"], release["decision_utc"]), start["started_utc"])
        samples, manifest, rows, bindings, _ = prepared(root, lock, start)
        opaque = manifest.parent.parent
        results = opaque / "output"
        command, env = worker_profile(Path(lock["worker_spec"]["path"]), lock, lock["worker_files"])
        if not (results / ".complete.json").exists():
            env.update(lock["runtime_scratch"])
            for path in lock["runtime_scratch"].values():
                Path(path).mkdir(parents=True, exist_ok=True)
            argv = [*command, "--inputs", str(manifest), "--output", str(results)]
            with (root / "run/worker.log").open("ab") as log:
                subprocess.run(argv, env=env, cwd=opaque, check=True, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT)
        if sha256_file(manifest) != bindings["opaque_manifest_sha256"] or sha256_file(root / "run/private/map.csv") != bindings["private_map_sha256"]:
            raise ValueError("The worker changed the anonymous input or private binding")
        for row in rows:
            path = manifest.parent / row["file"]
            if path.is_symlink() or sha256_file(path) != row["raw_pcd_sha256"]:
                raise ValueError("The worker changed a staged raw scan")
        roles = seal_worker(lock, results, samples, rows, bindings, root / "run/canonical")
        result = {**identity, **bindings, "started_utc": start["started_utc"], "roles": roles,
                  "duplicate_raw_aliases_share_output": len(rows) - len({row["raw_pcd_sha256"] for row in rows}),
                  "worker_complete_sha256": sha256_file(results / ".complete.json"), "sealed_utc": utc_now()}
        put_once(root / PREDICTIONS, result)
        return result


def read_prediction(root, lock_digest, release_digest):
    result = read_json(root / PREDICTIONS)
    start = read_json(root / "run/started.json")
    if (result["research_lock_sha256"] != lock_digest or result["original_release_lock_sha256"] != release_digest
            or set(result["roles"]) != set(ROLES) or result["run_id"] != start["run_id"]
            or result["started_utc"] != start["started_utc"] or result["official_count"] != COUNTS["test"][0]):
        raise ValueError("The five-role seal has a different execution identity")
    check_timeline(start["started_utc"], result["sealed_utc"], utc_now())
    return result


def main_prediction(original, release, digest, selected, failures):
    value = read_json(original / joint.PREDICTIONS)
    entries = value["predictions"]
    if (value["release_lock_sha256"] != digest or value["unavailable_tracks"] != failures
            or set(entries) != set(selected) - set(failures)):
        raise ValueError("Original prediction seal does not match both final decisions")
    inputs = set()
    for track, records in entries.items():
        track_root, lock, _ = selected[track]
        if set(records) != set(lock["targets"]):
            raise ValueError(f"The original prediction seal omits a {track} role")
        for role, row in records.items():
            if sha256_file(joint.target_path(track_root, role) / "inference-complete.json") != row["inference_receipt_sha256"]:
                raise ValueError(f"The original inference receipt changed for {track}/{role}")
            check_timeline(release["decision_utc"], row["inference_finished_utc"], value["sealed_utc"])
            inputs.add((row["tokens_sha256"], row["raw_partials_sha256"]))
    if len(inputs) > 1:
        raise ValueError("The original role inputs differ")
    return value, inputs


def research_absence(root, lock_digest, original, release, release_digest):
    value = read_json(root / UNAVAILABLE)
    receipt = joint.checked_file(value["decision"]["receipt"])
    decision = joint.unavailable(receipt, STUDY, release["qualification_cutoff_utc"], "predict")
    expected = {"research_lock_sha256": lock_digest, "original_release_lock_sha256": release_digest, "decision": decision}
    start_path = root / "run/started.json"
    run_id = read_json(start_path)["run_id"] if start_path.is_file() else None
    record = read_json(receipt)
    if (value != expected or run_id != record["target_run_id"]
            or record["selection_lock_sha256"] != lock_digest or (root / PREDICTIONS).exists()):
        raise ValueError("A research failure cannot replace eligible sealed predictions or a different run")
    if (original / joint.SCORE_START).exists():
        check_timeline(decision["closed_utc"], read_json(original / joint.SCORE_START)["first_scoring_utc"])
    return value


def record_unavailable(root, receipt):
    with exclusive_execution(root):
        lock, lock_digest = read_lock(root)
        original, release, release_digest, _, _ = original_context(lock)
        if any(path.exists() for path in (root / COMMON, root / PREDICTIONS, original / joint.SCORE_START,
                                          root / "run/opaque/output/.complete.json")):
            raise ValueError("A complete prediction or started score cannot be withdrawn")
        start_path = root / "run/started.json"
        start = read_json(start_path) if start_path.is_file() else {"run_id": None, "started_utc": release["decision_utc"]}
        fault = read_json(receipt)
        if fault["target_run_id"] != start["run_id"] or fault["selection_lock_sha256"] != lock_digest:
            raise ValueError("The actual fault evidence must belong to this research execution")
        decision = joint.unavailable(receipt, STUDY, release["qualification_cutoff_utc"], "predict")
        check_timeline(start["started_utc"], fault["first_confirmed_fault_utc"], decision["closed_utc"])
        value = {"research_lock_sha256": lock_digest, "original_release_lock_sha256": release_digest, "decision": decision}
        put_once(root / UNAVAILABLE, value)
        return value


def common_context(root, *, create=False):
    lock, lock_digest = read_lock(root)
    original, release, release_digest, selected, failures = original_context(lock)
    old, inputs = main_prediction(original, release, release_digest, selected, failures)
    prediction = None
    if (root / UNAVAILABLE).exists():
        absence = research_absence(root, lock_digest, original, release, release_digest)
        short = {"state": "unavailable", "evidence_sha256": sha256_file(root / UNAVAILABLE), **absence}
        finished = absence["decision"]["closed_utc"]
    else:
        prediction = read_prediction(root, lock_digest, release_digest)
        if inputs and (prediction["tokens_sha256"], prediction["raw_partials_sha256"]) not in inputs:
            raise ValueError("Original and independent predictions do not share the same official raw scans")
        short = {"state": "predictions_sealed", "evidence_sha256": sha256_file(root / PREDICTIONS)}
        finished = prediction["sealed_utc"]
    expected = {"original_release_lock_sha256": release_digest, "original_predictions_sha256": sha256_file(original / joint.PREDICTIONS),
                "research_lock_sha256": lock_digest, "research_prediction_state": short}
    path = root / COMMON
    if create and not path.exists():
        if (original / joint.SCORE_START).exists() or (root / joint.SCORE_START).exists():
            raise ValueError("A score phase began before the independent and original prediction receipts were joined")
        if prediction is not None:
            verified_scoring_inputs(root, lock, prediction)
        put_once(path, {**expected, "sealed_utc": utc_now()})
    value = read_json(path)
    if any(value[name] != item for name, item in expected.items()):
        raise ValueError("The combined prediction receipt has changed")
    for stamp in (old["sealed_utc"], finished):
        check_timeline(stamp, value["sealed_utc"], utc_now())
    if (original / joint.SCORE_START).exists():
        check_timeline(value["sealed_utc"], read_json(original / joint.SCORE_START)["first_scoring_utc"], utc_now())
    return lock, original, value, prediction


def verified_scoring_inputs(root, lock, prediction):
    samples, _, _, bindings, excluded = prepared(root, lock, read_json(root / "run/started.json"))
    if any(prediction[name] != value for name, value in bindings.items()):
        raise ValueError("The scoring roster changed after both prediction phases")
    cache = root / "run/canonical"
    for role, expected in prediction["roles"].items():
        digest = token_digest((sample.token, array_sha256(get_prediction(cache / role, sample))) for sample in samples)
        if digest != expected["prediction_xyz_sha256"]:
            raise ValueError(f"A sealed {role} prediction changed before scoring")
    return samples, cache, excluded


def score(root, workers):
    with exclusive_execution(root):
        lock, _, common, prediction = common_context(root)
        if prediction is None:
            raise ValueError("The recorded prediction failure has no sealed output to score")
        if (root / SCORE_INCOMPLETE).exists():
            raise ValueError("The independent scoring failure has already been disclosed")
        samples, cache, excluded = verified_scoring_inputs(root, lock, prediction)
        start_path = root / joint.SCORE_START
        if not start_path.exists():
            if any((root / f"run/score/{role}/evaluation.json").exists() for role in ROLES):
                raise ValueError("A final score exists outside the jointly authorized phase")
            put_once(start_path, {"common_prediction_sha256": sha256_file(root / COMMON),
                                  "run_id": prediction["run_id"], "first_scoring_utc": utc_now()})
        start = check_score_start(root, common, prediction)
        data_root = Path(lock["dataset"]["root"])
        scores = {}
        for role in ROLES:
            output = root / "run/score" / role
            if not (output / "evaluation.json").exists():
                score_cache(data_root, samples, excluded, cache / role, output, workers,
                            lock_sha256=prediction["research_lock_sha256"])
            item, _ = check_score(root, role, start, prediction)
            scores[role] = {"evaluation_sha256": sha256_file(output / "evaluation.json"),
                            "per_object_sha256": item["per_object_sha256"], "finished_utc": item["finished_utc"],
                            "raw_inputs_gt_sha256": item["raw_inputs_gt_sha256"]}
        if len({item["raw_inputs_gt_sha256"] for item in scores.values()}) != 1:
            raise ValueError("The independent scores do not use the same raw scans and GT")
        file = root / joint.SCORES
        expected = {"scoring_start_sha256": sha256_file(start_path), "scores": scores}
        if not file.exists():
            put_once(file, {**expected, "sealed_utc": utc_now()})
        sealed = read_json(file)
        if any(sealed[name] != value for name, value in expected.items()):
            raise ValueError("The independent score receipt changed")
        return sealed


def check_score_start(root, common, prediction):
    start = read_json(root / joint.SCORE_START)
    if start["common_prediction_sha256"] != sha256_file(root / COMMON) or start["run_id"] != prediction["run_id"]:
        raise ValueError("Scoring must follow the exact common prediction receipt")
    check_timeline(common["sealed_utc"], start["first_scoring_utc"], utc_now())
    return start


def check_score(root, role, start, prediction):
    output = root / "run/score" / role
    item, rows = read_evaluation(output)
    if (item["split"] != "test" or item["selection_lock_sha256"] != prediction["research_lock_sha256"]
            or item["predictions_sha256"] != prediction["roles"][role]["prediction_xyz_sha256"]):
        raise ValueError(f"Score cannot be bound to the frozen {role} predictions")
    check_timeline(start["first_scoring_utc"], item["started_utc"], item["finished_utc"], utc_now())
    return item, rows


def record_score_incomplete(root, receipt):
    with exclusive_execution(root):
        _, original, common, prediction = common_context(root)
        if prediction is None or (root / joint.SCORES).exists():
            raise ValueError("Only an unfinished score from a sealed, eligible prediction can be closed here")
        release = read_json(original / joint.RELEASE_LOCK)
        decision = joint.unavailable(receipt, STUDY, release["qualification_cutoff_utc"], "score")
        fault = read_json(receipt)
        if (fault["target_run_id"] != prediction["run_id"]
                or fault["selection_lock_sha256"] != prediction["research_lock_sha256"]):
            raise ValueError("A scoring failure must belong to the previously sealed research run")
        check_timeline(common["sealed_utc"], fault["first_confirmed_fault_utc"], decision["closed_utc"])
        completed = {}
        for role in ROLES:
            dataset = root / "run/score" / role
            if (dataset / "evaluation.json").exists():
                start = check_score_start(root, common, prediction)
                item, _ = check_score(root, role, start, prediction)
                completed[role] = {"evaluation": joint.file_identity(dataset / "evaluation.json"),
                                   "table": joint.file_identity(dataset / "per_object.csv"),
                                   "official1200": item["summary"]["category_macro"],
                                   "strict1189": item["strict_summary"]["category_macro"]}
        if len(completed) == len(ROLES):
            raise ValueError("Recover the seal for all five completed score tables")
        result = {"study": STUDY, "seed": SEED, "state": "scoring_incomplete", "run_id": prediction["run_id"],
                  "predictions_sha256": sha256_file(root / PREDICTIONS), "common_sha256": sha256_file(root / COMMON),
                  "decision": decision, "completed_role_scores": completed,
                  "incomplete_roles": [role for role in ROLES if role not in completed]}
        put_once(root / SCORE_INCOMPLETE, result)
        return result


def reference_comparisons(objective, metrics):
    result = {}
    for metric in PRIMARY:
        source = objective[metric]
        score = metrics[metric]
        threshold = source["threshold"]
        rounding = 0.5 * 10 ** (-source["reference"]["decimal_places"]) * source["reported_to_metric_scale"]
        lower = source["operator"] == "<"
        conservative = threshold - rounding if lower else threshold + rounding
        result[metric] = {"score": score, "displayed_threshold": threshold, "conservative_threshold": conservative,
                          "exceeds_displayed": score < threshold if lower else score > threshold,
                          "exceeds_conservative": score < conservative if lower else score > conservative}
    return result


def report(root):
    with exclusive_execution(root):
        lock, original, common, prediction = common_context(root)
        if not (original / joint.SCORES).is_file():
            raise ValueError("The common reveal requires the original scores to be sealed too")
        if prediction is None:
            return common["research_prediction_state"]
        if (root / SCORE_INCOMPLETE).exists():
            value = read_json(root / SCORE_INCOMPLETE)
            if (value["common_sha256"] != sha256_file(root / COMMON)
                    or value["predictions_sha256"] != sha256_file(root / PREDICTIONS)
                    or value["run_id"] != prediction["run_id"]):
                raise ValueError("The partial score report is not for the same common predictions")
            joint.checked_file(value["decision"]["receipt"])
            for record in value["completed_role_scores"].values():
                joint.checked_file(record["evaluation"])
                joint.checked_file(record["table"])
            return value
        start = check_score_start(root, common, prediction)
        sealed = read_json(root / joint.SCORES)
        if sealed["scoring_start_sha256"] != sha256_file(root / joint.SCORE_START) or set(sealed["scores"]) != set(ROLES):
            raise ValueError("Incomplete research score seal")
        tables, metrics = {}, {}
        for role in ROLES:
            item, tables[role] = check_score(root, role, start, prediction)
            check_timeline(item["finished_utc"], sealed["sealed_utc"], utc_now())
            row = sealed["scores"][role]
            if (row["evaluation_sha256"] != sha256_file(root / "run/score" / role / "evaluation.json")
                    or row["per_object_sha256"] != item["per_object_sha256"]
                    or row["raw_inputs_gt_sha256"] != item["raw_inputs_gt_sha256"]):
                raise ValueError(f"A sealed {role} score was changed")
            metrics[role] = {"official1200": item["summary"]["category_macro"], "strict1189": item["strict_summary"]["category_macro"]}
        for role, table in tables.items():
            validate_pair(tables["Qstar"], table)
            if role.endswith("-off"):
                assert_zero_velocity(tables["Qstar"], table)
        gt = {item["raw_inputs_gt_sha256"] for item in sealed["scores"].values()}
        if len(gt) != 1:
            raise ValueError("The research roles do not share a canonical GT digest")
        if (original / joint.SCORES).exists():
            main_gt = read_json(original / joint.SCORES)["raw_inputs_gt_sha256"]
            if main_gt is not None and main_gt not in gt:
                raise ValueError("The original and research score inputs use different GT")
        comparisons = {f"B_minus_{role}": paired_results({SEED: tables[role]}, {SEED: tables["B"]}) for role in ("A", "Qstar")}
        result = json_value({"study": STUDY, "seed": SEED, "upstream_exposure": lock["upstream_exposure"],
                             "research_lock_sha256": prediction["research_lock_sha256"], "run_id": prediction["run_id"],
                             "common_sha256": sha256_file(root / COMMON), "scores_sha256": sha256_file(root / joint.SCORES),
                             "same_output_counts": lock["counts"], "zero_velocity_bitwise": True, "metrics": metrics,
                             "paired_comparisons": comparisons, "published_objective": lock["objective"],
                             "B_reference_comparisons": {group: reference_comparisons(lock["objective"], value)
                                                         for group, value in metrics["B"].items()}})
        put_once(root / "research-report.json", result)
        return result


def reveal(root, workers):
    # Only the independent lock is acquired here. The original handlers keep their existing ownership.
    with exclusive_execution(root):
        _, original, common, prediction = common_context(root, create=True)
    if not (original / joint.SCORES).exists():
        joint.score_release(original, workers)
    original_start = read_json(original / joint.SCORE_START)
    check_timeline(common["sealed_utc"], original_start["first_scoring_utc"], utc_now())
    if prediction is not None and not ((root / joint.SCORES).is_file() or (root / SCORE_INCOMPLETE).is_file()):
        score(root, workers)
    original_report = joint.report_release(original)
    short_report = report(root)
    with exclusive_execution(root):
        path = root / REVEAL
        payload = json_value({"schema": 1, "common_prediction_sha256": sha256_file(root / COMMON),
                              "original_release": original_report, "independent_research": short_report})
        put_once(path, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("review", "freeze"):
        command = commands.add_parser(action)
        command.add_argument("--spec", type=Path, required=True)
        if action == "freeze":
            command.add_argument("--audit", type=Path, required=True)
    commands.add_parser("predict")
    commands.add_parser("seal")
    for action in ("record-unavailable", "record-score-incomplete"):
        commands.add_parser(action).add_argument("--receipt", type=Path, required=True)
    for action in ("score", "reveal"):
        commands.add_parser(action).add_argument("--workers", type=int, required=True)
    commands.add_parser("report")
    args = parser.parse_args()
    root = args.round_root.resolve()
    if args.action == "review":
        result = canonical_identity(root, args.spec)
    elif args.action == "freeze":
        result = freeze(root, args.spec, args.audit)
    elif args.action in ("predict", "report"):
        result = predict(root) if args.action == "predict" else report(root)
    elif args.action == "seal":
        with exclusive_execution(root):
            _, _, result, _ = common_context(root, create=True)
    elif args.action in ("record-unavailable", "record-score-incomplete"):
        action = record_unavailable if args.action == "record-unavailable" else record_score_incomplete
        result = action(root, args.receipt)
    else:
        result = score(root, args.workers) if args.action == "score" else reveal(root, args.workers)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
