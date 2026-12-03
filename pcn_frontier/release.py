"""Freeze both PCN benchmark decisions and seal all predictions before scoring."""

import argparse
from dataclasses import dataclass
from datetime import timedelta
import json
from pathlib import Path
from typing import Callable
from uuid import uuid4

from .adapter import SEEDS, atomic_json, read_json, sha256_file
from .evaluate import utc_now
from .selection import (
    EXECUTION_SCHEMA, GROUP, LOCK, TRACKS, attest_target, check_timeline, exclusive_execution, put_once,
    read_lock, report, run_target, utc_timestamp,
)


RELEASE_LOCK = "release-lock.json"
PREDICTIONS = "predictions-sealed.json"
SCORE_START = "score-started.json"
SCORES = "scores-sealed.json"
CONTENT_KEY = "deployment/raw-pcd-sha256"
CONFIRMED_FAULTS = {"process_exit", "runtime_error", "artifact_integrity_failure", "machine_confirmed_stall"}


def file_identity(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256_file(path)}


def checked_file(identity):
    path = Path(identity["path"])
    if file_identity(path) != identity:
        raise ValueError(f"Frozen release evidence changed: {path}")
    return path


def unavailable(receipt, track, cutoff, phase):
    identity = file_identity(receipt)
    record = read_json(Path(identity["path"]))
    closed = record["closed_utc"]
    check_timeline(closed, utc_now())
    if record["track"] != track or record["phase"] != phase or not record.get("reason", "").strip():
        raise ValueError(f"Unavailability is not documented for {track}/{phase}")
    evidence = record["evidence"]
    if not evidence:
        raise ValueError(f"Unavailability has no independently addressable evidence for {track}/{phase}")
    for item in evidence:
        checked_file(item)
    state = record["state"]
    if state == "unfinished_at_cutoff" and phase == "qualification":
        if utc_timestamp(closed) < utc_timestamp(cutoff):
            raise ValueError("A healthy unfinished track cannot be closed before the qualification cutoff")
    elif state == "irrecoverable":
        blocked = record["first_confirmed_fault_utc"]
        last_progress = record["last_verified_progress_utc"]
        check_timeline(max((blocked, last_progress), key=utc_timestamp), closed)
        if record["fault_kind"] not in CONFIRMED_FAULTS:
            raise ValueError("An observation or connection failure does not establish executable failure")
        events = record["same_run_fault_events"]
        first_no_progress = max(utc_timestamp(blocked), utc_timestamp(last_progress))
        check_timeline(blocked, *(item["confirmed_utc"] for item in events), closed)
        consecutive = events[-3:]
        repeated = len(consecutive) == 3 and all(
            item["cause"] == record["fault_cause"] and utc_timestamp(item["confirmed_utc"]) >= first_no_progress
            for item in consecutive
        ) and len({utc_timestamp(item["confirmed_utc"]) for item in consecutive}) == 3
        if not repeated and utc_timestamp(closed) - first_no_progress < timedelta(hours=6):
            raise ValueError("The same-run recovery allowance has not been exhausted")
    else:
        raise ValueError(f"Unexpected unavailability state: {state}")
    return {"state": state, "receipt": identity, "closed_utc": closed, "reason": record["reason"]}


def read_decision(track, definition, cutoff, frozen_utc):
    if "unavailability_receipt" in definition:
        missing = unavailable(definition["unavailability_receipt"], track, cutoff, "qualification")
        check_timeline(missing["closed_utc"], frozen_utc)
        return missing
    root = Path(definition["round_root"]).resolve(strict=True)
    lock, digest = read_lock(root)
    closed = definition["closed_validation_utc"]
    check_timeline(closed, lock["locked_utc"], frozen_utc)
    if utc_timestamp(lock["locked_utc"]) > utc_timestamp(cutoff):
        raise ValueError(f"Selection for {track} was locked after the fixed qualification cutoff")
    if lock["track"] != track or lock.get("execution_receipts_schema") != EXECUTION_SCHEMA:
        raise ValueError(f"Wrong track or execution schema at {root}")
    if lock.get("execution_scope") != "joint":
        raise ValueError(f"The selection lock for {track} must declare execution_scope=joint")
    if lock.get("validation_diagnostics", {}).get("admission") != "protocol_only" or lock.get("validation_gate"):
        raise ValueError("The joint official benchmark requires a protocol-only selection lock")
    if (root / GROUP).exists() and any((root / GROUP).iterdir()):
        raise ValueError(f"Official execution was already started outside the group for {track}")
    if not definition["candidate_family"].strip():
        raise ValueError(f"Missing selected family for {track}")
    if any(target["inference"].get("input_key") != CONTENT_KEY for target in lock["targets"].values()):
        raise ValueError(f"The complete {track} runner must use the declared raw-content key")
    for target in lock["targets"].values():
        val_file = root / target["validation"] / "evaluation.json"
        if sha256_file(val_file) != target["validation_receipt_sha256"]:
            raise ValueError(f"Frozen validation evidence changed for {track}/{target['id']}")
        check_timeline(read_json(val_file)["finished_utc"], closed)
    weights = {}
    for seed in SEEDS:
        active = lock["targets"][f"flow-s{seed}"]
        zero = lock["targets"][f"zero_velocity-s{seed}"]
        checkpoint = active["inference"].get("checkpoint_sha256")
        if not checkpoint or any(checkpoint not in target["frozen_files"].values() for target in (active, zero)):
            raise ValueError(f"The active and same-Q disabled roles must bind their exact weight at {track}/s{seed}")
        weights[str(seed)] = checkpoint
    if len(set(weights.values())) != len(SEEDS):
        raise ValueError(f"The three training seeds must bind distinct weight artifacts for {track}")
    return {
        "state": "selected", "round_root": str(root), "selection_lock_sha256": digest,
        "candidate_family": definition["candidate_family"], "closed_utc": closed,
        "checkpoint_sha256_by_seed": weights, "dataset": lock["dataset"],
        "native_driver_evidence": file_identity(definition["native_driver_evidence"]),
    }


def freeze_release(root, spec_path):
    with exclusive_execution(root):
        spec = read_json(spec_path)
        if spec["schema"] != 1 or set(spec["tracks"]) != set(TRACKS):
            raise ValueError("The release must record decisions for both registered tracks")
        plan = file_identity(spec["plan"])
        cutoff = read_json(Path(plan["path"]))["formal_benchmark"]["decision_cutoff_utc"]
        frozen = utc_now()
        decisions = {track: read_decision(track, spec["tracks"][track], cutoff, frozen) for track in TRACKS}
        eligible = [entry for entry in decisions.values() if entry["state"] == "selected"]
        if eligible and any(entry["dataset"] != eligible[0]["dataset"] for entry in eligible):
            raise ValueError("Eligible tracks must use one canonical dataset")
        if len({entry["round_root"] for entry in eligible}) != len(eligible):
            raise ValueError("Selected tracks must have separate output roots")
        payload = {
            "schema": 1, "release_group_id": uuid4().hex, "decision_utc": frozen,
            "qualification_cutoff_utc": cutoff, "cutoff_reason": spec["cutoff_reason"],
            "plan": plan, "specification_sha256": sha256_file(spec_path),
            "executor_sha256": sha256_file(Path(__file__)),
            "dataset": eligible[0]["dataset"] if eligible else None, "tracks": decisions,
        }
        if not payload["cutoff_reason"].strip():
            raise ValueError("Record the actual reason for closing qualification")
        atomic_json(root / RELEASE_LOCK, payload, exclusive=True)
        return payload


def failure_path(root, track):
    return root / f"prediction-unavailable-{track}.json"


def read_release(root):
    path = root / RELEASE_LOCK
    release = read_json(path)
    digest = sha256_file(path)
    if release["schema"] != 1 or set(release["tracks"]) != set(TRACKS):
        raise ValueError("The release lock is missing one of the two required decisions")
    if release["executor_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("The joint executor differs from the frozen source")
    check_timeline(release["decision_utc"], utc_now())
    checked_file(release["plan"])
    selected, failures = {}, {}
    for track, decision in release["tracks"].items():
        if decision["state"] != "selected":
            if unavailable(checked_file(decision["receipt"]), track,
                           release["qualification_cutoff_utc"], "qualification") != decision:
                raise ValueError(f"The unavailable decision changed for {track}")
            continue
        track_root = Path(decision["round_root"])
        lock, lock_digest = read_lock(track_root)
        if lock_digest != decision["selection_lock_sha256"]:
            raise ValueError(f"The original {track} selection lock changed")
        if lock["track"] != track or lock["dataset"] != release["dataset"] or lock.get("execution_scope") != "joint":
            raise ValueError(f"The {track} lock no longer has the joint release identity")
        checked_file(decision["native_driver_evidence"])
        selected[track] = (track_root, lock, lock_digest)
        failure = failure_path(root, track)
        if failure.exists():
            value = read_json(failure)
            evidence = unavailable(checked_file(value["decision"]["receipt"]), track,
                                   release["qualification_cutoff_utc"], "predict")
            if value != {"release_lock_sha256": digest, "decision": evidence}:
                raise ValueError(f"The {track} prediction failure is not bound to this release")
            failures[track] = sha256_file(failure)
    return release, digest, selected, failures


def scored_output(track_root, target):
    return track_root / GROUP / target / "metrics/evaluation.json"


def record_unavailable(root, track, receipt):
    with exclusive_execution(root):
        release, digest, selected, failures = read_release(root)
        if track not in selected or track in failures:
            raise ValueError(f"There is no active {track} prediction to close")
        if (root / PREDICTIONS).is_file() or any(
            scored_output(track_root, target).exists()
            for track_root, lock, _ in selected.values() for target in lock["targets"]
        ):
            raise ValueError("Prediction decisions are closed after sealing or scoring starts")
        file = read_json(receipt)
        track_root, lock, lock_sha = selected[track]
        target = file["target_id"]
        if target not in lock["targets"] or file.get("selection_lock_sha256") != lock_sha:
            raise ValueError("The recovery evidence must name a failing locked target")
        target_dir = target_path(track_root, target)
        if (target_dir / "inference-complete.json").exists():
            raise ValueError("A target with sealed predictions cannot be declared unavailable")
        start = target_dir / "started.json"
        expected_run_id = read_json(start)["run_id"] if start.is_file() else None
        if file.get("target_run_id") != expected_run_id:
            raise ValueError("The recovery evidence does not match the target's first execution ID")
        advances = unavailable(receipt, track, release["qualification_cutoff_utc"], "predict")
        check_timeline(release["decision_utc"], file["first_confirmed_fault_utc"], advances["closed_utc"], utc_now())
        path = failure_path(root, track)
        atomic_json(path, {"release_lock_sha256": digest, "decision": advances}, exclusive=True)
        return {"record": str(path), "sha256": sha256_file(path)}


def target_path(track_root, target):
    return track_root / GROUP / target


@dataclass(frozen=True)
class JointExecution:
    load: Callable
    target_path: Callable
    run_target: Callable
    attest_target: Callable
    report_track: Callable

    def score_path(self, track_root, target):
        return self.target_path(track_root, target) / "metrics/evaluation.json"


OFFICIAL_EXECUTION = JointExecution(read_release, target_path, run_target, attest_target, report)


def prediction_index(release, selected, failures, workers, *, verify, execution=OFFICIAL_EXECUTION):
    entries, run_ids = {}, set()
    for track, (track_root, lock, _) in selected.items():
        if track in failures:
            continue
        entries[track] = {}
        for target in lock["targets"]:
            if not verify and execution.score_path(track_root, target).exists():
                raise ValueError(f"Scoring began before the joint prediction seal for {track}/{target}")
            phase = "verify" if verify else "predict"
            row = execution.run_target(track_root, target, workers, phase=phase)
            check_timeline(release["decision_utc"], row["started_utc"], row["inference_finished_utc"])
            if row["run_id"] in run_ids:
                raise ValueError("Joint prediction targets must have distinct execution IDs")
            run_ids.add(row["run_id"])
            entries[track][target] = {
                "run_id": row["run_id"], "inference_finished_utc": row["inference_finished_utc"],
                "inference_receipt_sha256": sha256_file(execution.target_path(track_root, target) / "inference-complete.json"),
                "prediction_xyz_sha256": row["prediction_xyz_sha256"], "raw_partials_sha256": row["raw_partials_sha256"],
                "tokens_sha256": row["tokens_sha256"],
            }
    same_inputs = {(row["tokens_sha256"], row["raw_partials_sha256"]) for entries_by_target in entries.values()
                   for row in entries_by_target.values()}
    if len(same_inputs) > 1:
        raise ValueError("All joint prediction targets must use identical official raw inputs")
    return entries


def predict_release(root, workers, *, execution=OFFICIAL_EXECUTION):
    with exclusive_execution(root):
        release, digest, selected, failures = execution.load(root)
        path = root / PREDICTIONS
        if path.exists():
            raise FileExistsError("The group has sealed its predictions; score or report this same group")
        entries = prediction_index(release, selected, failures, workers, verify=False, execution=execution)
        payload = {"release_lock_sha256": digest, "predictions": entries, "sealed_utc": utc_now(),
                   "unavailable_tracks": failures}
        atomic_json(path, payload, exclusive=True)
        return payload


def check_prediction_seal(root, release, digest, selected, failures, workers, *, execution=OFFICIAL_EXECUTION):
    payload = read_json(root / PREDICTIONS)
    entries = prediction_index(release, selected, failures, workers, verify=True, execution=execution)
    if (payload["release_lock_sha256"] != digest or payload["predictions"] != entries
            or payload["unavailable_tracks"] != failures):
        raise ValueError("The inference receipts differ from the jointly sealed predictions")
    for track_entries in entries.values():
        for row in track_entries.values():
            check_timeline(release["decision_utc"], row["inference_finished_utc"], payload["sealed_utc"])
    return payload


def score_release(root, workers, *, execution=OFFICIAL_EXECUTION):
    with exclusive_execution(root):
        release, digest, selected, failures = execution.load(root)
        if (root / SCORES).exists():
            raise FileExistsError("The group has sealed its scores; use report to recompute")
        prediction = check_prediction_seal(root, release, digest, selected, failures, workers, execution=execution)
        identity = {"release_lock_sha256": digest, "prediction_seal_sha256": sha256_file(root / PREDICTIONS)}
        if not (root / SCORE_START).exists():
            for track, rows in prediction["predictions"].items():
                if any(execution.score_path(selected[track][0], target).exists() for target in rows):
                    raise ValueError("An official score was created outside the joint scoring phase")
            put_once(root / SCORE_START, {**identity, "first_scoring_utc": utc_now()})
        start = read_json(root / SCORE_START)
        if any(start.get(key) != value for key, value in identity.items()):
            raise ValueError("Scoring does not follow the same joint prediction seal")
        check_timeline(prediction["sealed_utc"], start["first_scoring_utc"])
        results, ground_truth = {}, set()
        for track, train_runs in prediction["predictions"].items():
            track_root, lock, lock_digest = selected[track]
            results[track] = {}
            for target, inference in train_runs.items():
                path = execution.target_path(track_root, target)
                if not (path / "scoring-complete.json").exists():
                    execution.run_target(track_root, target, workers, phase="score")
                evaluation, _, scored = execution.attest_target(path, lock, lock_digest, lock["targets"][target])
                ground_truth.add(evaluation["raw_inputs_gt_sha256"])
                check_timeline(start["first_scoring_utc"], scored["score_started_utc"], scored["score_finished_utc"])
                if (scored["run_id"] != inference["run_id"]
                        or scored["inference_complete_sha256"] != inference["inference_receipt_sha256"]):
                    raise ValueError(f"Score is unpaired to the joint prediction seal for {track}/{target}")
                results[track][target] = sha256_file(path / "scoring-complete.json")
        if len(ground_truth) > 1:
            raise ValueError("The scoring tracks do not share one canonical raw and GT roster")
        payload = {**identity, "scoring_start_sha256": sha256_file(root / SCORE_START), "scores": results,
                   "raw_inputs_gt_sha256": next(iter(ground_truth), None),
                   "sealed_utc": utc_now()}
        atomic_json(root / SCORES, payload, exclusive=True)
        return payload


def report_release(root, *, execution=OFFICIAL_EXECUTION):
    with exclusive_execution(root):
        release, digest, selected, failures = execution.load(root)
        prediction, start, scores = (read_json(root / name) for name in (PREDICTIONS, SCORE_START, SCORES))
        if (any(value["release_lock_sha256"] != digest for value in (prediction, start, scores))
                or any(value["prediction_seal_sha256"] != sha256_file(root / PREDICTIONS) for value in (start, scores))
                or scores["scoring_start_sha256"] != sha256_file(root / SCORE_START)):
            raise ValueError("The combined report receipts do not match the frozen prediction and score chain")
        check_timeline(release["decision_utc"], prediction["sealed_utc"], start["first_scoring_utc"], scores["sealed_utc"])
        completed_tracks = set(selected) - set(failures)
        if (set(prediction["predictions"]) != completed_tracks or set(scores["scores"]) != completed_tracks
                or prediction["unavailable_tracks"] != failures):
            raise ValueError("The combined report is missing the locked prediction or score tracks")
        track_reports = {}
        for track, (track_root, lock, lock_digest) in selected.items():
            if track not in completed_tracks:
                continue
            if set(scores["scores"][track]) != set(lock["targets"]) or set(prediction["predictions"][track]) != set(lock["targets"]):
                raise ValueError(f"The combined report is missing a locked role for {track}")
            for target in lock["targets"]:
                path = execution.target_path(track_root, target)
                evaluation, _, scored = execution.attest_target(path, lock, lock_digest, lock["targets"][target])
                bound = prediction["predictions"][track][target]
                if (scores["scores"][track][target] != sha256_file(path / "scoring-complete.json")
                        or bound["inference_receipt_sha256"] != scored["inference_complete_sha256"]
                        or bound["run_id"] != scored["run_id"]
                        or evaluation["raw_inputs_gt_sha256"] != scores["raw_inputs_gt_sha256"]):
                    raise ValueError(f"Changed score or inference record for {track}/{target}")
                check_timeline(prediction["sealed_utc"], start["first_scoring_utc"], scored["score_started_utc"],
                               scored["score_finished_utc"], scores["sealed_utc"])
            track_reports[track] = execution.report_track(track_root, joint=True)
        payload = {
            "release_group_id": release["release_group_id"], "release_lock_sha256": digest,
            "predictions_sealed_sha256": sha256_file(root / PREDICTIONS), "scoring_sealed_sha256": sha256_file(root / SCORES),
            "qualification_decisions": release["tracks"], "results": track_reports,
            "recorded_prediction_failures": {track: read_json(failure_path(root, track)) for track in failures},
        }
        if "scope" in release:
            payload["scope"] = release["scope"]
        payload = json.loads(json.dumps(payload, allow_nan=False))
        put_once(root / "release-report.json", payload)
        return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    sub = parser.add_subparsers(dest="operation", required=True)
    sub.add_parser("freeze").add_argument("--spec", type=Path, required=True)
    for phase in ("predict", "score"):
        sub.add_parser(phase).add_argument("--workers", type=int, default=8)
    failure = sub.add_parser("record-unavailable")
    failure.add_argument("--track", choices=TRACKS, required=True)
    failure.add_argument("--receipt", type=Path, required=True)
    sub.add_parser("report")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.operation == "freeze":
        result = freeze_release(root, args.spec)
    elif args.operation == "predict":
        result = predict_release(root, args.workers)
    elif args.operation == "score":
        result = score_release(root, args.workers)
    elif args.operation == "record-unavailable":
        result = record_unavailable(root, args.track, args.receipt)
    else:
        result = report_release(root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
