"""Watch the registered clean handoff and execute the common benchmark reveal."""

import argparse
from datetime import timedelta
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import release as joint
from . import research_release as short
from .adapter import atomic_json, read_json, sha256_file
from .evaluate import PRIMARY, utc_now
from .selection import LOCK, check_timeline, exclusive_execution, put_once, utc_timestamp


NO_PROGRESS = timedelta(hours=6)
RECOVERY_ATTEMPTS = 3  # first attempt plus the two registered recoveries
CLEAN_READY = "clean_qualification_ready_for_independent_lock_review"
CHILDREN = {}


def identity_snapshot(path, output):
    put_once(output, read_json(path))
    return joint.file_identity(output)


def published_objective(configuration):
    source = configuration["literature_reference"]
    if source["sha256"] != short.LITERATURE_REFERENCE:
        raise ValueError("The release must use the independently verified publication reference")
    return read_json(joint.checked_file(source))


def checked_clean_decision(configuration, handoff, cutoff):
    clean = Path(configuration["clean_root"])
    observer = Path(configuration["clean_observer_state"])
    observed = read_json(observer)
    filenames = {"draft": "clean-selection.spec-draft.json", "ranking": "ranking.json", "abi_review": "abi-review.json",
                 "ready": "ready-for-review.json"}
    paths = {name: clean / value for name, value in filenames.items()}
    delivered = observed["status"] == CLEAN_READY and all(path.is_file() for path in paths.values())
    review = handoff / "clean-independent-review.json"
    documented_absence = handoff / "clean-confirmed-unavailable.json"
    if documented_absence.is_file():
        if (clean / LOCK).exists():
            raise ValueError("A locked clean candidate cannot be reclassified as unavailable")
        joint.unavailable(documented_absence, "clean", cutoff, "qualification")
        return {"unavailability_receipt": str(documented_absence)}, "clean_recorded_unavailable"
    before_cutoff = utc_timestamp(utc_now()) < utc_timestamp(cutoff)
    if delivered:
        if observed.get("qualification_worker_sha256") != configuration["clean_authorization_sha256"]:
            raise ValueError("The clean observer used a different registered qualification worker")
        proof = {name: joint.file_identity(path) for name, path in paths.items()}
        for name in ("draft", "ranking", "abi_review"):
            if observed["review_artifacts"][name] != proof[name]:
                raise ValueError("Finished clean material no longer matches its live consumer")
        effective = handoff / "clean-selection-with-authority.spec.json"
        draft = read_json(paths["draft"])
        put_once(effective, {**draft, "objective": published_objective(configuration)})
        proof["effective_draft"] = joint.file_identity(effective)
        put_once(handoff / "clean-review-request.json", {"track": "clean", "files": proof, "expected_review": str(review),
                                                        "literature_reference": configuration["literature_reference"],
                                                        "review_owner": configuration["clean_review_owner"]})
        if review.is_file() and (before_cutoff or (clean / LOCK).exists()):
            approval = read_json(review)
            if (approval["schema"] != 1 or approval["verdict"] != "pass" or approval["track"] != "clean"
                    or any(approval[name + "_sha256"] != row["sha256"] for name, row in proof.items())
                    or not approval["evidence"]):
                raise ValueError("The nonauthor review must attest these four exact clean artifacts")
            for evidence in approval["evidence"]:
                joint.checked_file(evidence)
            check_timeline(approval["reviewed_utc"], utc_now())
            if not (clean / LOCK).exists():
                argv = [configuration["strace"], "-f", "-e", "trace=openat,openat2,execve", "-o",
                        str(handoff / "clean-metadata-freeze.openat.log"), sys.executable, "-m", "pcn_frontier.selection",
                        "--round-root", str(clean), "freeze", "--spec", str(effective)]
                with (handoff / "clean-metadata-freeze.log").open("ab") as output:
                    subprocess.run(argv, check=True, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
            lock = read_json(clean / LOCK)
            latest = max((read_json(clean / row["validation"] / "evaluation.json")["finished_utc"]
                          for row in lock["targets"].values()), key=utc_timestamp)
            check_timeline(latest, approval["reviewed_utc"], lock["locked_utc"], utc_now())
            if utc_timestamp(lock["locked_utc"]) > utc_timestamp(cutoff):
                raise ValueError("Clean selection missed the fixed original cutoff")
            decision = {"round_root": str(clean), "candidate_family": "clean-two-native-spatial-fm",
                        "closed_validation_utc": latest, "native_driver_evidence": str(paths["abi_review"])}
            put_once(handoff / "clean-decision-input.json", decision)
            return decision, "clean_selection_locked"
    if before_cutoff:
        return None, "awaiting_clean_nonauthor_review" if delivered else "awaiting_clean_qualification"
    if (clean / LOCK).exists():
        raise ValueError("A clean selection lock exists but has no matching timely review")
    failure = handoff / "clean-cutoff.json"
    if not failure.exists():
        evidence = identity_snapshot(observer, handoff / "clean-observer-at-cutoff.json")
        reason = f"At the fixed cutoff clean had no independently reviewed selection lock. Last actual observer status: {observed['status']}."
        put_once(failure, {"track": "clean", "phase": "qualification", "state": "unfinished_at_cutoff", "reason": reason,
                           "closed_utc": utc_now(), "evidence": [evidence]})
    return {"unavailability_receipt": str(failure)}, "clean_recorded_unfinished_at_cutoff"


def open_release(configuration, handoff):
    root = Path(configuration["main_root"])
    if (root / joint.RELEASE_LOCK).is_file():
        return joint.read_release(root), "original_release_locked"
    plan = joint.checked_file(configuration["plan"])
    if sha256_file(plan) != short.MAIN_PLAN:
        raise ValueError("Original qualification deadline differs from the fixed plan")
    cutoff = read_json(plan)["formal_benchmark"]["decision_cutoff_utc"]
    clean, status = checked_clean_decision(configuration, handoff, cutoff)
    if clean is None:
        return None, status
    public = read_json(joint.checked_file(configuration["public_decision_input"]))
    if sha256_file(Path(public["round_root"]) / LOCK) != short.PUBLIC_LOCK:
        raise ValueError("Changed original public lock")
    spec = handoff / "joint-execution-specification.json"
    put_once(spec, {"schema": 1, "plan": str(plan), "cutoff_reason": status, "tracks": {"public-release": public, "clean": clean}})
    joint.freeze_release(root, spec)
    return joint.read_release(root), "original_release_locked"


def usable_research(configuration, handoff, release, release_sha):
    root = Path(configuration["research_root"])
    stamp = handoff / "research-attachment.json"
    if not stamp.exists():
        if (root / LOCK).is_file():
            lock, digest = short.read_lock(root)
            timely = utc_timestamp(lock["locked_utc"]) <= utc_timestamp(release["decision_utc"])
            value = {"state": "attached" if timely else "not_locked_when_original_closed",
                     "research_lock": joint.file_identity(root / LOCK), "research_lock_sha256": digest}
        else:
            value = {"state": "not_locked_when_original_closed", "expected_lock_path": str(root / LOCK)}
        put_once(stamp, {**value, "original_release_lock_sha256": release_sha, "recorded_utc": utc_now()})
    value = read_json(stamp)
    if value["original_release_lock_sha256"] != release_sha:
        raise ValueError("Cannot change research attachment after the original joint decision")
    if value["state"] == "attached":
        joint.checked_file(value["research_lock"])
        return root
    return None


def leased(path):
    with path.open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def worker_devices(role):
    command = role["command"]
    setting = Path(command[command.index("--worker-spec") + 1])
    return {value for value in read_json(setting)["environment"].get("CUDA_VISIBLE_DEVICES", "").split(",") if value}


def original_targets(selected, failures):
    pending = []
    for track, (root, lock, lock_sha) in selected.items():
        if track in failures:
            continue
        for name, role in lock["targets"].items():
            output = joint.target_path(root, name)
            if not (output / "inference-complete.json").exists():
                pending.append((track, name, output, lock_sha, worker_devices(role)))
    return pending


def device_conflicts(configuration, requested):
    if not requested:
        return {}
    result = subprocess.run([configuration["nvidia_smi"], "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                            check=True, capture_output=True, text=True, timeout=10)
    used = {}
    for line in result.stdout.splitlines():
        pid, _, device = line.partition(",")
        if device.strip() in requested:
            used.setdefault(device.strip(), []).append(int(pid.strip()))
    return used


def progress_paths(research, selected, failures, phase):
    if phase.startswith("research"):
        if phase.endswith("predict"):
            return [(research / "run/opaque/output/Qstar", "*.npy")]
        return [(research / "run/score", "*/evaluation.json")]
    targets = [joint.target_path(root, name) for track, (root, lock, _) in selected.items()
               if track not in failures for name in lock["targets"]]
    if phase.endswith("predict"):
        return [(path / "anonymous-worker/predictions", "*.npy") for path in targets]
    return [(path / "metrics", "evaluation.json") for path in targets]


def stage_process(handoff, phase, argv, output_ready, sources, *, may_start, busy_devices=None):
    for pid, child in list(CHILDREN.items()):
        if child.poll() is not None:
            del CHILDREN[pid]
    if output_ready():
        return "complete", None
    home = handoff / "attempts" / phase
    home.mkdir(parents=True, exist_ok=True)
    lock = home / "worker.lock"
    state_path = home / "progress.json"
    observed = sum(sum(1 for _ in directory.glob(pattern)) for directory, pattern in sources)
    now = utc_now()
    state = read_json(state_path) if state_path.is_file() else {"file_count": observed, "verified_utc": now}
    if observed > state["file_count"]:
        state = {"file_count": observed, "verified_utc": now}
    atomic_json(state_path, state)

    attempts = sorted(home.glob("attempt-??????.json"))
    if leased(lock):
        if attempts and utc_timestamp(now) - utc_timestamp(state["verified_utc"]) >= NO_PROGRESS:
            active = read_json(attempts[-1])
            # The no-fork lease owner has exec'd the fixed result-bound worker command.
            status = Path(f"/proc/{active['pid']}/cmdline")
            stalled = attempts[-1].with_suffix(".stall.json")
            try:
                if (not stalled.exists() and active["result"].encode() in status.read_bytes()
                        and os.getpgid(active["pid"]) == active["pid"]):
                    os.killpg(active["pid"], signal.SIGTERM)
                    put_once(stalled, {"confirmed_utc": now, "last_verified_progress_utc": state["verified_utc"],
                                       "pid": active["pid"], "file_count": state["file_count"]})
            except (ProcessLookupError, FileNotFoundError):
                pass  # The leased process exited between the local observations.
        return "running", None
    faults = []
    for attempt in attempts:
        info = read_json(attempt)
        finished = Path(info["result"])
        if finished.is_file() and read_json(finished)["returncode"] == 0:
            # A stage can close only through its expected protocol artifact.
            if output_ready():
                return "complete", None
        closed = attempt.with_suffix(".fault.json")
        if not closed.exists():
            stalled = attempt.with_suffix(".stall.json")
            result = read_json(finished) if finished.is_file() else {"returncode": None, "finished_utc": now}
            fault = "machine_confirmed_stall" if stalled.is_file() else "process_exit"
            log_path = Path(info["log"])
            with log_path.open("rb") as stream:
                stream.seek(max(0, log_path.stat().st_size - 8192))
                lines = stream.read().decode(errors="replace").strip().splitlines()
            diagnostic = lines[-1][:240] if lines else "no child output"
            recorded = {"confirmed_utc": result["finished_utc"], "cause": f"{phase}:{fault}:{result['returncode']}:{diagnostic}", "fault_kind": fault,
                        "attempt": joint.file_identity(attempt), "log": joint.file_identity(info["log"])}
            if stalled.is_file():
                recorded["stall"] = joint.file_identity(stalled)
            put_once(closed, recorded)
        faults.append(read_json(closed))
    recent = [row for row in faults if utc_timestamp(row["confirmed_utc"]) >= utc_timestamp(state["verified_utc"])]
    same_exit = len(recent) >= RECOVERY_ATTEMPTS and len({row["cause"] for row in recent[-RECOVERY_ATTEMPTS:]}) == 1
    no_progress = bool(recent) and utc_timestamp(now) - max(utc_timestamp(state["verified_utc"]),
                                                          utc_timestamp(recent[0]["confirmed_utc"])) >= NO_PROGRESS
    proven_stall = bool(recent) and recent[-1]["fault_kind"] == "machine_confirmed_stall"
    if same_exit or no_progress or proven_stall:
        return "failed", (home, state, recent)
    if not may_start:
        waiting = home / "busy-observations.json"
        previous = read_json(waiting) if waiting.exists() else {}
        busy_devices = busy_devices or {}
        current = {uuid: previous.get(uuid, {"first_busy_utc": now, "first_seen_pids": pids}) for uuid, pids in busy_devices.items()}
        atomic_json(waiting, current)
        elapsed = [uuid for uuid, item in current.items() if utc_timestamp(now) - utc_timestamp(item["first_busy_utc"]) >= NO_PROGRESS]
        if elapsed and not recent:
            first = min(current[uuid]["first_busy_utc"] for uuid in elapsed)
            identity = "\n".join(f"{uuid} {current[uuid]['first_busy_utc']}" for uuid in sorted(elapsed))
            snapshot = home / f"busy-confirmed-{hashlib.sha256(identity.encode()).hexdigest()}.json"
            if not snapshot.exists():
                put_once(snapshot, {"observed_utc": first, "confirmed_utc": now, "continuous_by_uuid": current, "device_processes": busy_devices})
            blocked = {"confirmed_utc": now, "cause": f"{phase}:assigned_device_busy", "fault_kind": "machine_confirmed_stall",
                       "busy_uuids": sorted(elapsed), "attempt": joint.file_identity(snapshot), "log": joint.file_identity(snapshot),
                       "stall": joint.file_identity(snapshot)}
            return "failed", (home, {**state, "verified_utc": first}, [blocked])
        return "waiting_for_idle_device", None
    (home / "busy-observations.json").unlink(missing_ok=True)
    number = len(attempts) + 1
    stem = home / f"attempt-{number:06d}"
    path = stem.with_suffix(".json")
    # Use separate names for subprocess status and confirmed fault records.
    result = home / f"result-{number:06d}.json"
    log = home / f"worker-{number:06d}.log"
    with log.open("xb") as stream:
        process = subprocess.Popen(["flock", "--no-fork", "--nonblock", str(lock), sys.executable, "-m",
                                    "pcn_frontier.formal_handoff", "_worker", str(result), *argv],
                                   start_new_session=True, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    CHILDREN[process.pid] = process
    put_once(path, {"pid": process.pid, "started_utc": now, "argv": argv, "log": str(log), "result": str(result)})
    return "running", None


def failure_receipt(failure, track, phase, target, start_path, selection_sha):
    home, progress, faults = failure
    last = faults[-1]
    first = faults[0]["confirmed_utc"]
    if "stall" in last:
        record = read_json(joint.checked_file(last["stall"]))
        first = record.get("last_verified_progress_utc", record.get("observed_utc"))
    start = read_json(start_path)["run_id"] if start_path.is_file() else None
    path = home / f"failure-{target}.json"
    if not path.exists():
        put_once(path, {"track": track, "phase": phase, "target_id": target, "target_run_id": start,
                        "selection_lock_sha256": selection_sha, "state": "irrecoverable", "reason": last["cause"],
                        "closed_utc": utc_now(), "first_confirmed_fault_utc": first,
                        "last_verified_progress_utc": progress["verified_utc"], "fault_kind": last["fault_kind"],
                        "fault_cause": last["cause"], "same_run_fault_events": faults,
                        "evidence": [entry for row in faults for entry in (row["attempt"], row["log"])]})
    return path


def failed_original_target(targets, failure):
    last = failure[2][-1]
    if "busy_uuids" in last:
        return next((item for item in targets if item[4] & set(last["busy_uuids"])), None)
    started = [item for item in targets if (item[2] / "started.json").is_file()]
    return max(started, key=lambda item: read_json(item[2] / "started.json")["started_utc"]) if started else next(iter(targets), None)


def publication_view(configuration, original, raw, research):
    objective = published_objective(configuration)
    updated, legacy = {}, {}
    for track, source in raw["results"].items():
        old = source["reference_comparisons"]
        visible = short.reference_comparisons(objective, source["flow_official_macro"])
        comparisons = {metric: {**old[metric], "threshold": visible[metric]["displayed_threshold"],
                                "threshold_full_rounding_interval": visible[metric]["conservative_threshold"],
                                "exceeds_displayed_reference": visible[metric]["exceeds_displayed"],
                                "exceeds_full_rounding_interval": visible[metric]["exceeds_conservative"]}
                       for metric in PRIMARY}
        legacy[track] = {"embedded_objective": source["objective"], "legacy_reference_comparisons": old}
        updated[track] = {**source, "objective": objective, "reference_comparisons": comparisons,
                          "joint_full_rounding_interval_exceeded": all(item["exceeds_full_rounding_interval"] for item in comparisons.values())}
    return {"schema": 1, "literature_reference": configuration["literature_reference"], "original_release": {**raw, "results": updated},
            "independent_research": research, "original_core_report": joint.file_identity(original / "release-report.json"),
            "legacy_reference_metadata": legacy}


def run_once(configuration, handoff):
    context, status = open_release(configuration, handoff)
    if context is None:
        return status
    release, release_sha, selected, unavailable = context
    original = Path(configuration["main_root"])
    research = usable_research(configuration, handoff, release, release_sha)
    workers = str(configuration["cpu_workers"])

    def invoke(module, root, phase, marker, devices, progress=None):
        root_flag = "--root" if module == "release" else "--round-root"
        command = [sys.executable, "-m", f"pcn_frontier.{module}", root_flag, str(root), phase]
        if module == "release" or phase in ("score", "reveal"):
            command += ["--workers", workers] if phase != "report" else []
        busy = device_conflicts(configuration, devices) if not marker() else {}
        return stage_process(handoff, f"{'research' if module == 'research_release' else 'original'}-{phase}", command,
                             marker, progress or progress_paths(root, selected, unavailable, f"{'research' if module == 'research_release' else 'original'}-{phase}"),
                             may_start=not busy, busy_devices=busy)

    old_predictions = lambda: (original / joint.PREDICTIONS).is_file()
    original_ready = handoff / "original-predictions-ready.json"
    old_ready = lambda: old_predictions() or original_ready.is_file()
    new_predictions = lambda: any((research / marker).is_file() for marker in (short.PREDICTIONS, short.UNAVAILABLE))
    remaining = original_targets(selected, unavailable) if not old_ready() else []
    old_devices = {device for item in remaining for device in item[4]}
    busy = device_conflicts(configuration, old_devices)
    recovery_scope = "original-predict" + ("-after-" + "-".join(sorted(unavailable)) if unavailable else "")
    phase, failure = stage_process(handoff, recovery_scope,
                                   [sys.executable, "-m", "pcn_frontier.formal_handoff", "_prepare_original", str(original),
                                    str(original_ready), workers], old_ready,
                                   progress_paths(original, selected, unavailable, "original-predict"),
                                   may_start=not busy, busy_devices=busy)
    if phase == "failed":
        failed = failed_original_target(remaining, failure)
        if failed is None:
            return "original_prediction_needs_machine_review"
        track, name, output, lock_sha, _ = failed
        evidence = failure_receipt(failure, track, "predict", name, output / "started.json", lock_sha)
        joint.record_unavailable(original, track, evidence)
        return f"recorded_original_prediction_fault:{track}"
    if research is not None and not new_predictions():
        gpu = configuration["research_gpu"]
        if gpu not in old_devices or old_ready():
            outcome, failure = invoke("research_release", research, "predict", new_predictions, {gpu})
            if outcome == "failed":
                evidence = failure_receipt(failure, short.STUDY, "predict", "all", research / "run/started.json", sha256_file(research / LOCK))
                short.record_unavailable(research, evidence)
    if not old_ready() or research is not None and not new_predictions():
        return "awaiting_sealed_predictions"
    if not old_predictions():
        staged = read_json(original_ready)
        if staged["release_lock_sha256"] != release_sha or staged["unavailable_tracks"] != unavailable:
            raise ValueError("The staged original predictions belong to a different joint decision")
        if research is not None and (research / short.PREDICTIONS).is_file():
            short.read_prediction(research, sha256_file(research / LOCK), release_sha)
        joint.predict_release(original, int(workers))
    if research is not None:
        with exclusive_execution(research):
            short.common_context(research, create=True)
    old_scored = lambda: (original / joint.SCORES).is_file()
    new_scored = lambda: any((research / marker).is_file() for marker in (joint.SCORES, short.SCORE_INCOMPLETE, short.UNAVAILABLE))
    old_outcome, _ = invoke("release", original, "score", old_scored, set())
    if research is not None and not new_scored():
        phase, failure = invoke("research_release", research, "score", new_scored, set())
        if phase == "failed":
            evidence = failure_receipt(failure, short.STUDY, "score", "all", research / "run/started.json", sha256_file(research / LOCK))
            short.record_score_incomplete(research, evidence)
    if not old_scored() or research is not None and not new_scored():
        return "original_score_needs_machine_review" if old_outcome == "failed" else "awaiting_sealed_scores"
    if research is not None:
        combined = short.reveal(research, int(workers))
        view = publication_view(configuration, original, combined["original_release"], combined["independent_research"])
    else:
        report = joint.report_release(original)
        view = publication_view(configuration, original, report, read_json(handoff / "research-attachment.json"))
    put_once(handoff / "official-results.json", view)
    return "common_report_complete"


def worker(result, argv):
    # The flock wrapper keeps this interpreter and its worker in the same identifiable process group.
    command = subprocess.run(argv, check=False, stdin=subprocess.DEVNULL)
    put_once(result, {"finished_utc": utc_now(), "returncode": command.returncode})
    return command.returncode


def prepare_original(root, ready, workers):
    with exclusive_execution(root):
        release, digest, selected, failures = joint.read_release(root)
        if (root / joint.SCORE_START).exists():
            raise ValueError("The official scoring phase has already started")
        entries = joint.prediction_index(release, selected, failures, workers, verify=False)
        put_once(ready, {"release_lock_sha256": digest, "predictions": entries, "unavailable_tracks": failures,
                         "ready_utc": utc_now()})


def main():
    if len(sys.argv) > 3 and sys.argv[1] == "_worker":
        raise SystemExit(worker(Path(sys.argv[2]), sys.argv[3:]))
    if len(sys.argv) == 5 and sys.argv[1] == "_prepare_original":
        prepare_original(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--poll-seconds", type=float, default=45)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    handoff = args.config.resolve(strict=True).parent
    configuration = read_json(args.config)
    registration = joint.file_identity(args.config)
    with exclusive_execution(handoff):
        for source in configuration["core_source"]:
            joint.checked_file(source)
        put_once(handoff / "dispatcher-identity.json", {"configuration": registration, "executor_sha256": sha256_file(Path(__file__))})
        while True:
            try:
                joint.checked_file(registration)
                status = run_once(configuration, handoff)
                row = {"status": status, "observed_utc": utc_now(), "pid": os.getpid()}
            except (FileNotFoundError, ValueError, subprocess.SubprocessError) as error:
                status = "needs_observed_dependency_or_machine_review"
                row = {"status": status, "observed_utc": utc_now(), "pid": os.getpid(), "error": str(error)}
            atomic_json(handoff / "status.json", row)
            print(row, flush=True)
            if args.once or status == "common_report_complete":
                break
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
