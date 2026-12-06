"""Stage fixed metadata and the real short-warp worker outside all benchmark outputs."""

import argparse
from pathlib import Path

from pcn_frontier import research_release as research
from pcn_frontier.adapter import read_json, sha256_file
from pcn_frontier.locked_bridge import copy_raw
from pcn_frontier.release import file_identity
from pcn_frontier.selection import put_once


def stage_file(path, destination):
    copy_raw(path, destination, sha256_file(path))
    return destination


def stage(args):
    root = args.root.resolve()
    runtime = root / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    evidence = read_json(args.evidence)
    if set(evidence) != set(research.EVIDENCE):
        raise ValueError("Supply the full registered evidence roles")
    filing = root / "evidence"
    filing.mkdir(exist_ok=True)
    evidence = {key: file_identity(stage_file(Path(value), filing / (key + Path(value).suffix)))
                for key, value in evidence.items()}
    public = read_json(evidence["public_selection_lock"]["path"])
    upstream_profile = args.native / "short-native-spec.json"
    profile = read_json(upstream_profile)
    original_command_path = args.native / "short-native-command.json"
    command = read_json(original_command_path)
    old_worker = Path(command["command"][1])
    worker = stage_file(old_worker, runtime / old_worker.name)
    old_weights = {role: Path(value["path"]) for role, value in profile["students"].items()}
    weights = {role: stage_file(path, runtime / f"student-{role}.pt") for role, path in old_weights.items()}
    carrier = read_json(profile["carrier_profile"]["path"])
    carrier_weight = carrier["checkpoints"][str(research.SEED)]["path"]
    profile_path = runtime / "native-profile.json"
    put_once(profile_path, {**profile, "cache_root": str(runtime / "content-cache"),
                            "students": {role: file_identity(path) for role, path in weights.items()}})
    tracked = read_json(args.native / "runtime-frozen-dependencies.json")
    displaced = {str(path) for path in (*old_weights.values(), old_worker, upstream_profile, original_command_path)}
    tracked = {path: digest for path, digest in tracked.items() if path not in displaced}
    environment = command["environment"]
    scratch = {key: str(runtime / name) for key, name in (("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "xdg"))}
    environment = {name: value for name, value in environment.items() if name not in scratch}
    environment.update({"CUDA_VISIBLE_DEVICES": args.gpu, "TRITON_CACHE_DIR": str(runtime / "triton-cache")})
    staged = (*weights.values(), worker, profile_path)
    tracked.update({str(path): sha256_file(path) for path in staged})
    worker_spec = runtime / "worker-command.json"
    put_once(worker_spec, {"schema": 1, "command": [command["command"][0], str(worker), "--profile", str(profile_path), "--target", "all"],
                           "environment": environment, "dependency_files": sorted(tracked)})
    tracked[str(worker_spec)] = sha256_file(worker_spec)
    specification = root / "specification.json"
    definition = {
        "schema": 1, "study": research.STUDY, "seed": research.SEED, "upstream_exposure": research.EXPOSURE,
        "original_release_root": str(args.original_release.resolve()), "dataset": public["dataset"], "evidence": evidence,
        "objective": read_json(evidence["literature_reference"]["path"]),
        "worker_spec": file_identity(worker_spec), "worker_files": tracked,
        "models": {"carrier": file_identity(carrier_weight), **{role: file_identity(path) for role, path in weights.items()}},
        "native_profile": file_identity(profile_path), "runtime_scratch": scratch,
    }
    put_once(specification, definition)
    research.canonical_identity(root, specification)
    return file_identity(specification)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "native", "evidence", "original-release"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    print(stage(parser.parse_args()))


if __name__ == "__main__":
    main()
