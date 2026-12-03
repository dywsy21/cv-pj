"""Translate a locked official roster into raw-content-only prediction requests."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np

from .adapter import (
    COUNTS, PRODUCER, array_sha256, as_prediction, get_prediction, put_prediction, read_json, read_tokens,
    sha256_file, write_csv,
)
from .release import CONTENT_KEY
from .selection import ENVIRONMENT, GROUP, put_once, token_digest


INPUT_COLUMNS = ("file", "raw_pcd_sha256")
MAPPING_COLUMNS = ("token", *INPUT_COLUMNS)
WORKER_ENVIRONMENT = {*ENVIRONMENT, "PYTHONDONTWRITEBYTECODE", "TRITON_DEFAULT_FP_FUSION"}
PROGRAM_SUFFIXES = {".py", ".sh", ".so", ".pt", ".pth", ".yaml", ".yml", ".toml"}


def copy_raw(source, destination, fingerprint):
    if not destination.exists():
        with NamedTemporaryFile(dir=destination.parent, prefix=".raw-", delete=False) as stream:
            pending = Path(stream.name)
            try:
                with source.open("rb") as raw:
                    shutil.copyfileobj(raw, stream)
                stream.flush()
                os.fsync(stream.fileno())
                if sha256_file(pending) != fingerprint:
                    raise ValueError(f"Raw input changed during transport: {source}")
                os.chmod(pending, 0o400)
                os.link(pending, destination)
            finally:
                pending.unlink(missing_ok=True)
    if destination.is_symlink() or sha256_file(destination) != fingerprint:
        raise ValueError(f"The staged raw input changed: {destination.name}")


def bind_csv(path, values, columns):
    if path.exists():
        import csv

        with path.open(newline="", encoding="utf-8") as stream:
            table = csv.DictReader(stream)
            if tuple(table.fieldnames) != columns or list(table) != values:
                raise ValueError(f"Cannot resume with a different mapping: {path.name}")
    else:
        write_csv(path, values, columns)
    return sha256_file(path)


def prepare_requests(samples, original, opaque, private):
    rows = []
    copies = opaque / "input"
    copies.mkdir(exist_ok=True)
    for index, sample in enumerate(samples):
        source = sample.partial_path(original)
        fingerprint = sha256_file(source)
        name = f"scan-{index:04d}.pcd"
        copy_raw(source, copies / name, fingerprint)
        rows.append({"token": sample.token, "file": name, "raw_pcd_sha256": fingerprint})
    manifest = copies / "inputs.csv"
    manifest_sha = bind_csv(manifest, [{key: row[key] for key in INPUT_COLUMNS} for row in rows], INPUT_COLUMNS)
    mapping_sha = bind_csv(private / "map.csv", rows, MAPPING_COLUMNS)
    return manifest, manifest_sha, mapping_sha, rows


def content_prediction(output, fingerprint):
    path = output / f"{fingerprint}.npy"
    if path.is_symlink():
        raise ValueError(f"Anonymous prediction cannot link to another location: {path.name}")
    return as_prediction(np.load(path, allow_pickle=False))


def verify_context(environment, specification):
    lock_path = Path(environment["PCN_FRONTIER_SELECTION_LOCK"]).resolve(strict=True)
    lock_digest = sha256_file(lock_path)
    if lock_digest != environment["PCN_FRONTIER_SELECTION_LOCK_SHA256"]:
        raise ValueError("The supplied selection lock changed")
    target_id = environment["PCN_FRONTIER_TEST_TARGET"]
    lock = read_json(lock_path)
    target = lock["targets"][target_id]
    if lock.get("execution_scope") != "joint" or target["inference"].get("input_key") != CONTENT_KEY:
        raise ValueError("This transport is for one registered content-key joint target")
    if any(sha256_file(path) not in target["frozen_files"].values() for path in (specification, Path(__file__))):
        raise ValueError("The transport source and worker specification must be frozen target files")
    output = lock_path.parent / GROUP / target_id
    paths = {}
    for role, relative in (("INPUT_ROOT", "input-only"), ("TOKENS", "test-view00.txt"), ("CACHE", "predictions")):
        path = Path(environment[f"PCN_FRONTIER_TEST_{role}"])
        if path.resolve(strict=True) != (output / relative).resolve(strict=True):
            raise ValueError(f"The locked transport received an unexpected {role} path")
        paths[role] = path
    start = read_json(output / "started.json")
    if (start["run_id"] != environment["PCN_FRONTIER_TEST_RUN_ID"] or start["selection_lock_sha256"] != lock_digest
            or start["target_id"] != target_id):
        raise ValueError("The transport does not belong to the target's first execution")
    return paths, output, lock, target, start


def worker_profile(specification, lock, tracked):
    configuration = read_json(specification)
    command = configuration["command"]
    env = configuration.get("environment", {})
    if (configuration["schema"] != 1 or not command or not Path(command[0]).is_absolute()
            or any(not isinstance(value, str) or not value or "\0" in value for value in command)
            or any(key not in WORKER_ENVIRONMENT or not isinstance(value, str) or "\0" in value
                   for key, value in env.items())):
        raise ValueError("Invalid anonymous worker command or environment")
    if sha256_file(command[0]) not in tracked.values():
        raise ValueError("The anonymous worker executable must be a frozen target file")
    dependencies = {Path(path) for path in configuration["dependency_files"]}
    for argument in command[1:]:
        value = argument.partition("=")[2] if argument.startswith("--") and "=" in argument else argument
        candidate = Path(value)
        if candidate.is_absolute() and candidate.suffix in PROGRAM_SUFFIXES:
            dependencies.add(candidate)
    if any(not path.is_absolute() or sha256_file(path) not in tracked.values() for path in dependencies):
        raise ValueError("The anonymous worker files must be named in the frozen target files")
    dataset = lock["dataset"]
    reserved_paths = {dataset[key] for key in ("root", "split_file", "overlap_evidence")}
    for value in (*command, *env.values()):
        if "PCN_FRONTIER_TEST_" in value or "PCN_FRONTIER_SELECTION_LOCK" in value or any(path in value for path in reserved_paths):
            raise ValueError("The anonymous worker cannot receive the official archive or named roster")
    return command, {"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1", **env}


def transport(specification, environment):
    paths, output, lock, target, start = verify_context(environment, specification)
    command, worker_env = worker_profile(specification, lock, target["frozen_files"])
    samples = read_tokens(paths["TOKENS"], "test")
    if len(samples) != COUNTS["test"][0] or len(set(samples)) != len(samples) or any(sample.view != 0 for sample in samples):
        raise ValueError("The bridge requires the full unique official single-view roster")
    cache = paths["CACHE"]
    if sha256_file(cache / PRODUCER) != target["validation_producer_sha256"]:
        raise ValueError("The locked prediction cache has a different producer binding")
    private, opaque = output / "transport-receipts", output / "anonymous-worker"
    private.mkdir(exist_ok=True)
    opaque.mkdir(exist_ok=True)
    results = opaque / "predictions"
    results.mkdir(exist_ok=True)
    manifest, input_sha, map_sha, rows = prepare_requests(samples, paths["INPUT_ROOT"], opaque, private)
    raw_pairs = [(row["token"], row["raw_pcd_sha256"]) for row in rows]
    raw_digest = token_digest(raw_pairs)
    prepared = read_json(output / "input-ready.json")
    if (prepared["raw_partials_sha256"] != raw_digest or prepared["tokens_sha256"] != sha256_file(paths["TOKENS"])
            or prepared["run_id"] != start["run_id"]):
        raise ValueError("Raw transport does not match the executor's original input seal")
    fingerprints = {row["raw_pcd_sha256"] for row in rows}
    intent = {
        "schema": 1, "run_id": start["run_id"], "selection_lock_sha256": start["selection_lock_sha256"],
        "target_id": target["id"], "input_key": CONTENT_KEY, "raw_objects": len(samples),
        "distinct_raw_sha256": len(fingerprints), "canonical_raw_order_sha256": raw_digest,
        "opaque_manifest_sha256": input_sha, "canonical_private_mapping_sha256": map_sha,
        "anonymous_worker_specification_sha256": sha256_file(specification),
    }
    put_once(private / "input-transport.json", intent)
    expected_files = {f"{fingerprint}.npy" for fingerprint in fingerprints}
    if not expected_files.issubset({path.name for path in results.glob("*.npy")}):
        subprocess.run([*command, "--inputs", str(manifest), "--output", str(results)], env=worker_env,
                       cwd=opaque, check=True, stdin=subprocess.DEVNULL)
    if sha256_file(manifest) != input_sha or sha256_file(private / "map.csv") != map_sha:
        raise ValueError("The completed worker changed the input or mapping receipt")
    if {path.name for path in results.glob("*.npy")} != expected_files:
        raise ValueError("Anonymous output names must match the complete content-SHA set")
    canonical = []
    anonymous = hashlib.sha256()
    emitted = {}
    for sample, row in zip(samples, rows, strict=True):
        fingerprint = row["raw_pcd_sha256"]
        if sha256_file(manifest.parent / row["file"]) != fingerprint:
            raise ValueError(f"The worker changed a staged raw file: {row['file']}")
        points = content_prediction(results, fingerprint)
        prediction_sha = array_sha256(points)
        if fingerprint not in emitted:
            emitted[fingerprint] = prediction_sha
            anonymous.update(bytes.fromhex(fingerprint) + bytes.fromhex(prediction_sha))
        if not sample.cache_path(cache).is_file():
            put_prediction(cache, sample, points)
        if array_sha256(get_prediction(cache, sample)) != prediction_sha:
            raise ValueError(f"The mapped canonical output changed: {sample.token}")
        canonical.append((sample.token, prediction_sha))
    seal = {**intent, "anonymous_coordinates_in_first_occurrence_order_sha256": anonymous.hexdigest(),
            "canonical_prediction_coordinates_sha256": token_digest(canonical),
            "duplicate_raw_aliases_share_output": len(samples) - len(fingerprints)}
    put_once(private / "transport-complete.json", seal)
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-spec", type=Path, required=True)
    args = parser.parse_args()
    seal = transport(args.worker_spec.resolve(strict=True), os.environ)
    print(seal["canonical_prediction_coordinates_sha256"])


if __name__ == "__main__":
    main()
