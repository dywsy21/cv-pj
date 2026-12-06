"""Prepare and infer the official validation observations using content-only keys."""

import argparse
import csv
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time

import numpy as np

from .adapter import atomic_json, read_json, sha256_file, write_csv


CLOUDS = ("q", "symm", "x", "z", "xz", "simba")
INPUT_COLS = ("file", "raw_pcd_sha256")
PROVIDER_SHA256 = "8af71cebe4006bb403eb6a070c73f9e6e23540de5a8540d9d3a7ee0f826801f5"


def prepare(data_root, split, exclusions, root):
    from .adapter import COUNTS, appearances, official_splits

    splits = official_splits(split, exclusions)
    samples = appearances(splits, "val")
    root.mkdir()
    inference = root / "inference"
    inference.mkdir()
    rows = []
    for index, sample in enumerate(samples):
        source = sample.partial_path(data_root)
        file = f"scan-{index:04d}.pcd"
        destination = inference / file
        os.link(source, destination)
        raw = sha256_file(destination)
        rows.append({"token": sample.token, "file": file, "raw_pcd_sha256": raw,
                     "strict_eligible": sample.key not in splits.overlap_keys["val"]})
    if (len(rows), sum(row["strict_eligible"] for row in rows)) != COUNTS["val"]:
        raise ValueError("Validation counts do not match the official data")
    write_csv(inference / "inputs.csv", [{key: row[key] for key in INPUT_COLS} for row in rows], INPUT_COLS)
    scoring = root / "scoring"
    scoring.mkdir()
    write_csv(scoring / "map.csv", rows, ("token", *INPUT_COLS, "strict_eligible"))
    grouped = {}
    for row in rows:
        grouped.setdefault(row["raw_pcd_sha256"], []).append(row["file"])
    atomic_json(scoring / "roster.json", {
        "split": "val", "objects": len(rows), "strict_objects": COUNTS["val"][1],
        "distinct_pcd_sha256": len(grouped),
        "duplicate_raw_sha256": {sha: files for sha, files in grouped.items() if len(files) > 1},
        "inference_csv_sha256": sha256_file(inference / "inputs.csv"),
        "scoring_csv_sha256": sha256_file(scoring / "map.csv"), "content_domain": "deployment/",
    }, exclusive=True)


def xyz_sha(points):
    return hashlib.sha256(points.tobytes(order="C")).hexdigest()


def read_inputs(path):
    with path.open(newline="") as stream:
        csv_rows = csv.DictReader(stream)
        if tuple(csv_rows.fieldnames) != INPUT_COLS:
            raise ValueError("Inference input may contain only opaque PCD filenames and their SHA-256")
        rows = list(csv_rows)
    if [row["file"] for row in rows] != [f"scan-{index:04d}.pcd" for index in range(800)]:
        raise ValueError("Invalid opaque validation roster")
    if any(not re.fullmatch(r"[a-f0-9]{64}", row["raw_pcd_sha256"]) for row in rows):
        raise ValueError("Invalid raw PCD fingerprint")
    return rows


def cloud_hashes(values):
    if len(values) != len(CLOUDS):
        raise ValueError("A provider must return six named proposal clouds")
    if any(array.shape != (16384, 3) or array.dtype != np.float32 or not np.isfinite(array).all() for array in values):
        raise ValueError("A proposal violates the 16,384-point FP32 XYZ contract")
    return [xyz_sha(value) for value in values]


def validate_existing(file, raw_xyz):
    with np.load(file, allow_pickle=False) as data:
        clouds = [data[key] for key in CLOUDS]
        hashes = cloud_hashes(clouds)
        if data["raw_xyz_sha256"].item() != raw_xyz or data["clouds_sha256"].tolist() != hashes:
            raise ValueError(f"Changed cached proposal: {file}")
    return hashes


def put_clouds(file, xyz, clouds, checksums):
    with NamedTemporaryFile(dir=file.parent, prefix=".pending-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.savez(stream, **dict(zip(CLOUDS, clouds, strict=True)), raw_xyz_sha256=xyz, clouds_sha256=checksums)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(pending, file)
        finally:
            pending.unlink(missing_ok=True)


@contextmanager
def locked_output(output):
    output.mkdir(exist_ok=True)
    with (output / ".producer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def produce(input_csv, output, provider_spec, q_reference):
    import torch

    from frontier_fm.export import load_factory
    from pcn_experiment.data import read_cloud

    torch.set_num_threads(1)
    if sha256_file(provider_spec) != PROVIDER_SHA256:
        raise ValueError("The frozen single-observation provider changed")
    rows = read_inputs(input_csv)
    identity = {
        "schema": 1, "protocol": "one original PCD, content-derived deployment token, separate model proposals",
        "input_csv_sha256": sha256_file(input_csv), "source_sha256": sha256_file(__file__),
        "provider_spec_sha256": PROVIDER_SHA256, "reference_q_sha256": sha256_file(q_reference),
        "roles": list(CLOUDS), "inference_batch_size": 1, "native_padding_batch": 8,
    }
    with locked_output(output), torch.inference_mode():
        profiles = output / "producer.json"
        if profiles.exists():
            if read_json(profiles) != identity:
                raise ValueError("Cannot resume the proposal cache with a different producer or input")
        else:
            atomic_json(profiles, identity, exclusive=True)
        factory = load_factory("frontier_fm.providers:create", provider_spec, torch.device("cuda"))

        def read_input(filename, fingerprint):
            path = input_csv.parent / filename
            if sha256_file(path) != fingerprint:
                raise ValueError(f"Raw PCD bytes changed for {filename}")
            return np.ascontiguousarray(read_cloud(path), dtype=np.float32)

        def forward(raw, fingerprint):
            return [np.ascontiguousarray(item[0]) for item in factory((raw,), (f"deployment/{fingerprint}",))]

        duplicate_checks = []
        summary = hashlib.sha256()
        start = time.monotonic()
        for index, row in enumerate(rows):
            fingerprint = row["raw_pcd_sha256"]
            raw = read_input(row["file"], fingerprint)
            raw_xyz = xyz_sha(raw)
            file = output / f"{fingerprint}.npz"
            if file.exists():
                hashes = validate_existing(file, raw_xyz)
            else:
                predictions = forward(raw, fingerprint)
                hashes = cloud_hashes(predictions)
                put_clouds(file, raw_xyz, predictions, hashes)
            summary.update(bytes.fromhex(fingerprint) + b"".join(bytes.fromhex(digest) for digest in hashes))
            if index == 0:
                with np.load(file, allow_pickle=False) as data:
                    if not np.array_equal(data["q"].view(np.uint32), np.load(q_reference, allow_pickle=False).view(np.uint32)):
                        raise ValueError("The warm shared initial cloud differs from the same raw cold CLI fixture")
            if index in (0, 7, 15) and not (output / "first16.json").exists():
                alias = f"same-bytes-{index:04d}.pcd"
                alias_path = input_csv.parent / alias
                if not alias_path.exists():
                    os.link(input_csv.parent / row["file"], alias_path)
                alias_xyz = read_input(alias, fingerprint)
                if cloud_hashes(forward(alias_xyz, fingerprint)) != hashes:
                    raise ValueError(f"XYZ changed under a file rename or repeated run for {alias}")
                duplicate_checks.append({"raw_pcd_sha256": fingerprint, "original": row["file"], "alias": alias,
                                         "all_six_clouds_bitwise": True})
            if index == 15 and not (output / "first16.json").exists():
                atomic_json(output / "first16.json", {
                    "objects": index + 1, "cold_cli_q_bitwise": True, "renamed_input": duplicate_checks,
                    "prefix_sha256": summary.hexdigest(), "elapsed_seconds": time.monotonic() - start,
                }, exclusive=True)
            if (index + 1) % 64 == 0:
                print(f"{index + 1}/{len(rows)} content-keyed observations", flush=True)
        distinct = len({row["raw_pcd_sha256"] for row in rows})
        atomic_json(output / "complete.json", {
            "objects": len(rows), "distinct_raw_pcd_sha256": distinct, "clouds_per_raw": len(CLOUDS),
            "coordinates_sha256": summary.hexdigest(), "producer_sha256": sha256_file(profiles),
            "elapsed_seconds": time.monotonic() - start,
        }, exclusive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="phase", required=True)
    prep = actions.add_parser("prepare")
    for name in ("data-root", "split", "exclusions", "root"):
        prep.add_argument("--" + name, type=Path, required=True)
    inference = actions.add_parser("produce")
    for name in ("input-csv", "output", "provider-spec", "q-reference"):
        inference.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.data_root, args.split, args.exclusions, args.root)
    else:
        produce(args.input_csv, args.output, args.provider_spec, args.q_reference)


if __name__ == "__main__":
    main()
