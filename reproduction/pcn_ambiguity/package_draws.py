"""Verify inference receipts and package the low-score predictions for sharing."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import numpy as np


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


def add_bytes(archive, name, payload):
    entry = tarfile.TarInfo(name)
    entry.size = len(payload)
    archive.addfile(entry, io.BytesIO(payload))


def package(source, selection, output):
    with selection.open(newline="") as handle:
        selected = list(csv.DictReader(handle))
    tokens = {row["token"] for row in selected}
    if not tokens or len(tokens) != len(selected):
        raise ValueError("Each selected object must have a unique test token")
    receipts, identities = {}, {}
    for path in sorted((source / "receipts").glob("sample-*.json")):
        info = json.loads(path.read_bytes())
        model = info["model"]["model"]
        if model not in ("hyper-pcn", "simba") or len(info["draw_seeds"]) != 8:
            raise ValueError(f"Unexpected model or number of draws in {path}")
        identity = {k: info[k] for k in ("model", "split_sha256", "input_seed", "draw_seeds",
                                         "batch_size", "precision", "inference_source_sha256")}
        if identities.setdefault(model, identity) != identity:
            raise ValueError(f"Shards disagree on the inference settings for {model}")
        for row in info["samples"]:
            key = model, row["token"]
            if key in receipts:
                raise ValueError(f"Duplicate receipt for {key}")
            receipts[key] = row
    if set(receipts) != {(model, token) for model in ("hyper-pcn", "simba") for token in tokens}:
        raise ValueError("Every object must have a receipt for both models")

    output.parent.mkdir(parents=True, exist_ok=True)
    index = io.StringIO()
    table = csv.writer(index, lineterminator="\n")
    table.writerow(["token", "model", "slice_index", "base_seed", "cuda_seed",
                    "input_xyz_sha256", "prediction_xyz_sha256", "file"])
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        raw_archive = Path(stage) / "predictions.tar"
        with tarfile.open(raw_archive, "w") as archive:
            add_bytes(archive, "low-f-score.csv", selection.read_bytes())
            add_bytes(archive, "run-provenance.json",
                      (json.dumps(identities, ensure_ascii=False, indent=2) + "\n").encode())
            for row in selected:
                key = Path(row["taxonomy_id"]) / row["model_id"]
                case = source / "cases" / key
                for file, field in (("input.npy", "input_xyz_sha256"),
                                    ("partial_raw.npy", "raw_xyz_sha256"), ("gt.npy", "gt_xyz_sha256")):
                    if fingerprint(np.load(case / file, allow_pickle=False)) != row[field]:
                        raise ValueError(f"Input or reference mismatch for {row['token']}: {file}")
                for model, identity in sorted(identities.items()):
                    file = case / f"{model}.npy"
                    draws = np.load(file, allow_pickle=False, mmap_mode="r")
                    record = receipts[model, row["token"]]
                    hashes = [fingerprint(cloud) for cloud in draws]
                    if (draws.shape != (8, 16384, 3) or draws.dtype != np.dtype("<f4")
                            or hashes != record["prediction_xyz_sha256"]
                            or record["input_xyz_sha256"] != row["input_xyz_sha256"]):
                        raise ValueError(f"Prediction mismatch for {model} on {row['token']}")
                    name = str(Path("predictions") / key / file.name)
                    add_bytes(archive, name, file.read_bytes())
                    for n, (seed, digest) in enumerate(zip(identity["draw_seeds"], hashes)):
                        seed_bytes = hashlib.blake2b(f"{seed}/{row['token']}".encode(), digest_size=4).digest()
                        table.writerow([row["token"], model, n, seed, int.from_bytes(seed_bytes, "little"),
                                        record["input_xyz_sha256"], digest, name])
            add_bytes(archive, "draw-index.csv", index.getvalue().encode())
            add_bytes(archive, "README.txt", (
                "predictions/<taxonomy_id>/<model_id>/{hyper-pcn,simba}.npy\n"
                "Each .npy is a little-endian float32 array with shape (8, 16384, 3). "
                "Use numpy.load(path, allow_pickle=False)[slice_index].\n"
                "draw-index.csv identifies every model input, slice, seed and output digest. "
                "Digests cover C-order float32 XYZ bytes before the NPY header.\n"
                "Use low-f-score.csv and the official PCN test split for the paired raw view 00 and GT.\n"
            ).encode())
        compressed = Path(stage) / "predictions.tar.zst"
        subprocess.run(["zstd", "-q", "-10", "-T2", "--long=24", str(raw_archive),
                        "-o", str(compressed)], check=True)
        subprocess.run(["zstd", "-qt", str(compressed)], check=True)
        compressed.replace(output)
    print(f"{len(selected)} objects, {len(receipts) * 8} predictions, {output.stat().st_size} bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("selection", type=Path)
    cli.add_argument("output", type=Path)
    params = cli.parse_args()
    package(params.source, params.selection, params.output)
