"""File and array contracts shared by the home inference and train exporters."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np


SOURCE_ORDER = ("q", "symm", "x", "z", "xz", "simba")
PRIMITIVES = ("hyper_i", "symm", "hyper_x", "cra", "hyper_z", "hyper_xz", "simba")
TRAIN_VISIT = re.compile(r"train/(\d{8})/([A-Za-z0-9][A-Za-z0-9_-]*)/(0[0-7])")
SHA256 = re.compile(r"[a-f0-9]{64}")


def train_parts(token):
    match = TRAIN_VISIT.fullmatch(token)
    if not match:
        raise ValueError(f"Expected a registered train/<synset>/<shape>/<view> token: {token!r}")
    return match.groups()


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path, expected):
    if not isinstance(expected, str) or not SHA256.fullmatch(expected):
        raise ValueError(f"Missing or invalid expected file digest: {path}")
    actual = sha_file(path)
    if actual != expected:
        raise ValueError(f"File digest mismatch for {path}: actual {actual}, expected {expected}")
    return path


def sha_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def canonical_sha(points):
    value = points.copy()
    value[value == 0] = 0
    return sha_array(value[np.lexsort(value.T[::-1])])


def cloud(array, exact_count=None):
    if (array.dtype != np.dtype("<f4") or array.ndim != 2 or array.shape[1] != 3
            or not len(array) or (exact_count is not None and len(array) != exact_count)
            or not array.flags.c_contiguous or not np.isfinite(array).all()):
        raise ValueError(f"Invalid float32 XYZ, shape={array.shape}, dtype={array.dtype}")
    return array


def emit_json(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def read_inference(path):
    with np.load(path, allow_pickle=False) as record:
        receipt = json.loads(record["receipt"].item())
        arrays = {key: record[key] for key in record.files if key != "receipt"}
    if receipt.get("kind") != "home-native-single-scan" or {
        name: sha_array(value) for name, value in arrays.items()
    } != receipt.get("array_sha256"):
        raise ValueError(f"Changed home inference bundle: {path}")
    return arrays, receipt


def read_smoke_registration(path, expected_sha):
    verify_file(path, expected_sha)
    registry = json.loads(path.read_text())
    records = registry["records"]
    if not records or len(records) != len({row["token"] for row in records}):
        raise ValueError("The home registration must contain distinct physical visits")
    for row in records:
        train_parts(row["token"])
        if row["role"] not in ("old-view00-reference", "fit") or not SHA256.fullmatch(row["raw_pcd_sha256"]):
            raise ValueError(f"Invalid registered home scan: {row}")
    return registry
