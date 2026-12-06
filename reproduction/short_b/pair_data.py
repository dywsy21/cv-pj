"""Accept only the sealed 5,120 unique clean train objects and immutable raw/source bindings."""
import csv
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from export_qstar import ROUND, WIDE, PROFILE, CHECKPOINT, WORKER
from public_worker import SOURCE_ORDER, atomic_file, file_sha, points32, xyz_sha


TRAIN = ROUND.parent / "data/PCN/train"
CLEAN = "cacf4f33f273b021295a0d67da194721dd4b03c29111425cf5ec894d37e5e604"
CLEAN_RECEIPT = "46d1b37be59399621083fd89fd851ffede3339f62c589f0bee2d320640e0e545"
ORACLE = "7b375d9e214f25b65672fa65a9b01498f6ba31c8cb3f629b617f790ef7c1884b"
SOURCE_RECEIPT = "1fe772845682958f928ab8c7be870317c00561f2b2f4d8d891fbe4fb0c3c97cd"
RAW_ROWS = "68a91a934b4816aefc1969f36a74433734efde4bd0743863076daebe92c3c4f9"


def canonical():
    assert file_sha(Path("conditional-train5120.txt")) == CLEAN
    assert file_sha(Path("conditional-train5120-identity.json")) == CLEAN_RECEIPT
    assert file_sha(Path("gate-summary.json")) == ORACLE
    assert json.loads(Path("gate-summary.json").read_text())["passed"]
    keys = Path("conditional-train5120.txt").read_text().splitlines()
    assert len(keys) == len(set(keys)) == 5120
    assert all(re.fullmatch(r"train/\d{8}/[a-f0-9]+/00", t) for t in keys)
    return keys


def load_context():
    seal = ROUND / "backbone/spatial-field-fm/real-view-fork/sealed/receipt.json"
    reference = ROUND / "shared/train-view00.raw.csv"
    assert file_sha(seal) == SOURCE_RECEIPT and file_sha(reference) == RAW_ROWS
    desc = json.loads(seal.read_text())
    cache = {("q" if key == "geo" else key): Path(path)
             for key, path in zip(desc["active_fm_roles"], desc["inputs"], strict=True)}
    for file, expected in zip(cache.values(), desc["producer_sha256"], strict=True):
        assert file_sha(file/"producer.json") == expected
    assert list(cache) == list(SOURCE_ORDER)
    keys = canonical()
    with reference.open(newline="") as stream:
        metadata = {r["token"]:r for r in csv.DictReader(stream)}
    assert all(key in metadata for key in keys)
    return keys, metadata, cache


def leaf(root, token):
    return root / token[6:-3]


def arm_file(node, name):
    return node / f"{name}.npy"


def ready_file(node, name):
    return node / f"{name}.json"


def bound_array(path, expected):
    value = np.load(path, allow_pickle=False)
    if file_sha(path) != expected:
        raise ValueError(f"Changed signed array: {path}")
    return value


def emit(path, array):
    if path.exists():
        old = np.load(path,allow_pickle=False)
        assert np.array_equal(old.view(np.uint32), array.view(np.uint32))
    else:
        atomic_file(path, lambda stream: np.save(stream, array, allow_pickle=False))
    return file_sha(path)


def emit_json(path, data):
    encoded = (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    atomic_file(path,lambda stream: stream.write(encoded))


def original_raw(token, metadata):
    from pcn_experiment.data import read_cloud
    path = TRAIN / "partial" / token[6:-3] / "00.pcd"
    assert file_sha(path) == metadata["partial_file_sha256"]
    points = read_cloud(path)
    assert xyz_sha(points) == metadata["partial_xyz_sha256"]
    return points


def original_complete(token, metadata):
    from pcn_experiment.data import read_cloud
    path = TRAIN / "complete" / f"{token[6:-3]}.pcd"
    assert file_sha(path) == metadata["complete_file_sha256"]
    return points32(read_cloud(path))


def source_xyz(token, source, registered=None):
    arrays = {name: points32(np.load(root/f"{token}.npy",allow_pickle=False)) for name, root in source.items()}
    if registered is not None:
        assert {k:xyz_sha(v) for k,v in arrays.items()} == registered
    return arrays
