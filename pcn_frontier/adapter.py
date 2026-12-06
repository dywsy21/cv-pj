"""Stable PCN view identities and a resumable per-appearance completion cache."""

import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from pcn_experiment.data import (
    CATEGORIES, COMPLETE_POINTS, PCNSplits, read_cloud, sample_partial,
)


SPLIT_SHA256 = "ead83212d420fcee5fc461603e76bb88131f3faadeb6132e8657cfa04386c9d2"
OVERLAP_SHA256 = "dcd26ad58da58a374c870a536d67f9e1e2ecdc97c0b049dfd755a8254cc5369e"
ARCHIVE_SHA256 = "3e2d6df7d5bbf2c556005f2040b9f57d525942890a8eded62d387b6bd0c7b8c3"
COUNTS = {"val": (800, 797), "test": (1200, 1189)}
SEEDS = (17, 29, 43)
CACHE_SCHEMA = 1
PRODUCER = "producer.json"


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha256(array):
    # Numpy's byte order is part of the identity, and callers use explicit dtypes.
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _atomic_file(path, callback, *, exclusive=False, durable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        pending = Path(stream.name)
        try:
            callback(stream)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
            if exclusive:
                os.link(pending, path)
            else:
                pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    if durable:
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_json(path, data, *, exclusive=False):
    payload = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _atomic_file(path, lambda stream: stream.write(payload), exclusive=exclusive, durable=True)


def atomic_text(path, content):
    _atomic_file(path, lambda stream: stream.write(content.encode("utf-8")), durable=True)


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_csv(path, rows, columns):
    import io

    content = io.StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, content.getvalue())


@dataclass(frozen=True)
class Sample:
    split: str
    taxonomy: str
    model: str
    view: int = 0

    @property
    def key(self):
        return f"{self.taxonomy}/{self.model}"

    @property
    def token(self):
        return f"{self.split}/{self.key}/{self.view:02d}"

    @classmethod
    def parse(cls, token):
        split, taxonomy, model, view = token.split("/")
        if (
            split not in ("train", "val", "test")
            or taxonomy not in CATEGORIES
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", model) is None
            or re.fullmatch(r"0[0-7]", view) is None
            or (split != "train" and view != "00")
        ):
            raise ValueError(f"Invalid PCN appearance token {token!r}")
        return cls(split, taxonomy, model, int(view))

    def partial_path(self, data_root):
        return Path(data_root) / self.split / "partial" / self.taxonomy / self.model / f"{self.view:02d}.pcd"

    def complete_path(self, data_root):
        return Path(data_root) / self.split / "complete" / self.taxonomy / f"{self.model}.pcd"

    def cache_path(self, root):
        return Path(root) / f"{self.token}.npy"


def official_splits(split_file, overlap_evidence):
    splits = PCNSplits(split_file, overlap_evidence)
    if (splits.sha256, splits.overlap_evidence_sha256) != (SPLIT_SHA256, OVERLAP_SHA256):
        raise ValueError("The manifest or overlap audit differs from the frozen PCN data identities")
    return splits


def appearances(splits, split, views=(0,), *, train_strict=True, train_order_seed=20261126):
    """Keep published holdout order and interleave a hashed training order by taxonomy."""
    records = splits.records[split]
    if split == "train":
        if not views or len(set(views)) != len(views) or any(view not in range(8) for view in views):
            raise ValueError("Train views must be a nonempty, unique subset of 0 through 7")
        excluded = set(read_json(splits.overlap_evidence_path)["excluded_train_keys"]) if train_strict else set()
        groups = {taxonomy: [] for taxonomy in CATEGORIES}
        for record in records:
            if record.key not in excluded:
                groups[record.taxonomy].append(record)
        if len(excluded) != (14 if train_strict else 0) or sum(map(len, groups.values())) != 28974 - len(excluded):
            raise ValueError("Unexpected training exclusion count")
        for group in groups.values():
            group.sort(key=lambda record: hashlib.sha256(f"{train_order_seed}/{record.key}".encode()).digest())
        records = [
            group[index] for index in range(max(map(len, groups.values())))
            for group in groups.values() if index < len(group)
        ]
    elif tuple(views) != (0,):
        raise ValueError("Published PCN holdout uses exactly view00")
    # Produce one observation per object before beginning a second training view.
    return [Sample(split, record.taxonomy, record.model, view) for view in views for record in records]


def read_tokens(path, split=None):
    samples = [Sample.parse(token) for token in Path(path).read_text(encoding="utf-8").splitlines()]
    if not samples or len(set(samples)) != len(samples):
        raise ValueError(f"Expected nonempty, unique appearance tokens in {path}")
    if split is not None and any(sample.split != split for sample in samples):
        raise ValueError(f"Appearance list contains tokens outside of {split}: {path}")
    return samples


def load_partial(data_root, sample):
    return read_cloud(sample.partial_path(data_root))


def load_complete(data_root, sample):
    complete = read_cloud(sample.complete_path(data_root))
    if complete.shape != (COMPLETE_POINTS, 3):
        raise ValueError(f"Expected {COMPLETE_POINTS} GT points for {sample.token}")
    return complete


def sample_legacy(partial, sample, seed):
    """Return deterministic 2048 coordinates, genuine-point mask, and source row indices."""
    object_seed = int.from_bytes(hashlib.blake2b(sample.key.encode(), digest_size=8).digest(), "little")
    split_seed = {"train": 1, "val": 2, "test": 3}[sample.split]
    # For holdouts, this is identical to the archived PCNDataset fixed-view stream.
    rng = np.random.default_rng(np.random.SeedSequence([seed, split_seed, sample.view, object_seed]))
    return sample_partial(partial, rng)


def record_sample(digest, sample, points, valid, indices):
    """Hash exact inputs in official manifest order, matching the old holdout evaluator."""
    digest.update(sample.key.encode("utf-8") + b"\0")
    for array, dtype in ((indices, "<i8"), (points, "<f4"), (valid, "?")):
        digest.update(np.ascontiguousarray(array, dtype=dtype).tobytes())


def as_prediction(points):
    points = np.asarray(points)
    if points.shape != (COMPLETE_POINTS, 3) or points.dtype != np.float32 or not np.isfinite(points).all():
        raise ValueError(f"Expected a finite float32 [{COMPLETE_POINTS}, 3] completion, got {points.shape} {points.dtype}")
    return np.ascontiguousarray(points, dtype="<f4")


def put_prediction(root, sample, points):
    path = sample.cache_path(root)
    prediction = as_prediction(points)
    _atomic_file(path, lambda stream: np.save(stream, prediction, allow_pickle=False), exclusive=True)
    return path


def get_prediction(root, sample):
    return as_prediction(np.load(sample.cache_path(root), allow_pickle=False))


def bind_cache(root, profile):
    """Multiple shards can resume the same cache only with the identical producer profile."""
    identity = {"schema": CACHE_SCHEMA, "split_sha256": SPLIT_SHA256, "overlap_sha256": OVERLAP_SHA256, **profile}
    path = Path(root) / PRODUCER
    try:
        atomic_json(path, identity, exclusive=True)
    except FileExistsError:
        if read_json(path) != identity:
            raise ValueError(f"Cannot reuse {root} with a different model, sampling recipe, or environment") from None
    return path


def verify_test_samples(samples, canonical):
    """Require the exact full manifest and its order for official test."""
    if list(samples) != list(canonical) or len(samples) != COUNTS["test"][0]:
        raise ValueError("A locked test must use the full official test view00 manifest")
