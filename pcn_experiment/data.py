"""Official eight-category PCN splits and reproducible partial-cloud sampling."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


CATEGORIES = {
    "02691156": "airplane",
    "02933112": "cabinet",
    "02958343": "car",
    "03001627": "chair",
    "03636649": "lamp",
    "04256520": "sofa",
    "04379243": "table",
    "04530566": "watercraft",
}
SPLIT_COUNTS = {"train": 28_974, "val": 800, "test": 1_200}
PARTIAL_POINTS = 2_048
COMPLETE_POINTS = 16_384


@dataclass(frozen=True)
class Record:
    taxonomy: str
    model: str

    @property
    def key(self):
        return f"{self.taxonomy}/{self.model}"


def _model_id(item, taxonomy):
    if not isinstance(item, str):
        raise ValueError(f"Expected a model ID string in {taxonomy}, got {item!r}")
    parts = item.split("/")
    if len(parts) == 2 and parts[0] == taxonomy:
        parts = parts[1:]
    if len(parts) != 1 or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", parts[0]) is None:
        raise ValueError(f"Invalid model ID {item!r} in {taxonomy}")
    return parts[0]


class PCNSplits:
    def __init__(self, path, overlap_evidence=None):
        self.path = Path(path).resolve()
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        groups = json.loads(raw)
        self.records = {split: [] for split in SPLIT_COUNTS}
        seen_taxonomies = set()
        seen_models = set()
        for group in groups:
            taxonomy = str(group["taxonomy_id"])
            if taxonomy not in CATEGORIES or taxonomy in seen_taxonomies:
                raise ValueError(f"Unexpected or repeated taxonomy {taxonomy!r}")
            seen_taxonomies.add(taxonomy)
            for split, records in self.records.items():
                for item in group[split]:
                    model = _model_id(item, taxonomy)
                    record = Record(taxonomy, model)
                    if record in seen_models:
                        raise ValueError(f"Repeated object {record.key} in official splits")
                    seen_models.add(record)
                    records.append(record)
        if seen_taxonomies != CATEGORIES.keys():
            raise ValueError(f"Expected PCN taxonomies {sorted(CATEGORIES)}, got {sorted(seen_taxonomies)}")
        for split, records in self.records.items():
            if len(records) != SPLIT_COUNTS[split]:
                raise ValueError(f"Expected {SPLIT_COUNTS[split]} {split} objects, got {len(records)}")
            if {record.taxonomy for record in records} != CATEGORIES.keys():
                raise ValueError(f"Missing categories in {split}")
        self.overlap_evidence_path = Path(overlap_evidence).resolve() if overlap_evidence else None
        self.overlap_evidence_sha256 = None
        self.overlap_keys = {split: set() for split in SPLIT_COUNTS}
        if self.overlap_evidence_path:
            raw_evidence = self.overlap_evidence_path.read_bytes()
            self.overlap_evidence_sha256 = hashlib.sha256(raw_evidence).hexdigest()
            evidence = json.loads(raw_evidence)
            if evidence["manifest_sha256"] != self.sha256:
                raise ValueError("Duplicate GT audit was produced from a different PCN split manifest")
            for match in evidence["matches"]:
                for item in match["holdout_matches"]:
                    if item["split"] not in ("val", "test"):
                        raise ValueError(f"Expected val/test in the duplicate GT audit, got {item['split']!r}")
                    self.overlap_keys[item["split"]].add(item["key"])
            for split, expected in (("val", 3), ("test", 11)):
                keys = self.overlap_keys[split]
                if len(keys) != expected or not keys.issubset({item.key for item in self.records[split]}):
                    raise ValueError(f"Duplicate GT audit must name {expected} official {split} objects")

    def counts(self):
        return {
            split: dict(sorted(Counter(CATEGORIES[item.taxonomy] for item in records).items()))
            for split, records in self.records.items()
        }

    def sanity_records(self):
        chosen = []
        seen_model_ids = set()
        counts = Counter()
        for item in self.records["train"]:
            if counts[item.taxonomy] == 4 or item.model in seen_model_ids:
                continue
            counts[item.taxonomy] += 1
            seen_model_ids.add(item.model)
            chosen.append(item)
        if len(chosen) != 32:
            raise ValueError("Expected four distinct training objects per category for sanity training")
        return chosen


def find_data_root(root):
    root = Path(root).resolve()
    candidates = [root, root / "PCN", root / "ShapeNet", root / "ShapeNetCompletion"]
    matches = [item for item in candidates if (item / "train" / "partial").is_dir()]
    if len(matches) != 1:
        raise ValueError(f"Expected one PCN directory with train/partial beneath {root}, got {matches}")
    return matches[0]


def cloud_path(stem):
    for extension in (".pcd", ".npy"):
        file = stem.with_suffix(extension)
        if file.is_file():
            return file
    raise FileNotFoundError(f"Expected {stem}.pcd or {stem}.npy")


def _read_pcd(path):
    with path.open("rb") as stream:
        header = {}
        for _ in range(128):
            line = stream.readline(8192)
            if not line:
                raise ValueError(f"Missing PCD DATA header in {path}")
            parts = line.decode("ascii").split()
            if parts and not parts[0].startswith("#"):
                header[parts[0].upper()] = parts[1:]
                if parts[0].upper() == "DATA":
                    break
        else:
            raise ValueError(f"PCD header exceeds 128 lines in {path}")

        fields = header.get("FIELDS", header.get("FIELD", ()))
        sizes = [int(value) for value in header["SIZE"]]
        kinds = header["TYPE"]
        counts = [int(value) for value in header.get("COUNT", ["1"] * len(fields))]
        if not (len(fields) == len(sizes) == len(kinds) == len(counts)):
            raise ValueError(f"Invalid PCD fields in {path}")
        xyz_columns = [fields.index(axis) for axis in ("x", "y", "z")]
        if any(counts[index] != 1 for index in xyz_columns):
            raise ValueError(f"Expected scalar XYZ coordinates in {path}")
        if "POINTS" in header:
            size = int(header["POINTS"][0])
        else:
            size = int(header["WIDTH"][0]) * int(header["HEIGHT"][0])
        if size <= 0:
            raise ValueError(f"Expected a nonempty PCD in {path}")

        encoding = header["DATA"][0].lower()
        if encoding == "ascii":
            offsets = np.cumsum([0, *counts[:-1]])
            xyz = np.loadtxt(stream, usecols=offsets[xyz_columns], dtype=np.float32, ndmin=2)
        elif encoding == "binary":
            widths = [n * width for n, width in zip(counts, sizes)]
            offsets = np.cumsum([0, *widths[:-1]])
            kind = {"F": "f", "I": "i", "U": "u"}
            names = ["x", "y", "z"]
            dtype = np.dtype({
                "names": names,
                "formats": [f"<{kind[kinds[i]]}{sizes[i]}" for i in xyz_columns],
                "offsets": offsets[xyz_columns].tolist(),
                "itemsize": sum(widths),
            })
            points = np.frombuffer(stream.read(), dtype=dtype, count=size)
            xyz = np.column_stack([points[name] for name in names])
        elif encoding == "binary_compressed":
            try:
                import open3d
            except ImportError as exc:
                raise RuntimeError(f"Install open3d to decode compressed PCD files such as {path}") from exc
            xyz = np.asarray(open3d.io.read_point_cloud(str(path)).points)
        else:
            raise ValueError(f"Unsupported PCD DATA encoding {encoding!r} in {path}")
        if len(xyz) != size:
            raise ValueError(f"PCD header says {size} points, read {len(xyz)} in {path}")
        return xyz


def read_cloud(path):
    if path.suffix == ".pcd":
        cloud = _read_pcd(path)
    elif path.suffix == ".npy":
        cloud = np.load(path, allow_pickle=False)
    else:
        raise ValueError(f"Unsupported point-cloud file {path}")
    cloud = np.ascontiguousarray(cloud, dtype=np.float32)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) == 0:
        raise ValueError(f"Expected a nonempty N×3 point cloud, got {cloud.shape} in {path}")
    if not np.isfinite(cloud).all():
        raise ValueError(f"Non-finite coordinate in {path}")
    return cloud


def sample_partial(cloud, rng):
    # Validity is by raw source index. Padding repeats are never marked valid.
    valid_count = min(len(cloud), PARTIAL_POINTS)
    if len(cloud) > PARTIAL_POINTS:
        source = rng.choice(len(cloud), PARTIAL_POINTS, replace=False)
    else:
        source = np.arange(len(cloud), dtype=np.int64)
    repeats = rng.choice(source, PARTIAL_POINTS - valid_count, replace=True)
    source_index = np.concatenate((source, repeats)).astype(np.int64, copy=False)
    valid_mask = np.arange(PARTIAL_POINTS) < valid_count
    return cloud[source_index], valid_mask, source_index


class PCNDataset(Dataset):
    def __init__(self, root, splits, split, seed, *, sanity=False, fixed_view=False):
        self.root = root
        self.split = split
        self.seed = seed
        self.records = splits.sanity_records() if split == "train" and sanity else splits.records[split]
        self.training = split == "train" and not fixed_view
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch):
        self._epoch.fill_(epoch)

    def __len__(self):
        return len(self.records)

    def partial_stem(self, record, view):
        return self.root / self.split / "partial" / record.taxonomy / record.model / f"{view:02d}"

    def complete_stem(self, record):
        return self.root / self.split / "complete" / record.taxonomy / record.model

    def __getitem__(self, index):
        record = self.records[index]
        # Per-record streams are independent of worker order and model initialization.
        split_seed = {"train": 1, "val": 2, "test": 3}[self.split]
        epoch = int(self._epoch) if self.training else 0
        object_seed = int.from_bytes(hashlib.blake2b(record.key.encode(), digest_size=8).digest(), "little")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, split_seed, epoch, object_seed]))
        view = int(rng.integers(8)) if self.training else 0
        reflection = np.ones(3, dtype=np.float32)
        if self.training:
            reflection[[0, 2]] = 1 - 2 * rng.integers(2, size=2)
        raw_partial = read_cloud(cloud_path(self.partial_stem(record, view)))
        partial, valid_mask, source_index = sample_partial(raw_partial, rng)
        complete = read_cloud(cloud_path(self.complete_stem(record)))
        if complete.shape != (COMPLETE_POINTS, 3):
            raise ValueError(f"Expected {COMPLETE_POINTS} complete points for {record.key}, got {len(complete)}")
        if self.training:
            partial = partial * reflection
            complete = complete * reflection
        return {
            "key": record.key,
            "taxonomy": record.taxonomy,
            "model": record.model,
            "view": view,
            "reflection": reflection,
            "partial": partial,
            "valid_mask": valid_mask,
            "source_index": source_index,
            "gt": complete,
        }

    def audit(self, *, read_examples=False):
        views = range(8) if self.split == "train" else range(1)
        for record in self.records:
            cloud_path(self.complete_stem(record))
            for view in views:
                cloud_path(self.partial_stem(record, view))
        examples = []
        if read_examples:
            checked = set()
            for index, record in enumerate(self.records):
                if record.taxonomy in checked:
                    continue
                item = self[index]
                examples.append({
                    "key": item["key"],
                    "view": item["view"],
                    "valid_input_count": int(item["valid_mask"].sum()),
                    "input_points": len(item["partial"]),
                    "gt_points": len(item["gt"]),
                })
                checked.add(record.taxonomy)
        return {
            "objects": len(self),
            "partial_files": len(self) * len(views),
            "complete_files": len(self),
            "decoded_examples": examples,
        }
