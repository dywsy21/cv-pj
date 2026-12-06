"""Read only official PCN records with frozen predictions for a matching view."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from pcn_experiment.data import COMPLETE_POINTS, cloud_path, read_cloud, sample_partial


SPLIT_SEED = {"train": 1, "val": 2, "test": 3}


def train_overlap(evidence):
    return {item["train_key"] for item in json.loads(Path(evidence).read_text())["matches"]}


def example_rng(key, split, seed, epoch=0):
    object_seed = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
    return np.random.default_rng(np.random.SeedSequence([seed, SPLIT_SEED[split], epoch, object_seed]))


def read_prior(path):
    points = np.load(path, allow_pickle=False)
    if (points.dtype != np.float32 or points.shape != (COMPLETE_POINTS, 3)
            or not points.flags.c_contiguous or not np.isfinite(points).all()):
        raise ValueError(f"Expected finite contiguous float32 [16384, 3] at {path}")
    return points


def _cached_views(cache, split):
    result = {}
    for path in (cache / split).glob("*/*/*.npy"):
        if not re.fullmatch(r"0[0-7]", path.stem):
            continue
        key = f"{path.parent.parent.name}/{path.parent.name}"
        result.setdefault(key, set()).add(int(path.stem))
    return result


class PCNPriors(Dataset):
    def __init__(self, root, splits, split, caches, sampling_seed, *, train_excluded=(),
                 limit=None, require_full=False, reflect=False, tokens_file=None, cross_view=False, view_schedule="random"):
        self.root = root
        self.split = split
        self.caches = tuple(Path(cache).resolve() for cache in caches)
        self.sampling_seed = sampling_seed
        self.reflect = reflect and split == "train"
        if cross_view and split != "train":
            raise ValueError("Alternate captures are only available for training supervision")
        self.cross_view = cross_view
        if view_schedule not in ("random", "cycle") or (split != "train" and view_schedule != "random"):
            raise ValueError("View cycling is only defined for training")
        self.view_schedule = view_schedule
        self.epoch = 0
        by_cache = [_cached_views(cache, split) for cache in self.caches]

        eligible = [item for item in splits.records[split] if item.key not in train_excluded]
        token_filter = {}
        if tokens_file is not None:
            allowed = {item.key for item in eligible}
            for token in Path(tokens_file).read_text().splitlines():
                supplied = token.split("/")
                if len(supplied) != 4 or supplied[0] != split or not re.fullmatch(r"0[0-7]", supplied[-1]):
                    raise ValueError(f"Invalid {split} token {token!r}")
                key = "/".join(supplied[1:3])
                view = int(supplied[3])
                if key not in allowed or (split != "train" and view != 0):
                    raise ValueError(f"Token is outside the eligible {split} set: {token!r}")
                views = token_filter.setdefault(key, set())
                if view in views:
                    raise ValueError(f"Repeated token: {token!r}")
                views.add(view)
            if not token_filter:
                raise ValueError(f"No {split} tokens in {tokens_file}")
        groups = []
        by_category = {}
        for item in eligible:
            views = set(range(8)) if split == "train" else {0}
            for cached in by_cache:
                views &= cached.get(item.key, set())
            if tokens_file is not None:
                expected_views = token_filter.get(item.key, set())
                if expected_views - views:
                    raise ValueError(f"Requested cache is incomplete for {split}/{item.key}")
                views &= expected_views
            if views:
                group = item, tuple(sorted(views))
                groups.append(group)
                by_category.setdefault(item.taxonomy, []).append(group)

        # Balanced limits keep pilot validation comparable with scarce complete cache blocks.
        if limit is not None and limit < len(groups):
            groups = [items[row] for row in range(max(map(len, by_category.values())))
                      for items in by_category.values() if row < len(items)][:limit]
        if not groups:
            raise ValueError(f"No official {split} records found with all requested priors")
        if require_full and len(groups) != len(eligible):
            raise ValueError(f"Expected all {len(eligible)} eligible {split} objects, found {len(groups)}")
        self.groups = groups
        self.tokens = tuple(f"{split}/{item.key}/{view:02d}" for item, views in groups for view in views)
        self.token_sha256 = hashlib.sha256("\n".join(self.tokens).encode()).hexdigest()

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, row):
        # The sampler can carry the epoch in the index so persistent workers
        # always see the right RNG stream.
        if isinstance(row, tuple):
            epoch, row = row
        else:
            epoch = self.epoch
        item, views = self.groups[row]
        rng = example_rng(item.key, self.split, self.sampling_seed, epoch)
        view = 0
        if self.split == "train":
            if self.view_schedule == "cycle":
                phase = example_rng(item.key, self.split, self.sampling_seed).integers(len(views))
                view = views[(int(phase) + epoch) % len(views)]
            else:
                view = views[int(rng.integers(len(views)))]
        reflection = np.ones(3, dtype=np.float32)
        if self.reflect:
            reflection[[0, 2]] = 1 - 2 * rng.integers(2, size=2)
        token = f"{self.split}/{item.key}/{view:02d}"
        partial_stem = self.root / self.split / "partial" / item.key / f"{view:02d}"
        gt_stem = self.root / self.split / "complete" / item.key
        partial, valid, _ = sample_partial(read_cloud(cloud_path(partial_stem)), rng)
        gt = read_cloud(cloud_path(gt_stem))
        if gt.shape != (COMPLETE_POINTS, 3):
            raise ValueError(f"Expected 16384 GT points for {token}, found {len(gt)}")
        priors = [read_prior(cache / f"{token}.npy") for cache in self.caches]
        if self.reflect:
            partial = partial * reflection
            gt = gt * reflection
            priors = [points * reflection for points in priors]
        example = {"key": item.key, "taxonomy": item.taxonomy, "model": item.model,
                   "token": token, "view": view, "partial": partial, "valid_mask": valid, "gt": gt,
                   "priors": priors}
        if self.cross_view:
            # Select from the original seven alternate train captures. They
            # supervise visibility coverage and never enter the field context.
            other_view = (view + int(rng.integers(1, 8))) % 8
            alternate_stem = partial_stem.with_name(f"{other_view:02d}")
            alternate, alternate_valid, _ = sample_partial(read_cloud(cloud_path(alternate_stem)), rng)
            example["alternate"] = alternate * reflection if self.reflect else alternate
            example["alternate_valid"] = alternate_valid
        return example


class ShuffledEpoch(Sampler):
    def __init__(self, count, seed):
        self.count = count
        self.seed = seed
        self.epoch = 0
        self.skip = 0

    def __len__(self):
        return self.count - self.skip

    def __iter__(self):
        generator = torch.Generator().manual_seed((self.seed + self.epoch * 2_654_435_761) % (1 << 63))
        order = torch.randperm(self.count, generator=generator).tolist()
        yield from ((self.epoch, index) for index in order[self.skip:])


def batch_to_device(batch, device, provider=None):
    partial, valid, gt = (batch[name].to(device, non_blocking=True) for name in ("partial", "valid_mask", "gt"))
    if provider is not None:
        if batch["priors"]:
            raise ValueError("A prior provider and a prior cache cannot both set the starting cloud")
        priors = (provider(partial, valid),)
    else:
        priors = tuple(item.to(device, non_blocking=True) for item in batch["priors"])
    return partial, valid, gt, priors[0], priors[1:]
