"""Create 16K geometric PCN ensembles from two priors of the same partial observation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.spatial import cKDTree

from .adapter import (
    CATEGORIES, COMPLETE_POINTS, OVERLAP_SHA256, PRODUCER, SPLIT_SHA256, appearances, array_sha256, atomic_json,
    bind_cache, get_prediction, load_complete, load_partial, official_splits, put_prediction, read_json,
    read_tokens, sha256_file, write_csv,
)
from .evaluate import object_metrics, summarize


MODES = {
    "nearest-hyper": {"kind": "nearest", "anchor": "first", "radius": 0.025, "gain": 0.5},
    "nearest-symm": {"kind": "nearest", "anchor": "second", "radius": 0.025, "gain": 0.5},
    "plane-hyper": {"kind": "plane", "anchor": "first", "radius": 0.025, "gain": 0.65, "neighbors": 10},
    "plane-symm": {"kind": "plane", "anchor": "second", "radius": 0.025, "gain": 0.65, "neighbors": 10},
    "union-voxel": {"kind": "union", "voxel": 0.0075, "voxel_factor": 0.8, "projection_gain": 0.0},
    "consensus-voxel": {"kind": "union", "voxel": 0.0075, "voxel_factor": 0.8, "projection_gain": 0.5},
    "union-plane": {"kind": "union", "voxel": 0.0075, "voxel_factor": 0.8, "projection_gain": 0.0, "plane_gain": 0.65},
}


def observation_weights(partial_tree, anchor, support):
    anchor_distance = partial_tree.query(anchor, workers=1)[0]
    support_distance = partial_tree.query(support, workers=1)[0]
    near = 0.015
    anchor_weight = np.exp(-np.square(anchor_distance / near))
    support_weight = np.exp(-np.square(support_distance / near))
    # Reliability matters near what was observed, and becomes neutral on the missing surface.
    return 1.0 + 0.5 * (support_weight - anchor_weight)


def corresponding(anchor, other, other_tree, partial_tree, radius, gain):
    distance, index = other_tree.query(anchor, workers=1)
    other_point = other[index]
    confidence = observation_weights(partial_tree, anchor, other_point)
    weight = gain * np.exp(-np.square(distance / radius)) * confidence
    return np.asarray(anchor + weight[:, None] * (other_point - anchor), dtype="<f4")


def plane_projection(anchor, other, other_tree, partial_tree, radius, gain, neighbors):
    distances, indices = other_tree.query(anchor, k=neighbors, workers=1)
    patch = np.asarray(other[indices], dtype=np.float64)
    mean = patch.mean(axis=1)
    centered = patch - mean[:, None, :]
    covariance = centered.transpose(0, 2, 1) @ centered / neighbors
    eigenvalues, vectors = np.linalg.eigh(covariance)
    normals = vectors[..., 0]
    delta = ((mean - anchor) * normals).sum(axis=1)
    # Ignore unstructured/near-collinear patches and never drag the anchor to a distant surface.
    visible_plane = np.clip(1.0 - eigenvalues[:, 0] / np.maximum(eigenvalues[:, 1], 1e-12), 0.0, 1.0)
    tangential_support = np.clip(eigenvalues[:, 1] / np.maximum(0.2 * eigenvalues[:, 2], 1e-12), 0.0, 1.0)
    movement = np.clip(delta, -0.012, 0.012)
    reliability = observation_weights(partial_tree, anchor, other[indices[:, 0]])
    weight = gain * visible_plane * tangential_support * np.exp(-np.square(distances[:, 0] / radius)) * reliability
    return np.asarray(anchor + (weight * movement)[:, None] * normals, dtype="<f4")


def voxel_union(first, second, voxel, voxel_factor, seed):
    points = np.concatenate((first, second))
    # A shared origin in original coordinates gives the two priors equal treatment.
    for _ in range(14):
        bins = np.floor(points / voxel).astype(np.int64)
        _, membership, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
        if len(counts) >= COMPLETE_POINTS:
            break
        voxel *= voxel_factor
    else:
        # Legitimate degenerate point sets can hold fewer than 16K distinct positions.
        return first.copy()
    centers = np.column_stack([np.bincount(membership, weights=column) / counts for column in points.T])
    random = np.random.default_rng(seed)
    indices = np.sort(random.choice(len(centers), COMPLETE_POINTS, replace=False))
    return np.asarray(centers[indices], dtype="<f4")


def predict(mode, sample, first, second, partial):
    recipe = MODES[mode]
    first_tree, second_tree, partial_tree = cKDTree(first), cKDTree(second), cKDTree(partial)
    kind = recipe["kind"]
    if kind != "union":
        if recipe["anchor"] == "first":
            anchor, other, other_tree = first, second, second_tree
        else:
            anchor, other, other_tree = second, first, first_tree
        args = (anchor, other, other_tree, partial_tree, recipe["radius"], recipe["gain"])
        if kind == "nearest":
            return corresponding(*args)
        return plane_projection(*args, recipe["neighbors"])
    if recipe["projection_gain"]:
        original_first, original_second = first, second
        first = corresponding(original_first, original_second, second_tree, partial_tree, 0.025, recipe["projection_gain"])
        second = corresponding(original_second, original_first, first_tree, partial_tree, 0.025, recipe["projection_gain"])
    if recipe.get("plane_gain"):
        original_first, original_second = first, second
        first = plane_projection(original_first, original_second, second_tree, partial_tree, 0.025, recipe["plane_gain"], 10)
        second = plane_projection(original_second, original_first, first_tree, partial_tree, 0.025, recipe["plane_gain"], 10)
    seed = int.from_bytes(hashlib.blake2b(f"pcn-fusion-v1/{sample.token}".encode(), digest_size=8).digest(), "little")
    return voxel_union(first, second, recipe["voxel"], recipe["voxel_factor"], seed)


def pilot_samples(samples, excluded, count_per_class):
    groups = {taxonomy: [] for taxonomy in CATEGORIES}
    for sample in samples:
        if sample.key not in excluded:
            groups[sample.taxonomy].append(sample)
    for group in groups.values():
        group.sort(key=lambda sample: hashlib.sha256(f"geometric-pilot-v1/{sample.token}".encode()).digest())
    return [sample for group in groups.values() for sample in group[:count_per_class]]


def read_parent_rows(path):
    if path is None:
        return {}
    table = path / "per_object.csv"
    receipt = read_json(path / "evaluation.json")
    if sha256_file(table) != receipt["per_object_sha256"]:
        raise ValueError(f"Changed score table at {path}")
    with table.open(newline="", encoding="utf-8") as stream:
        return {row["token"]: row for row in csv.DictReader(stream)}


def consume(args):
    splits = official_splits(args.split_file, args.overlap_evidence)
    samples = appearances(splits, args.split)
    if args.tokens:
        chosen = read_tokens(args.tokens, args.split)
        if not set(chosen).issubset(samples):
            raise ValueError("Tokens requested outside the current split")
        samples = chosen
    if args.pilot:
        if args.split != "val" or args.tokens:
            raise ValueError("The deterministic geometry pilot is a validation-only operation")
        samples = pilot_samples(samples, splits.overlap_keys["val"], args.pilot)
    parents = [cache / PRODUCER for cache in (args.first, args.second)]
    for parent in parents:
        profile = read_json(parent)
        if profile.get("split_sha256") != SPLIT_SHA256 or profile.get("overlap_sha256") != OVERLAP_SHA256:
            raise ValueError(f"Prior cache lineage does not match canonical PCN: {parent}")
    if any(not sample.cache_path(cache).is_file() for sample in samples for cache in (args.first, args.second)):
        raise ValueError("At least one parent prior is missing a requested appearance")
    parent_rows = tuple(read_parent_rows(path) for path in (args.first_val_metrics, args.second_val_metrics))
    raw_inputs = {}
    if args.raw_audit is not None:
        with args.raw_audit.open(newline="", encoding="utf-8") as stream:
            raw_inputs = {row["token"]: row["partial_xyz_sha256"] for row in csv.DictReader(stream)}
        if not {sample.token for sample in samples}.issubset(raw_inputs):
            raise ValueError("Raw input fingerprint receipt is missing requested tokens")
    caches = {mode: args.output / mode for mode in args.mode}
    for mode, cache in caches.items():
        bind_cache(cache, {
            "id": f"geometry-{mode}", "source_sha256": sha256_file(Path(__file__)),
            "parent_producer_sha256": [sha256_file(path) for path in parents],
            "recipe": MODES[mode], "data_root": str(args.data_root.resolve()),
            "runtime": {"numpy": np.__version__, "scipy": scipy.__version__},
            "same_partial_token": True, "inference_uses_no_gt": True,
        })

    def process(sample):
        partial = load_partial(args.data_root, sample)
        first, second = (get_prediction(cache, sample) for cache in (args.first, args.second))
        fingerprint = array_sha256(partial)
        if raw_inputs and raw_inputs[sample.token] != fingerprint:
            raise ValueError(f"Changed raw input cloud {sample.token}")
        for prediction, rows in zip((first, second), parent_rows):
            if rows:
                row = rows[sample.token]
                if row["raw_partial_xyz_sha256"] != fingerprint or row["prediction_xyz_sha256"] != array_sha256(prediction):
                    raise ValueError(f"Parent validation provenance differs for {sample.token}")
        scored = {}
        if args.pilot:
            target = load_complete(args.data_root, sample)
            scored = {"hyper": object_metrics(first, target, partial), "symm": object_metrics(second, target, partial)}
        for mode, cache in caches.items():
            if sample.cache_path(cache).exists():
                pred = get_prediction(cache, sample)
            else:
                pred = predict(mode, sample, first, second, partial)
                try:
                    put_prediction(cache, sample, pred)
                except FileExistsError:
                    if not np.array_equal(pred.view(np.uint32), get_prediction(cache, sample).view(np.uint32)):
                        raise ValueError(f"Concurrent geometry producers disagree for {sample.token}") from None
            if args.pilot:
                scored[mode] = object_metrics(pred, target, partial)
        return scored

    scored = {method: [] for method in ("hyper", "symm", *args.mode)}
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for offset in range(0, len(samples), args.workers * 4):
            chunk = samples[offset:offset + args.workers * 4]
            for sample, metrics in zip(chunk, pool.map(process, chunk)):
                for mode, values in metrics.items():
                    scored[mode].append({"token": sample.token, "taxonomy_id": sample.taxonomy, **values})
            if args.pilot or (offset // (args.workers * 4)) % 8 == 0 or offset + len(chunk) == len(samples):
                print(f"Geometry {args.split}: {offset + len(chunk)}/{len(samples)} ({time.monotonic() - start:.1f}s)", flush=True)
    if args.pilot:
        receipts = {}
        for method, rows in scored.items():
            table = args.output / f"pilot-{method}.csv"
            write_csv(table, rows, tuple(rows[0]))
            summary, categories = summarize(rows)
            receipts[method] = {"summary": summary, "categories": categories, "per_object_sha256": sha256_file(table)}
        result = {
            "subset": "strict validation only, equal class counts chosen by fixed token hash",
            "samples_per_class": args.pilot,
            "methods": receipts,
        }
        atomic_json(args.output / "pilot.json", result)
        print(json.dumps({method: row["summary"]["category_macro"] for method, row in receipts.items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--mode", action="append", choices=tuple(MODES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-val-metrics", type=Path)
    parser.add_argument("--second-val-metrics", type=Path)
    parser.add_argument("--raw-audit", type=Path)
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if len(set(args.mode)) != len(args.mode) or not 1 <= args.workers <= 32 or (args.pilot is not None and not 1 <= args.pilot <= 95):
        parser.error("Expected distinct modes, 1–32 CPU workers and 1–95 pilot objects per class")
    consume(args)


if __name__ == "__main__":
    main()
