"""Seal a cache against its ordered train or validation appearance list."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
from pathlib import Path

from .adapter import (
    CATEGORIES, OVERLAP_SHA256, PRODUCER, SPLIT_SHA256, appearances, array_sha256, atomic_json, atomic_text,
    get_prediction, official_splits, read_json, read_tokens, sha256_file,
)


def seal(cache, samples, tokens, output, workers, *, allow_missing=False):
    if not 1 <= workers <= 32:
        raise ValueError("Use between 1 and 32 CPU workers")
    producer = cache / PRODUCER
    producer_hash = sha256_file(producer)
    profile = read_json(producer)
    if (profile.get("split_sha256"), profile.get("overlap_sha256")) != (SPLIT_SHA256, OVERLAP_SHA256):
        raise ValueError("Expected cache bound to released PCN and the overlap audit")
    ready = [sample for sample in samples if sample.cache_path(cache).is_file()]
    if not ready or (not allow_missing and len(ready) != len(samples)):
        raise ValueError(f"Expected complete cache, found {len(ready)}/{len(samples)} ready appearances")
    fingerprint = hashlib.sha256()
    lines = []

    def hash_prediction(sample):
        return array_sha256(get_prediction(cache, sample))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(ready), workers * 8):
            chunk = ready[start:start + workers * 8]
            for sample, digest in zip(chunk, pool.map(hash_prediction, chunk)):
                lines.append(f"{sample.token}\t{digest}\n")
                fingerprint.update(sample.token.encode() + b"\0" + bytes.fromhex(digest))
    if sha256_file(producer) != producer_hash:
        raise ValueError("Cache identity changed during audit")
    counts = Counter(sample.taxonomy for sample in ready)
    manifest = output.with_suffix(".tsv")
    atomic_text(manifest, "token\tprediction_xyz_sha256\n" + "".join(lines))
    result = {
        "schema": 1, "split": ready[0].split, "ready_appearances": len(ready), "required_appearances": len(samples),
        "complete": len(ready) == len(samples), "unique_objects": len({sample.key for sample in ready}),
        "objects_by_category": {CATEGORIES[taxonomy]: len({sample.key for sample in ready if sample.taxonomy == taxonomy})
                                for taxonomy in counts},
        "views_by_category": {CATEGORIES[taxonomy]: counts[taxonomy] for taxonomy in counts},
        "tokens_sha256": sha256_file(tokens), "producer_sha256": producer_hash, "producer": profile,
        "cache_xyz_digest_sha256": fingerprint.hexdigest(), "manifest_sha256": sha256_file(manifest),
    }
    atomic_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    splits = official_splits(args.split_file, args.overlap_evidence)
    canonical = set(appearances(splits, args.split, tuple(range(8)) if args.split == "train" else (0,)))
    samples = read_tokens(args.tokens, args.split)
    if not set(samples).issubset(canonical):
        raise ValueError("Expected only canonical appearances from the declared train or validation set")
    receipt = seal(args.cache, samples, args.tokens, args.output, args.workers, allow_missing=args.allow_missing)
    print(f"{receipt['ready_appearances']} of {receipt['required_appearances']} cached appearances")


if __name__ == "__main__":
    main()
