"""Fingerprint canonical PCN partial and complete clouds, plus archived CPU sampling."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

from .adapter import (
    SEEDS, appearances, array_sha256, atomic_json, load_partial, official_splits, read_tokens, record_sample,
    sample_legacy, sha256_file, write_csv,
)


INPUT_FIELDS = (
    "token", "partial_file_sha256", "partial_xyz_sha256", "partial_points", "complete_file_sha256",
    "legacy_cpu_seed", "sampled_xyz_sha256", "source_indices_sha256", "valid_mask_sha256",
)


def collect_inputs(data_root, samples, table, workers, seed):
    digest = hashlib.sha256()

    def read(sample):
        raw = load_partial(data_root, sample)
        points, valid, indices = sample_legacy(raw, sample, seed)
        row = {
            "token": sample.token,
            "partial_file_sha256": sha256_file(sample.partial_path(data_root)),
            "partial_xyz_sha256": array_sha256(raw.astype("<f4", copy=False)),
            "partial_points": len(raw),
            "complete_file_sha256": sha256_file(sample.complete_path(data_root)),
            "legacy_cpu_seed": seed,
            "sampled_xyz_sha256": array_sha256(points.astype("<f4", copy=False)),
            "source_indices_sha256": array_sha256(indices.astype("<i8", copy=False)),
            "valid_mask_sha256": array_sha256(valid),
        }
        return row, points, valid, indices

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(samples), workers * 4):
            chunk = samples[start:start + workers * 4]
            for sample, (row, points, valid, indices) in zip(chunk, pool.map(read, chunk)):
                record_sample(digest, sample, points, valid, indices)
                rows.append(row)
    write_csv(table, rows, INPUT_FIELDS)
    receipt = {
        "objects": len({sample.key for sample in samples}),
        "appearances": len(samples),
        "splits": sorted({sample.split for sample in samples}),
        "inputs_sha256": sha256_file(table),
        "legacy_cpu_seed": seed,
        "legacy_sampled_input_sha256": digest.hexdigest(),
    }
    atomic_json(table.with_suffix(".json"), receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    splits = official_splits(args.split_file, args.overlap_evidence)
    allowable = appearances(splits, args.split, tuple(range(8)) if args.split == "train" else (0,))
    samples = read_tokens(args.tokens, args.split)
    if not set(samples).issubset(set(allowable)):
        raise ValueError("Input fingerprint requested outside the selected split")
    collect_inputs(args.data_root, samples, args.output, args.workers, args.legacy_seed)


if __name__ == "__main__":
    main()
