"""Assign and audit one actual extra PCN training view per clean object."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
import hashlib
from pathlib import Path

from pcn_frontier.adapter import (
    CATEGORIES, appearances, array_sha256, atomic_json, atomic_text, get_prediction,
    official_splits, read_json, read_tokens, sha256_file, write_csv,
)
from pcn_frontier.inputs import INPUT_FIELDS, collect_inputs


MILESTONES = (1024, 5120, 10240, 20480, 28960)
ORDER_SEED = 20261126
SAMPLING_SEED = 17


def save_text(path, value):
    if path.exists():
        if path.read_text(encoding="utf-8") != value:
            raise ValueError(f"Frozen roster changed: {path}")
        return
    atomic_text(path, value)


def save_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen receipt changed: {path}")
        return
    atomic_json(path, value, exclusive=True)


def alternate_views(base):
    groups = {taxonomy: [] for taxonomy in CATEGORIES}
    for item in base:
        groups[item.taxonomy].append(item)
    assigned = {}
    for items in groups.values():
        items.sort(key=lambda item: hashlib.sha256(
            f"pcn-alternate-view-v1/{ORDER_SEED}/{item.key}".encode()
        ).digest())
        for index, item in enumerate(items):
            assigned[item.key] = replace(item, view=1 + index % 7)
    return [assigned[item.key] for item in base]


def roster(path, samples):
    save_text(path, "".join(f"{sample.token}\n" for sample in samples))
    return sha256_file(path)


def raw_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != INPUT_FIELDS:
            raise ValueError(f"Invalid input audit schema: {path}")
        return list(reader)


def assign(args):
    splits = official_splits(args.split_file, args.overlap_evidence)
    base = read_tokens(args.base_roster, "train")
    if base != appearances(splits, "train") or len(base) != MILESTONES[-1]:
        raise ValueError("Expected the exact clean, ordered 28,960-object view00 roster")
    alternative = alternate_views(base)
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {
        "train-alt-view.txt": alternative,
        "combined-view00-plus-alt.txt": [*base, *alternative],
        **{f"prefix{size}.txt": alternative[:size] for size in MILESTONES},
    }
    by_taxonomy = {taxonomy: Counter(sample.view for sample in alternative if sample.taxonomy == taxonomy)
                   for taxonomy in CATEGORIES}
    if any(set(counts) != set(range(1, 8)) or max(counts.values()) - min(counts.values()) > 1
           for counts in by_taxonomy.values()):
        raise ValueError("An extra training view is missing or imbalanced")
    manifest = {
        "schema": 1, "split": "clean train", "objects": len(base), "combined_appearances": len(base) * 2,
        "order": "Per-class SHA-256 ordering assigns view 1 + index modulo 7. Output follows canonical view00 object order.",
        "assignment_seed": ORDER_SEED, "canonical_cpu_sampling_seed": SAMPLING_SEED,
        "base_roster_sha256": sha256_file(args.base_roster), "pcn_split_sha256": splits.sha256,
        "pcn_overlap_sha256": splits.overlap_evidence_sha256, "source_sha256": sha256_file(__file__),
        "counts_by_taxonomy_and_view": {tax: {str(v): n for v, n in c.items()} for tax, c in by_taxonomy.items()},
        "counts_by_view": {str(v): n for v, n in Counter(sample.view for sample in alternative).items()},
        "files": {filename: {"appearances": len(samples), "sha256": roster(args.output / filename, samples)}
                  for filename, samples in outputs.items()},
    }
    save_json(args.output / "manifest.json", manifest)
    print(f"Frozen {len(alternative)} alternate view assignments in {args.output}", flush=True)


def audit(args):
    root = args.output
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    alt_path = root / "train-alt-view.txt"
    samples = read_tokens(alt_path, "train")
    if len(samples) != MILESTONES[-1] or set(sample.view for sample in samples) != set(range(1, 8)):
        raise ValueError("Expected the fixed alternate training roster")
    if sha256_file(alt_path) != manifest["files"][alt_path.name]["sha256"]:
        raise ValueError("Alternate roster changed after assignment")
    original = {row["token"]: row for row in raw_rows(args.base_raw)}
    stages = root / "raw-shards"
    stages.mkdir(exist_ok=True)
    rows = []
    previous = 0
    sampling_digest, parent_digest = hashlib.sha256(), hashlib.sha256()
    for size in MILESTONES:
        chunk = samples[previous:size]
        shard = stages / f"{previous:05d}-{size:05d}.raw.csv"
        if shard.exists() and shard.with_suffix(".json").exists():
            receipt = read_json(shard.with_suffix(".json"))
            if sha256_file(shard) != receipt["inputs_sha256"]:
                raise ValueError(f"Changed raw fingerprint shard: {shard}")
        else:
            collect_inputs(args.data_root, chunk, shard, args.workers, SAMPLING_SEED)
        entries = raw_rows(shard)
        for sample, row in zip(chunk, entries, strict=True):
            if row["token"] != sample.token or original[replace(sample, view=0).token]["complete_file_sha256"] != row["complete_file_sha256"]:
                raise ValueError(f"Raw/GT identity mismatch: {sample.token}")
            sampling_digest.update(sample.token.encode() + b"\0")
            for name in ("sampled_xyz_sha256", "source_indices_sha256", "valid_mask_sha256"):
                sampling_digest.update(bytes.fromhex(row[name]))
            parent_digest.update(sample.token.encode() + b"\0")
            parent_digest.update(bytes.fromhex(array_sha256(get_prediction(args.hyper_cache, sample))))
        rows.extend(entries)
        table = root / f"prefix{size}.raw.csv"
        marker = root / f"prefix{size}.ready.json"
        if marker.exists():
            if sha256_file(table) != read_json(marker)["raw_csv_sha256"]:
                raise ValueError(f"Published prefix changed: {table}")
        else:
            write_csv(table, rows, INPUT_FIELDS)
        roster_path = root / f"prefix{size}.txt"
        if sha256_file(roster_path) != manifest["files"][roster_path.name]["sha256"]:
            raise ValueError(f"Published prefix roster changed: {roster_path}")
        state = {
            "schema": 1, "scope": "Actual PCN clean training view 01–07 only",
            "objects": size, "manifest_sha256": sha256_file(manifest_path),
            "roster_sha256": sha256_file(roster_path), "raw_csv_sha256": sha256_file(table),
            "complete_sha_matches_view00": size, "canonical_sampling_seed": SAMPLING_SEED,
            "order_bound_sampling_fingerprint_sha256": sampling_digest.hexdigest(),
            "hyper_original_cache": str(args.hyper_cache),
            "hyper_producer_sha256": sha256_file(args.hyper_cache / "producer.json"),
            "hyper_xyz_aggregate_sha256": parent_digest.hexdigest(),
            "per_model_sampling": "Each native cache producer binds its own later sampling recipe and receipts separately.",
        }
        save_json(marker, state)
        previous = size
        print(f"Verified raw and original Hyper for {size} extra training objects: {sha256_file(marker)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    assignment = actions.add_parser("assign")
    for name in ("split-file", "overlap-evidence", "base-roster", "output"):
        assignment.add_argument(f"--{name}", type=Path, required=True)
    fingerprint = actions.add_parser("audit")
    for name in ("data-root", "base-raw", "hyper-cache", "output"):
        fingerprint.add_argument(f"--{name}", type=Path, required=True)
    fingerprint.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    (assign if args.action == "assign" else audit)(args)


if __name__ == "__main__":
    main()
