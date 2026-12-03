"""Build a positive-only dense-supervision roster from the published ONET train lists."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from .adapter import (
    CATEGORIES, OVERLAP_SHA256, SPLIT_SHA256, Sample, appearances, atomic_json,
    official_splits, read_json, sha256_file, write_csv,
)


SOURCE = "Occupancy Networks dataset_small_v1.1, ShapeNet-v1 Choy split"
ARCHIVE = "https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip"
SOURCE_ETAG = '"476ee1e24d2f8c7d1fdfb9fe621d382f-8753"'
METADATA_SHA256 = "5f6aec8014217d607ba7df5a5bf8cf75967079004e4264fd3afcb3bc9d251eea"
COLUMNS = ("source", "external_cad_id", "local_token")


def published_rosters(directory, metadata_path):
    if sha256_file(metadata_path) != METADATA_SHA256:
        raise ValueError("Unexpected Occupancy Networks ID audit")
    metadata = read_json(metadata_path)
    if (
        metadata["archive"] != ARCHIVE or metadata["archive_etag"] != SOURCE_ETAG
        or metadata["pcn_index_sha256"] != SPLIT_SHA256
    ):
        raise ValueError("Unexpected source archive or PCN index")
    groups = {}
    for taxonomy in CATEGORIES:
        path = directory / f"{taxonomy}.lst"
        reference = metadata["by_taxonomy"][taxonomy]
        if sha256_file(path) != reference["train_list_sha256"]:
            raise ValueError(f"Changed published train list for {taxonomy}")
        identifiers = path.read_text(encoding="utf-8").split()
        if (
            len(set(identifiers)) != reference["onet_train_objects"]
            or len(identifiers) != len(set(identifiers))
            or any(re.fullmatch(r"[0-9a-f]{8,32}", identifier) is None for identifier in identifiers)
        ):
            raise ValueError(f"Invalid published train IDs for {taxonomy}")
        groups[taxonomy] = set(identifiers)
    return groups, metadata


def export_whitelist(split_file, overlap_evidence, directory, metadata_path, output):
    splits = official_splits(split_file, overlap_evidence)
    rosters, metadata = published_rosters(directory, metadata_path)
    heldout_identifiers = {
        record.model for split in ("val", "test") for record in splits.records[split]
    }
    official = appearances(splits, "train", train_strict=False)
    clean_order = appearances(splits, "train")
    clean = set(clean_order)
    counts = {
        taxonomy: {"published_train_ids": len(rosters[taxonomy]), "official_train_intersection": 0,
                   "known_complete_overlap_excluded": 0, "heldout_id_excluded_after_known_overlap": 0,
                   "approved_training_objects": 0}
        for taxonomy in CATEGORIES
    }
    approved = {}
    for sample in official:
        if sample.model not in rosters[sample.taxonomy]:
            continue
        row = counts[sample.taxonomy]
        row["official_train_intersection"] += 1
        if sample not in clean:
            row["known_complete_overlap_excluded"] += 1
        elif sample.model in heldout_identifiers:
            row["heldout_id_excluded_after_known_overlap"] += 1
        else:
            row["approved_training_objects"] += 1
            approved[sample] = {"source": SOURCE, "external_cad_id": sample.key, "local_token": sample.token}
    groups = {taxonomy: [] for taxonomy in CATEGORIES}
    ordered = []
    for sample in clean_order:
        if sample in approved:
            groups[sample.taxonomy].append(approved[sample])
            ordered.append(approved[sample])
    for taxonomy, row in counts.items():
        if row["official_train_intersection"] != metadata["by_taxonomy"][taxonomy]["pcn_split_overlap"]["train"]:
            raise ValueError(f"PCN train intersection changed for {taxonomy}")
        if len(groups[taxonomy]) < 16:
            raise ValueError(f"Too few approved observations for the fixed pilot in {taxonomy}")
    pilot = [group[index] for index in range(16) for group in groups.values()]
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, rows in (("whitelist.csv", ordered), ("pilot8.csv", pilot[:8]), ("pilot128.csv", pilot)):
        file = output / name
        write_csv(file, rows, COLUMNS)
        results[name] = {
            "objects": len(rows), "sha256": sha256_file(file),
            "by_taxonomy": dict(Counter(Sample.parse(row["local_token"]).taxonomy for row in rows)),
        }
    result = {
        "schema": 1,
        "purpose": "Only approved PCN train view00 shapes may be read for additional dense supervision.",
        "source": SOURCE, "archive": ARCHIVE, "source_etag": SOURCE_ETAG,
        "source_metadata_sha256": METADATA_SHA256,
        "pcn_manifest_sha256": SPLIT_SHA256, "pcn_overlap_sha256": OVERLAP_SHA256,
        "by_taxonomy": counts,
        "totals": {key: sum(row[key] for row in counts.values()) for key in next(iter(counts.values()))},
        "files": results,
    }
    atomic_json(output / "audit.json", result, exclusive=True)
    return result


def read_key(record):
    source, cad, token = (record[field] for field in COLUMNS)
    sample = Sample.parse(token)
    if source != SOURCE or sample.split != "train" or sample.view != 0 or sample.key != cad:
        raise ValueError("Unexpected dense-supervision source, CAD ID, or PCN training token")
    return source, cad, token


def audit_reads(whitelist, read_log, *, require_all=False):
    with whitelist.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Unexpected positive-roster schema")
        allowed_rows = [read_key(row) for row in reader]
    allowed = set(allowed_rows)
    if not allowed or len(allowed) != len(allowed_rows):
        raise ValueError("Expected a nonempty, unique positive roster")
    used, count = set(), 0
    with read_log.open(encoding="utf-8") as stream:
        for count, line in enumerate(stream, 1):
            key = read_key(json.loads(line))
            if key not in allowed:
                raise ValueError(f"Read event {count} is outside the positive roster")
            used.add(key)
    if not used or (require_all and used != allowed):
        raise ValueError("The read log does not cover the requested training objects")
    return {
        "events": count, "distinct_objects": len(used), "whitelist_objects": len(allowed),
        "whitelist_sha256": sha256_file(whitelist), "read_log_sha256": sha256_file(read_log),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    make = operations.add_parser("whitelist")
    for flag in ("split-file", "overlap-evidence", "train-lists", "source-metadata", "output"):
        make.add_argument(f"--{flag}", type=Path, required=True)
    verify = operations.add_parser("audit-reads")
    verify.add_argument("--whitelist", type=Path, required=True)
    verify.add_argument("--read-log", type=Path, required=True)
    verify.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    if args.operation == "whitelist":
        result = export_whitelist(args.split_file, args.overlap_evidence,
                                  args.train_lists, args.source_metadata, args.output)
    else:
        result = audit_reads(args.whitelist, args.read_log, require_all=args.require_all)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
