"""Export hash-pinned, official PCN train and validation appearance lists."""

import argparse
from pathlib import Path

from .adapter import (
    ARCHIVE_SHA256, COUNTS, OVERLAP_SHA256, SPLIT_SHA256, appearances, atomic_json, atomic_text,
    official_splits, sha256_file,
)


def export(split_file, overlap_evidence, output):
    splits = official_splits(split_file, overlap_evidence)
    paths = {
        "val-view00.txt": appearances(splits, "val"),
        "train-view00.txt": appearances(splits, "train"),
        "train-views00-07.txt": appearances(splits, "train", tuple(range(8))),
    }
    paths["train-warm1024-view00.txt"] = paths["train-view00.txt"][:1024]
    lists = {}
    for name, samples in paths.items():
        path = output / name
        atomic_text(path, "".join(f"{sample.token}\n" for sample in samples))
        lists[name] = {"count": len(samples), "unique_objects": len({sample.key for sample in samples}), "sha256": sha256_file(path)}
    receipt = {
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": SPLIT_SHA256,
        "overlap_sha256": OVERLAP_SHA256,
        "strict_training_objects": 28960,
        "excluded_training_objects": 14,
        "strict_validation_objects": COUNTS["val"][1],
        "train_appearance_order_seed": 20261126,
        "lists": lists,
    }
    atomic_json(output / "appearance-lists.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--overlap-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.split_file, args.overlap_evidence, args.output)


if __name__ == "__main__":
    main()
