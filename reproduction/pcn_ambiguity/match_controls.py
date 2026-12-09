"""Match each selected low-score object to a non-tail PCN test object of the same category."""

import argparse
import csv
from collections import defaultdict
import hashlib
from pathlib import Path


def matched_controls(rows):
    low = defaultdict(list)
    pool = defaultdict(list)
    for row in rows:
        group = low if int(row["hyper_low"]) or int(row["simba_low"]) else pool
        group[row["taxonomy_id"]].append(row)
    matches = []
    for taxonomy, cases in sorted(low.items()):
        candidates = sorted(pool[taxonomy], key=lambda row: hashlib.sha256(
            ("pcn-nontail-control-v1/" + row["token"]).encode()
        ).digest())
        if len(candidates) < len(cases):
            raise ValueError(f"Insufficient non-tail objects in {taxonomy}")
        for case, control in zip(sorted(cases, key=lambda row: row["token"]), candidates):
            matches.append({**control, "matched_low_token": case["token"]})
    return matches


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test_scores", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.test_scores.open(newline="") as source:
        matches = matched_controls(list(csv.DictReader(source)))
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(matches[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(matches)
