"""Compare Simba draws for low-F and category-matched non-tail PCN objects."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np


MEASURES = {
    "mean_pair_cd_l1_x1000": (1.0, "CD x 1000"),
    "mean_pair_f_at_0_01_percent": (1.0, "percentage points"),
    "mean_pair_over_0_02_fraction": (100.0, "percentage points"),
    "mean_pair_over_0_05_fraction": (100.0, "percentage points"),
    "mean_pair_far_over_0_02_fraction": (100.0, "percentage points"),
    "best_f_gain_vs_mean_pp": (1.0, "percentage points"),
    "draws_2_to_8_best_f_gain_vs_mean_pp": (1.0, "percentage points"),
}


def read_simba(path):
    with path.open(newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["model"] == "simba"]


def compare(evidence):
    groups = [read_simba(root / "draw-per-object.csv") for root in (evidence, evidence / "draw-control")]
    category_counts = Counter(row["taxonomy_id"] for row in groups[0])
    if category_counts != Counter(row["taxonomy_id"] for row in groups[1]) or not groups[0]:
        raise ValueError("Both groups must have identical category counts")
    if {row["token"] for row in groups[0]} & {row["token"] for row in groups[1]}:
        raise ValueError("Tail and control sets must be disjoint")

    rng = np.random.default_rng(20261209)
    estimates, bootstrap = [], []
    for rows in groups:
        averages = np.zeros((10000, len(MEASURES)))
        observations = []
        for category, count in sorted(category_counts.items()):
            values = np.array([[float(row[key]) * scale for key, (scale, _) in MEASURES.items()]
                               for row in rows if row["taxonomy_id"] == category])
            observations.append(values)
            sampled_indices = rng.integers(count, size=(len(averages), count))
            averages += values[sampled_indices].sum(axis=1) / len(rows)
        estimates.append(np.concatenate(observations).mean(axis=0))
        bootstrap.append(averages)

    intervals = np.quantile(bootstrap[0] - bootstrap[1], [0.025, 0.975], axis=0)
    output = evidence / "draw-cohort-comparison.csv"
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("metric", "difference_unit", "low", "matched_non_tail",
                         "low_minus_non_tail", "bootstrap_p025", "bootstrap_p975"))
        for j, (key, (_, unit)) in enumerate(MEASURES.items()):
            low, control = estimates[0][j], estimates[1][j]
            writer.writerow((key, unit, low, control, low - control, intervals[0, j], intervals[1, j]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    compare(cli.parse_args().evidence)
