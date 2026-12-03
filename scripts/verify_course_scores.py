"""Recompute the course report's short-flow scores from retained per-object rows."""

import argparse
from collections import defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from statistics import fmean


PRIMARY = ("cd_l1_x1000", "f_at_0_01_percent")
MEASURES = (*PRIMARY, "input_fidelity_x1000", "far_recall_at_0_01")
EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, label):
    if not isclose(actual, float(expected), rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"{label}: found {actual:.12g}, expected {expected}")


def means_by_class(rows, measures):
    groups = defaultdict(list)
    for row in rows:
        groups[row["taxonomy_id"]].append(row)
    if len(groups) != 8:
        raise ValueError(f"Expected eight categories, found {len(groups)}")
    return {
        category: {metric: fmean(float(row[metric]) for row in members if row[metric] not in (None, ""))
                   for metric in measures}
        for category, members in groups.items()
    }


def macro(categories, metric):
    return fmean(row[metric] for row in categories.values())


def verify(evidence):
    summaries = {(row["scope"], row["role"]): row for row in read_rows(evidence / "test-summary.csv")
                 if row["track"] == "short-s17"}
    paired = json.loads((evidence / "test-short-s17-paired.json").read_text(encoding="utf-8"))
    objects = defaultdict(dict)
    for row in read_rows(evidence / "test-short-s17-per-object.csv"):
        role, token = row["role"], row["token"]
        if token in objects[role]:
            raise ValueError(f"Duplicate object for {role}: {token}")
        if row["strict_eligible"] not in ("True", "False"):
            raise ValueError(f"Malformed strict membership for {token}")
        p, r = (float(row[key]) for key in ("precision_at_0_01", "recall_at_0_01"))
        f = 200 * p * r / (p + r) if p + r else 0
        close(f, row[PRIMARY[1]], f"F-score {role}/{token}")
        cd = (float(row["cd_pred_to_gt_x1000"]) + float(row["cd_gt_to_pred_x1000"])) / 2
        close(cd, row[PRIMARY[0]], f"Chamfer reduction {role}/{token}")
        objects[role][token] = row

    baseline = objects["Qstar"]
    for role, rows in objects.items():
        if rows.keys() != baseline.keys():
            raise ValueError(f"Object membership differs for {role}")
        for key, original in baseline.items():
            if rows[key]["strict_eligible"] != original["strict_eligible"]:
                raise ValueError(f"Strict membership differs for {role}/{key}")
            if role.endswith("-off"):
                for metric in MEASURES:
                    if rows[key][metric] != original[metric]:
                        raise ValueError(f"Zero-velocity score differs for {role}/{key}")

    for scope, expected_count in (("official", 1200), ("strict", 1189)):
        tokens = [key for key, row in baseline.items() if scope == "official" or row["strict_eligible"] == "True"]
        if len(tokens) != expected_count:
            raise ValueError(f"Invalid {scope} object count: {len(tokens)}")
        for role, rows in objects.items():
            categories = means_by_class((rows[key] for key in tokens), MEASURES)
            for metric in MEASURES:
                close(macro(categories, metric), summaries[scope, role][metric], f"{scope}/{role}/{metric}")
        for comparison, other in (("B_minus_Qstar", "Qstar"), ("B_minus_A", "A")):
            differences = [{"taxonomy_id": baseline[key]["taxonomy_id"],
                            **{metric: float(objects["B"][key][metric]) - float(objects[other][key][metric])
                               for metric in PRIMARY}} for key in tokens]
            class_deltas = means_by_class(differences, PRIMARY)
            record = paired[comparison][scope]
            for metric in PRIMARY:
                close(macro(class_deltas, metric), record["category_macro_delta"]["mean_across_seeds"][metric],
                      f"{scope}/{comparison}/{metric}")
                for category, delta in class_deltas.items():
                    close(delta[metric], record["by_taxonomy_delta"][category]["mean_across_seeds"][metric],
                          f"{scope}/{comparison}/{category}/{metric}")
        score = summaries[scope, "B"]
        print(f"{scope} {expected_count}: B17 CD-L1 × 1000 = {float(score[PRIMARY[0]]):.6f}, "
              f"F@0.01 = {float(score[PRIMARY[1]]):.5f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    verify(parser.parse_args().evidence)


if __name__ == "__main__":
    main()
