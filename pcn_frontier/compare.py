"""Validate paired PCN score tables and compute complementary-prior diagnostics."""

import argparse
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
from scipy.stats import spearmanr

from .adapter import CATEGORIES, COUNTS, OVERLAP_SHA256, SPLIT_SHA256, atomic_json, read_json, sha256_file
from .evaluate import PRIMARY, summarize


PAIR_FIELDS = ("taxonomy_id", "strict_eligible", "input_view")
RAW_FIELDS = ("raw_partial_sha256", "raw_partial_xyz_sha256", "gt_pcd_sha256")


def read_evaluation(path, *, legacy=False):
    result = read_json(path / "evaluation.json")
    split = result["split"]
    overlap = result.get("overlap_sha256", result.get("overlap_evidence_sha256"))
    if (
        split not in COUNTS or result["split_sha256"] != SPLIT_SHA256
        or overlap != OVERLAP_SHA256 or result["input_view"] != 0
    ):
        raise ValueError(f"Unexpected dataset or view in {path}")
    table = path / "per_object.csv"
    if sha256_file(table) != result["per_object_sha256"]:
        raise ValueError(f"Changed score table at {path}")
    with table.open(newline="", encoding="utf-8") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = row["object_key"]
            scope = row["strict_eligible"]
            taxonomy = row["taxonomy_id"]
            if key in rows or scope not in ("True", "False") or taxonomy not in CATEGORIES or row["input_view"] != "0":
                raise ValueError(f"Invalid or duplicate score identity at {path}: {row}")
            if not legacy and (row["token"] != f"{split}/{key}/00" or any(not row[name] for name in RAW_FIELDS)):
                raise ValueError(f"Missing input lineage for {key} at {path}")
            row["strict_eligible"] = scope == "True"
            for field in ("prediction_hit_count", "gt_hit_count"):
                if field in row:
                    row[field] = int(row[field])
            for name in PRIMARY:
                row[name] = float(row[name])
                if not isfinite(row[name]):
                    raise ValueError(f"Nonfinite {name} for {key} at {path}")
            rows[key] = row
    if (len(rows), sum(row["strict_eligible"] for row in rows.values())) != COUNTS[split]:
        raise ValueError(f"Wrong official/strict {split} counts in {table}")
    for name, selected in (("summary", list(rows.values())), ("strict_summary", [row for row in rows.values() if row["strict_eligible"]])):
        recompute, _ = summarize(selected, PRIMARY)
        for aggregation in ("category_macro", "sample_mean"):
            for metric in PRIMARY:
                if abs(recompute[aggregation][metric] - result[name][aggregation][metric]) > 1e-10:
                    raise ValueError(f"Stored {metric} differs from row recomputation at {path}")
    return result, rows


def validate_pair(first, second, *, require_raw=True):
    if first.keys() != second.keys():
        raise ValueError("Score tables contain different PCN objects")
    comparison_fields = (*PAIR_FIELDS, *RAW_FIELDS) if require_raw else PAIR_FIELDS
    for key, row in first.items():
        mismatches = [field for field in comparison_fields if row[field] != second[key][field]]
        if mismatches:
            raise ValueError(f"Pair differs for {key}: {mismatches}")


def paired_prior_diagnostic(first, second, *, first_name, second_name, cohort):
    categories = {}
    primary = PRIMARY[0]
    all_a, all_b = [], []
    for taxonomy, category in CATEGORIES.items():
        keys = sorted(
            key for key, row in first.items()
            if row["taxonomy_id"] == taxonomy and (cohort == "official" or row["strict_eligible"])
        )
        a = np.asarray([first[key][primary] for key in keys])
        b = np.asarray([second[key][primary] for key in keys])
        all_a.extend(a.tolist())
        all_b.extend(b.tolist())
        categories[category] = prior_stats(a, b)
    aggregate = prior_stats(np.asarray(all_a), np.asarray(all_b))
    return {
        "first": first_name, "second": second_name, "cohort": cohort,
        "by_category": categories, "object_weighted": aggregate,
        "category_macro": {
            field: fmean(stats[field] for stats in categories.values())
            for field in ("first_cd", "second_cd", "oracle_min_cd", "second_minus_first_mean_delta")
        },
    }


def prior_stats(a, b):
    delta = b - a
    return {
        "objects": len(a), "first_wins": int((delta > 0).sum()), "second_wins": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()), "first_cd": float(a.mean()), "second_cd": float(b.mean()),
        "oracle_min_cd": float(np.minimum(a, b).mean()),
        "second_minus_first_mean_delta": float(delta.mean()),
        "second_minus_first_delta_percentiles": dict(zip(("p05", "p50", "p95"), np.percentile(delta, [5, 50, 95]).tolist())),
        "pearson_cd": float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) and np.ptp(b) else None,
        "spearman_cd": float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None,
    }


def diagnostics(args):
    first_receipt, first = read_evaluation(args.first)
    second_receipt, second = read_evaluation(args.second)
    if first_receipt["split"] != "val" or second_receipt["split"] != "val":
        raise ValueError("Prior diagnostics use validation only")
    validate_pair(first, second)
    if first_receipt["raw_inputs_gt_sha256"] != second_receipt["raw_inputs_gt_sha256"]:
        raise ValueError("Ordered raw data identities differ")
    result = {
        "interpretation": "Oracle uses ground truth per object and cannot run as a prediction method.",
        "raw_inputs_gt_sha256": first_receipt["raw_inputs_gt_sha256"],
        "first_table_sha256": first_receipt["per_object_sha256"],
        "second_table_sha256": second_receipt["per_object_sha256"],
        "cohorts": {
            cohort: paired_prior_diagnostic(first, second, first_name=args.first_name, second_name=args.second_name, cohort=cohort)
            for cohort in ("official", "strict")
        },
    }
    atomic_json(args.output, result, exclusive=True)
    return result


def bootstrap_deltas(by_taxonomy, replicates, seed):
    """Resample objects within class, preserving each seed/model/metric pair."""
    random = np.random.default_rng(seed)
    classes = {}
    macro = np.zeros((replicates, len(PRIMARY)))
    sample_mean = np.zeros_like(macro)
    n_objects = sum(len(delta) for delta in by_taxonomy.values())
    for taxonomy, per_object in by_taxonomy.items():
        delta = np.asarray(per_object).mean(axis=1)
        drawn = np.empty((replicates, len(PRIMARY)))
        for start in range(0, replicates, 512):
            stop = min(start + 512, replicates)
            indices = random.integers(len(delta), size=(stop - start, len(delta)))
            drawn[start:stop] = delta[indices].mean(axis=1)
        macro += drawn / len(by_taxonomy)
        sample_mean += drawn * len(delta) / n_objects
        classes[taxonomy] = percentile_intervals(drawn)
    return {"category_macro": percentile_intervals(macro), "sample_mean": percentile_intervals(sample_mean), "by_taxonomy": classes}


def percentile_intervals(values):
    bounds = np.quantile(values, (0.025, 0.975), axis=0)
    return {
        metric: {"lower_95": float(low), "upper_95": float(high)}
        for metric, low, high in zip(PRIMARY, bounds[0], bounds[1])
    }


def paired_results(prior_by_seed, candidate_by_seed, replicates=10_000, rng_seed=20261126, *, require_raw=True):
    seeds = sorted(prior_by_seed)
    if not seeds or set(seeds) != candidate_by_seed.keys():
        raise ValueError("Incomplete seed pairing")
    reference = prior_by_seed[seeds[0]]
    for seed in seeds:
        validate_pair(reference, prior_by_seed[seed], require_raw=require_raw)
        validate_pair(reference, candidate_by_seed[seed], require_raw=require_raw)
    result = {
        "seeds": seeds, "replicates": replicates, "bootstrap_seed": rng_seed,
        "bootstrap_interpretation": "Object-resampling uncertainty conditional on the fixed paired seeds and classes.",
    }
    for cohort in ("official", "strict"):
        by_taxonomy = {taxonomy: [] for taxonomy in CATEGORIES}
        for key, row in reference.items():
            if cohort == "official" or row["strict_eligible"]:
                by_taxonomy[row["taxonomy_id"]].append([
                    [candidate_by_seed[seed][key][metric] - prior_by_seed[seed][key][metric] for metric in PRIMARY]
                    for seed in seeds
                ])
        category_deltas = {taxonomy: np.asarray(values).mean(axis=0) for taxonomy, values in by_taxonomy.items()}
        macro_per_seed = np.mean(list(category_deltas.values()), axis=0)
        objects_per_class = [len(values) for values in by_taxonomy.values()]
        sample_per_seed = np.average(list(category_deltas.values()), weights=objects_per_class, axis=0)

        def table(values):
            return {
                "mean_across_seeds": dict(zip(PRIMARY, values.mean(axis=0).tolist())),
                "sample_sd_across_seeds": {
                    metric: stdev(values[:, index].tolist()) if len(seeds) > 1 else None
                    for index, metric in enumerate(PRIMARY)
                },
                "per_seed": {seed: dict(zip(PRIMARY, row.tolist())) for seed, row in zip(seeds, values)},
            }

        result[cohort] = {
            "objects_per_seed": sum(objects_per_class),
            "category_macro_delta": table(macro_per_seed),
            "sample_mean_delta": table(sample_per_seed),
            "by_taxonomy_delta": {taxonomy: table(values) for taxonomy, values in category_deltas.items()},
            "bootstrap_95": bootstrap_deltas(by_taxonomy, replicates, rng_seed),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--first-name", required=True)
    parser.add_argument("--second-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    result = diagnostics(parser.parse_args())
    print(json.dumps({cohort: value["category_macro"] for cohort, value in result["cohorts"].items()}, indent=2))


if __name__ == "__main__":
    main()
