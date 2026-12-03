"""Verify the published previous round's paired test tables without scoring new data."""

import argparse
import json
from pathlib import Path

from .adapter import SEEDS, atomic_json, read_json, sha256_file
from .compare import paired_results, read_evaluation
from .evaluate import PRIMARY


def recompute(archive):
    summary_path = archive / "results/test-summary.json"
    recorded = read_json(summary_path)
    lock = archive / "provenance/selection-lock.json"
    if sha256_file(lock) != recorded["selection_lock_sha256"]:
        raise ValueError("Archived selection lock differs from published results")
    configuration = recorded["locked_configuration_id"]
    prior, flow = {}, {}
    for seed in SEEDS:
        receipts = []
        for kind, storage in (("prior", prior), (configuration, flow)):
            directory = archive / "test" / f"{kind}-s{seed}"
            receipt, storage[seed] = read_evaluation(directory, legacy=True)
            if (
                receipt["split"] != "test" or receipt["input_seed"] != seed
                or receipt["selection_lock_sha256"] != recorded["selection_lock_sha256"]
            ):
                raise ValueError(f"Archived score table does not match the locked test for {directory}")
            receipts.append(receipt)
        if receipts[0]["sampled_input_sha256"] != receipts[1]["sampled_input_sha256"]:
            raise ValueError(f"Archived paired seed {seed} used different sampled partials")
    result = paired_results(prior, flow, require_raw=False)
    for cohort in ("strict", "official"):
        observed = result[cohort]["category_macro_delta"]["mean_across_seeds"]
        expected = recorded["cohorts"][cohort]["category_macro_flow_minus_q"]
        for field in PRIMARY:
            if abs(observed[field] - expected[field]) > 1e-10:
                raise ValueError(f"Published and independently recomputed {cohort} {field} deltas differ")
    result["archived_summary_sha256"] = sha256_file(summary_path)
    result["archived_lock_sha256"] = recorded["selection_lock_sha256"]
    result["archived_configuration"] = configuration
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = recompute(args.archive)
    atomic_json(args.output, result, exclusive=True)
    print(json.dumps({cohort: result[cohort]["category_macro_delta"]["mean_across_seeds"] for cohort in ("strict", "official")}, indent=2))


if __name__ == "__main__":
    main()
