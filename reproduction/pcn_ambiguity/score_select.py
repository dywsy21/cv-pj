"""Score both screening draws on PCN test and select the union of their bottom 5%."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from pcn_frontier import adapter
from pcn_frontier.evaluate import object_metrics


MODELS = {"hyper": "hyper-pcn", "simba": "simba"}


def load_receipts(source, model, tokens):
    records = {}
    receipts = sorted((source / "receipts").glob(f"screen-{model}-*.json"))
    for path in receipts:
        receipt = json.loads(path.read_bytes())
        if receipt["draw_seeds"] != [17] or receipt["input_seed"] != 17:
            raise ValueError(f"Unexpected screening seeds in {path}")
        for row in receipt["samples"]:
            if row["token"] in records:
                raise ValueError(f"Duplicate screening prediction for {row['token']}")
            records[row["token"]] = row
    if set(records) != tokens:
        raise ValueError(f"Incomplete {model} screening receipts: {len(records)} of {len(tokens)}")
    return records


def main(args):
    splits = adapter.official_splits(args.data.parent / "PCN.json", args.data.parent / "PCN-train-exclusions.json")
    samples = adapter.appearances(splits, "test")
    tokens = {sample.token for sample in samples}
    receipts = {model: load_receipts(args.source, model, tokens) for model in MODELS.values()}

    def evaluate(sample):
        raw = adapter.load_partial(args.data, sample)
        gt = adapter.load_complete(args.data, sample)
        hyper = receipts["hyper-pcn"][sample.token]
        raw_hash = adapter.array_sha256(raw)
        row = {"token": sample.token, "taxonomy_id": sample.taxonomy, "model_id": sample.model,
               "category": adapter.CATEGORIES[sample.taxonomy], "view": sample.view,
               "strict_eligible": int(sample.key not in splits.overlap_keys["test"]), "raw_points": len(raw),
               "raw_xyz_sha256": raw_hash, "input_xyz_sha256": hyper["input_xyz_sha256"],
               "gt_xyz_sha256": adapter.array_sha256(gt)}
        for prefix, model in MODELS.items():
            record = receipts[model][sample.token]
            if (record["raw_xyz_sha256"] != raw_hash or record["raw_points"] != len(raw)
                    or record["input_xyz_sha256"] != row["input_xyz_sha256"]):
                raise ValueError(f"Both models must see identical input for {sample.token}")
            pred = np.load(args.source / "screen" / model / (sample.key + ".npy"), allow_pickle=False)
            if [adapter.array_sha256(pred)] != record["prediction_xyz_sha256"]:
                raise ValueError(f"Screen prediction differs from inference receipt for {sample.token}")
            metrics = object_metrics(pred, gt, raw)
            row.update({
                f"{prefix}_f_pct": metrics["f_at_0_01_percent"],
                f"{prefix}_precision_pct": 100 * metrics["precision_at_0_01"],
                f"{prefix}_recall_pct": 100 * metrics["recall_at_0_01"],
                f"{prefix}_cd_x1000": metrics["cd_l1_x1000"],
                f"{prefix}_obs_coverage_pct": 100 * metrics["input_coverage_at_0_01"],
                f"{prefix}_far_recall_pct": 100 * metrics["far_recall_at_0_01"]
                if metrics["far_recall_at_0_01"] is not None else None,
            })
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, samples))
    if len(rows) != 1200 or sum(row["strict_eligible"] for row in rows) != 1189:
        raise ValueError("Expected the full official PCN test split")
    cutoffs = {}
    for prefix in MODELS:
        ranked = sorted(rows, key=lambda row: (row[f"{prefix}_f_pct"], row["token"]))
        for rank, row in enumerate(ranked, start=1):
            row[f"{prefix}_rank"] = rank
            row[f"{prefix}_low"] = int(rank <= 60)
        cutoffs[prefix] = ranked[59][f"{prefix}_f_pct"]
    selected = [row for row in rows if row["hyper_low"] or row["simba_low"]]
    columns = list(rows[0])
    args.output.mkdir(parents=True, exist_ok=True)
    adapter.write_csv(args.output / "test-scores.csv", rows, columns)
    adapter.write_csv(args.output / "low-f-score.csv", selected, columns)
    stats = []
    groups = {"official": rows, "strict": [row for row in rows if row["strict_eligible"]],
              "low_union": selected}
    for category in adapter.CATEGORIES.values():
        groups[category] = [row for row in rows if row["category"] == category]
    for label, members in groups.items():
        for prefix, model in MODELS.items():
            stats.append({"group": label, "model": model, "objects": len(members),
                          **{key: fmean(row[f"{prefix}_{key}"] for row in members)
                             for key in ("f_pct", "cd_x1000", "obs_coverage_pct")}})
    adapter.write_csv(args.output / "screen-summary.csv", stats, list(stats[0]))
    summary = {"selection_rule": "lowest 60/1200 per model by (single-draw F%, token), then union",
               "screening_seed": 17, "f_radius": 0.01, "input_view": 0,
               "objects": len(rows), "objects_in_union": len(selected),
               "objects_in_both": sum(row["hyper_low"] and row["simba_low"] for row in rows),
               "cutoffs_percent": cutoffs}
    adapter.atomic_json(args.output / "selection.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    main(cli.parse_args())
