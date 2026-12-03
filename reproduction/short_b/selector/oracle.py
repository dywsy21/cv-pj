"""Fixed-cardinality candidate oracle diagnostics. Never writes a prediction cache."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

N = 16384
RADIUS = 0.01
ROUND = Path(__file__).resolve().parents[2]
DATA = ROUND.parent / "data" / "PCN"
sys.path.insert(0, str(ROUND / "ops" / "source"))
from pcn_experiment.data import cloud_path, read_cloud


def tokens(path):
    if path.suffix == ".csv":
        with path.open() as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if header[0] not in {"token", "key"}:
                raise ValueError(f"Expected token first in {path}, got {header}")
            return [row[0] for row in reader]
    return [token.strip() for token in path.read_text().splitlines() if token.strip()]


def token_parts(token, allowed=("train", "val")):
    split, synset, model, view = token.split("/")
    if split not in allowed or len(view) != 2 or not view.isdecimal():
        raise ValueError(f"Unexpected token {token!r}")
    return split, synset, model, view


def complete(data, token):
    split, synset, model, _ = token_parts(token)
    return read_cloud(cloud_path(data / split / "complete" / synset / model))


def observed(data, token):
    split, synset, model, view = token_parts(token)
    return read_cloud(cloud_path(data / split / "partial" / synset / model / view))


def candidate(root, token):
    token_parts(token)
    path = root / f"{token}.npy"
    cloud = np.load(path, allow_pickle=False)
    if cloud.shape != (N, 3) or cloud.dtype != np.float32 or not np.isfinite(cloud).all():
        raise ValueError(f"Invalid candidate cloud {path}: {cloud.shape} {cloud.dtype}")
    return cloud


def metrics(d_forward, d_reverse):
    p = float(np.mean(d_forward < RADIUS))
    r = float(np.mean(d_reverse < RADIUS))
    return {
        "cd_x1000": 500.0 * (float(d_forward.mean()) + float(d_reverse.mean())),
        "p_to_g_x1000": 1000.0 * float(d_forward.mean()),
        "g_to_p_x1000": 1000.0 * float(d_reverse.mean()),
        "f_percent": 200.0 * p * r / max(p + r, 1e-9),
        "precision_percent": 100.0 * p,
        "recall_percent": 100.0 * r,
    }


def score(cloud, gt, gt_tree):
    return metrics(gt_tree.query(cloud)[0], cKDTree(cloud).query(gt)[0])


def slot_oracle(clouds, gt, gt_tree, max_step, cover):
    """Choose one real candidate per anchor neighborhood with true GT labels."""

    anchors = clouds[0]
    tree = cKDTree(anchors)
    forward = gt_tree.query(anchors)[0]
    reverse, gt_owner = tree.query(gt)
    counts = np.bincount(gt_owner, minlength=N)
    assigned = np.argsort(gt_owner, kind="stable")
    starts = np.r_[0, np.cumsum(counts)]
    chosen = anchors.copy()
    objective = forward + cover * np.bincount(gt_owner, weights=reverse, minlength=N)
    for other in clouds[1:]:
        steps, owners = tree.query(other)
        possible = np.flatnonzero(steps <= max_step)
        owners = owners[possible]
        points = other[possible]
        costs = gt_tree.query(points)[0]
        if cover:
            count = counts[owners]
            cumulative = np.cumsum(count)
            begin = cumulative - count
            pair_point = np.repeat(np.arange(len(points)), count)
            pair_gt = np.arange(len(pair_point)) + (starts[owners] - begin)[pair_point]
            pair_distance = np.linalg.norm(points[pair_point] - gt[assigned[pair_gt]], axis=1)
            costs += cover * np.bincount(pair_point, weights=pair_distance, minlength=len(points))
        order = np.lexsort((costs, owners))
        sorted_owner = owners[order]
        if len(sorted_owner) == 0:
            continue
        first = order[np.r_[True, sorted_owner[1:] != sorted_owner[:-1]]]
        first = first[costs[first] < objective[owners[first]]]
        chosen[owners[first]] = points[first]
        objective[owners[first]] = costs[first]
    return chosen


def run(task):
    token, roots, names, data, use_observation = task
    token_parts(token, ("val",))
    gt = complete(data, token)
    gt_tree = cKDTree(gt)
    parents = [candidate(root, token) for root in roots]
    stats = {name: score(cloud, gt, gt_tree) for name, cloud in zip(names, parents)}
    clouds = parents + [observed(data, token)] if use_observation else parents
    union = np.concatenate(clouds)
    quality = gt_tree.query(union)[0]
    distance, ids = cKDTree(union).query(gt)
    gt_cover = np.unique(ids)
    fill_order = np.argsort(quality, kind="stable")
    fill_order = fill_order[~np.isin(fill_order, gt_cover)]
    best_f = np.r_[gt_cover, fill_order[:N - len(gt_cover)]]
    stats["oracle_gt_cover_then_precision_16k"] = metrics(quality[best_f], distance)
    best_quality = np.partition(quality, N - 1)[:N]
    stats["oracle_joint_lower_bound_unattainable"] = metrics(best_quality, distance)
    stats["union_variable_count"] = metrics(quality, distance)
    for step, cover in [(.010, 0.0), (.020, 0.0), (.020, 0.5), (.020, 1.0)]:
        cloud = slot_oracle(clouds, gt, gt_tree, step, cover)
        stats[f"oracle_slot_{step}_{cover}"] = score(cloud, gt, gt_tree)
    return token, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--parent", nargs=2, metavar=("NAME", "CACHE"), action="append", required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-observation", action="store_true")
    args = parser.parse_args()
    jobs = tokens(args.list)[:args.limit]
    names, roots = zip(*args.parent)
    roots = [Path(root) for root in roots]
    work = [(token, roots, names, args.data, args.include_observation) for token in jobs]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, work, chunksize=1))
    categories = sorted({token_parts(token)[1] for token, _ in rows})
    macro = {}
    for metric_id in rows[0][1]:
        per_class = [{key: float(np.mean([
            values[metric_id][key] for token, values in rows if token_parts(token)[1] == category
        ])) for key in rows[0][1][metric_id]} for category in categories]
        macro[metric_id] = {key: float(np.mean([row[key] for row in per_class])) for key in per_class[0]}
    payload = {"oracle": True, "deployment_eligible": False, "list": str(args.list),
               "parents": args.parent, "include_observation": args.include_observation,
               "objects": len(rows), "macro": macro, "per_object": dict(rows)}
    with args.output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
    print(json.dumps({"objects": len(rows), "macro": macro}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
