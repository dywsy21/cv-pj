"""Train and apply a reliability and coverage selector to single-view PCN parents."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree

from oracle import DATA, N, RADIUS, ROUND, candidate, complete, metrics, observed, token_parts, tokens
from slot_core import Selection, fit_labels, make_slots, pick, proxy_costs, spacing_costs

TARGET_SCALE = np.asarray([5., 4., 8., 6., 9., 5., 4., 10.], dtype=np.float32)
FORMAT = 4
DEPLOY_POOL = {}
DEFAULT_RECIPES = [
    ("anchored", Selection(.35, .7, .08, 28.)),
    ("weak_proxy", Selection(.35, .65, .07, 28., .12, .3)),
    ("global_03_precise", Selection(.4, .7, .08, 28., .0, .2, .03, .22)),
    ("global_05", Selection(.35, .7, .08, 28., .06, .25, .05, .35)),
    ("global_10", Selection(.35, .7, .08, 28., .06, .25, .10, .35)),
    ("global_10_cover", Selection(.45, .7, .08, 28., .10, .25, .10, .55)),
    ("global_18_cover", Selection(.45, .7, .08, 28., .10, .25, .18, .55)),
]


def hash_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_xyz(cloud):
    return hash_bytes(np.ascontiguousarray(cloud, dtype="<f4").view(np.uint8))


@dataclass(frozen=True)
class NativeFeatures:
    xyz: np.ndarray
    feat: np.ndarray
    global_feat: np.ndarray
    point_to_token: np.ndarray


def native_features(root, token, anchors):
    with np.load(root / f"{token}.npz", allow_pickle=False) as record:
        if record["q_sha256"].item() != hash_xyz(anchors):
            raise ValueError(f"Native Hyper query does not match the supplied anchor cloud: {token}")
        xyz, vec, global_vec = (record[key] for key in ("xyz", "feat", "global_feat"))
        owner = record["point2patch"]
    if (xyz.shape != (256, 3) or vec.shape != (256, 96) or global_vec.shape != (96,)
            or owner.shape != (N,) or owner.dtype.kind not in "iu" or owner.min() < 0 or owner.max() >= 256):
        raise ValueError(f"Unexpected native Hyper feature shapes or ownership: {token}")
    if not all(np.isfinite(row).all() for row in (xyz, vec, global_vec)):
        raise ValueError(f"Non-finite Hyper token features: {token}")
    return NativeFeatures(xyz, vec, global_vec, owner)


def native_columns(slots, native):
    base_token = native.point_to_token[slots.owners]
    _, proposal_token = cKDTree(native.xyz).query(slots.points)
    proposal_token[slots.source == 0] = base_token[slots.source == 0]
    base_embed = native.feat[base_token]
    proposal_embed = native.feat[proposal_token]
    return np.column_stack([
        base_embed, proposal_embed - base_embed,
        np.broadcast_to(native.global_feat, (len(base_token), len(native.global_feat))),
        (native.xyz[proposal_token] - slots.points) * 100.,
        (native.xyz[base_token] - slots.anchors[slots.owners]) * 100.,
    ]).astype(np.float16)


def label_task(task):
    token, roots, data, count, seed, max_step, per_source, native_root = task
    token_parts(token, ("train",))
    raw = observed(data, token)
    candidate_clouds = [candidate(root, token) for root in roots]
    rng = np.random.default_rng(int.from_bytes(
        hashlib.sha256(f"{seed}/{token}".encode()).digest()[:8], "little",
    ))
    subset = np.zeros(N, dtype=bool)
    uniform = count // 2
    subset[rng.choice(N, uniform, replace=False)] = True
    others_d = cKDTree(candidate_clouds[1]).query(candidate_clouds[0])[0]
    obs_d = cKDTree(raw).query(candidate_clouds[0])[0]
    priority = (.3 + np.minimum(others_d / .012, 1.) + .5 * (obs_d < .03)) * ~subset
    subset[rng.choice(N, count - uniform, replace=False, p=priority / priority.sum())] = True
    slots = make_slots(raw, candidate_clouds, max_step, per_source, subset)
    y = fit_labels(slots, complete(data, token))
    native = native_features(native_root, token, slots.anchors)
    return slots.features, y, native_columns(slots, native)


def clean_train(args, jobs):
    clean = set(tokens(args.clean_list))
    for token in jobs:
        token_parts(token, ("train",))
        if token not in clean:
            raise ValueError(f"Training token outside the clean PCN train manifest: {token}")
    return jobs


def fit(args):
    names, paths = zip(*args.parent)
    roots = [Path(root) for root in paths]
    if args.native_root is None:
        raise ValueError("The paired fitting run requires native Hyper features")
    jobs = clean_train(args, tokens(args.list)[args.offset:args.offset + args.limit])
    if not jobs or len(jobs) != len(set(jobs)):
        raise ValueError("Training list must contain distinct clean examples")
    args.output.mkdir(parents=False, exist_ok=False)
    (args.output / "train-tokens.txt").write_text("".join(f"{token}\n" for token in jobs))
    work = ((token, roots, args.data, args.slots, args.seed, args.geometry_step, args.per_source, args.native_root)
            for token in jobs)
    train = []
    start = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(label_task, work, chunksize=1), 1):
            train.append(row)
            if i == 1 or i % 32 == 0 or i == len(jobs):
                print(json.dumps({"feature_objects": i, "objects": len(jobs),
                                  "seconds": round(monotonic() - start, 2)}), flush=True)
    geometry = np.concatenate([row[0] for row in train])
    y = np.concatenate([row[1] for row in train])
    semantic = np.concatenate([row[2] for row in train])
    del train
    y /= TARGET_SCALE
    common_metadata = {
        "format": FORMAT,
        "train_list": str(args.list),
        "clean_list": str(args.clean_list),
        "train_list_sha256": hash_file(args.output / "train-tokens.txt"),
        "clean_list_sha256": hash_file(args.clean_list),
        "parent_names": list(names),
        "train_parent_roots": [str(root) for root in roots],
        "points": N,
        "geometry_step": args.geometry_step,
        "per_source": args.per_source,
        "seed": args.seed,
        "slot_samples_per_example": args.slots,
        "train_objects": len(jobs),
        "train_rows": len(geometry),
        "feature_runtime_seconds": round(monotonic() - start, 2),
        "object_sampling": "half uniform, half weighted by alternate disagreement and observable neighborhood",
        "rank_supervision": "signed relative replacement effect with nearest and second-nearest GT ownership",
        "producer_source_sha256": {key: hash_file(Path(__file__).resolve().with_name(key))
                                    for key in ("selector.py", "slot_core.py", "oracle.py")},
    }
    producer = args.native_root / "producer.json"
    for label, extra in (("geometry", None), ("native", semantic)):
        out = args.output / label
        out.mkdir(exist_ok=False)
        (out / "train-tokens.txt").write_bytes((args.output / "train-tokens.txt").read_bytes())
        x = geometry.copy() if extra is None else np.column_stack((geometry, extra))
        use_native = extra is not None
        train_model(x, y, args, out, label, {
            **common_metadata,
            "use_native": use_native,
            "native_root": str(args.native_root) if use_native else None,
            "native_producer_sha256": hash_file(producer) if use_native and producer.exists() else None,
            "native_condition": "original Hyper point-to-token; alternate nearest native token; global token" if use_native else None,
            "native_input_feature_columns": semantic.shape[1] if use_native else 0,
        })


def train_model(x, y, args, out, label, metadata):
    import torch
    from torch import nn

    start = monotonic()
    mu = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(x.std(axis=0, dtype=np.float64).astype(np.float32), .01)
    x -= mu
    x /= scale
    np.clip(x, -10., 10., out=x)
    torch.set_num_threads(args.fit_threads)
    torch.manual_seed(args.seed)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    layers = nn.Sequential(
        nn.Linear(x.shape[1], args.width), nn.ReLU(),
        nn.Linear(args.width, args.width), nn.ReLU(),
        nn.Linear(args.width, len(TARGET_SCALE)),
    )
    opt = torch.optim.AdamW(layers.parameters(), lr=.0015, weight_decay=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=.0003)
    rank_weight = x.new_tensor([5., 1.2, 5.6, 1.26])
    losses = []
    for epoch in range(args.epochs):
        epoch_loss = 0.
        for index in torch.randperm(len(x)).split(args.batch):
            target = y[index]
            opt.zero_grad(set_to_none=True)
            output = layers(x[index])
            error = output - target
            mse = error.square().mean()
            target_prob = torch.sigmoid(-(target[:, :4] @ rank_weight) / 2.5)
            rank_loss = nn.functional.binary_cross_entropy_with_logits(-(output[:, :4] @ rank_weight) / 2.5, target_prob)
            loss = nn.functional.smooth_l1_loss(error, torch.zeros_like(error), beta=.8) + .12 * mse + .12 * rank_loss
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(index)
        scheduler.step()
        losses.append(epoch_loss / len(x))
        print(json.dumps({"arm": label, "epoch": epoch + 1, "loss": losses[-1], "rows": len(x),
                          "seconds": round(monotonic() - start, 2)}), flush=True)
    weights = {}
    for i, layer in enumerate(layers[j] for j in (0, 2, 4)):
        weights[f"w{i}"] = layer.weight.detach().numpy().T.copy()
        weights[f"b{i}"] = layer.bias.detach().numpy().copy()
    np.savez(out / "model.npz", mu=mu, scale=scale, target_scale=TARGET_SCALE, **weights)
    metadata.update({
        "losses": losses,
        "runtime_seconds": round(monotonic() - start, 2),
        "checkpoint_sha256": hash_file(out / "model.npz"),
    })
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


class Selector:
    def __init__(self, directory):
        self.metadata = json.loads((directory / "metadata.json").read_text())
        if self.metadata["format"] != FORMAT:
            raise ValueError("Unsupported selector checkpoint format")
        with np.load(directory / "model.npz", allow_pickle=False) as model:
            self.weight = dict(model)

    def propose(self, raw_partial, ordered_parents, native=None):
        if len(ordered_parents) != len(self.metadata["parent_names"]):
            raise ValueError("Wrong number of ordered candidate sources for checkpoint")
        slots = make_slots(raw_partial, ordered_parents, self.metadata["geometry_step"], self.metadata["per_source"])
        if self.metadata["use_native"]:
            if native is None:
                raise ValueError("The native checkpoint requires point-aligned Hyper token features")
            slots.features = np.column_stack((slots.features, native_columns(slots, native)))
        return slots

    def confidence(self, slots):
        model = self.weight
        rows = np.clip((slots.features - model["mu"]) / model["scale"], -10., 10.)
        for i in range(3):
            rows = rows @ model[f"w{i}"] + model[f"b{i}"]
            if i < 2:
                np.maximum(rows, 0., out=rows)
        rows *= model["target_scale"]
        rows[slots.source == 0, :4] = 0.
        return rows

    def predict(self, raw_partial, ordered_parents, recipe, native=None):
        slots = self.propose(raw_partial, ordered_parents, native)
        scores = self.confidence(slots)
        chosen = pick(slots, scores, recipe)
        return slots.points[chosen], slots.source[chosen], scores[chosen]


def worker_init(roots, data, checkpoint, recipes, mode, cache, attrs, native_root):
    DEPLOY_POOL.update({
        "roots": roots, "data": data, "model": Selector(checkpoint), "recipes": recipes,
        "mode": mode, "cache": cache, "attrs": attrs, "native_root": native_root,
    })


def write_array(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if path.exists():
        raise FileExistsError(path)
    with temp.open("xb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(temp, path)


def deploy_task(token):
    config = DEPLOY_POOL
    mode = config["mode"]
    data = config["data"]
    model = config["model"]
    token_parts(token, ("val",) if mode == "validate" else ("train", "val"))
    raw = observed(data, token)
    priors = [candidate(root, token) for root in config["roots"]]
    native = native_features(config["native_root"], token, priors[0]) if model.metadata["use_native"] else None
    slots = model.propose(raw, priors, native)
    predictions = model.confidence(slots)
    prox = proxy_costs(slots) if any(recipe.proxy for _, recipe in config["recipes"]) else None
    spacing = spacing_costs(slots) if any(recipe.spacing for _, recipe in config["recipes"]) else None
    gt = complete(data, token) if mode == "validate" else None
    values = {}
    if gt is not None:
        gt_tree = cKDTree(gt)
        base_dist = gt_tree.query(priors[0])[0]
        values["hyper"] = metrics(base_dist, slots.geometry[0].tree.query(gt)[0])
    for name, recipe in config["recipes"]:
        chosen = pick(slots, predictions, recipe, prox, spacing)
        cloud = slots.points[chosen]
        stats = {
            "fraction_switched": float(np.mean(slots.source[chosen] != 0)),
            "step_mean_x1000": float(np.mean(slots.step_mm[chosen])),
            "reflected_measurement_fraction": float(np.mean(slots.source[chosen] >= len(priors) + 1)),
            "redistributed_fraction": float(np.mean(slots.owners[chosen] != np.arange(N))),
        }
        if gt is not None:
            actual_dist = gt_tree.query(cloud)[0]
            stats.update(metrics(actual_dist, cKDTree(cloud).query(gt)[0]))
            moved = slots.source[chosen] != 0
            denominator = max(1, int(moved.sum()))
            stats["switched_precision_win_fraction"] = float(np.count_nonzero(moved & (actual_dist < base_dist)) / denominator)
            stats["switched_precision_hit_delta"] = float(np.mean(actual_dist < RADIUS) - np.mean(base_dist < RADIUS))
        else:
            out = config["cache"] / f"{token}.npy"
            if cloud.shape != (N, 3) or cloud.dtype != np.float32 or not np.isfinite(cloud).all():
                raise ValueError(f"Invalid output shape, dtype or values for {token}")
            if config["attrs"] is not None:
                attrs = np.column_stack((slots.source[chosen], predictions[chosen], slots.owners[chosen])).astype(np.float32)
                write_array(config["attrs"] / f"{token}.npy", attrs)
            write_array(out, cloud)
            stats["xyz_sha256"] = hash_xyz(cloud)
            stats["partial_xyz_sha256"] = hash_xyz(raw)
            stats["parent_xyz_sha256_ordered"] = [hash_xyz(parent) for parent in priors]
            if native is not None:
                stats["native_feature_sha256"] = hash_file(config["native_root"] / f"{token}.npz")
        values[name] = stats
    return token, values


def strict_val_excluded(path):
    evidence = json.loads(path.read_text())
    return {item["key"] for match in evidence["matches"] for item in match["holdout_matches"]
            if item["split"] == "val"}


def aggregate(rows, excluded):
    per_category = defaultdict(lambda: defaultdict(list))
    for token, variants in rows:
        _, category, model, _ = token_parts(token)
        if f"{category}/{model}" in excluded:
            continue
        for variant, metric_values in variants.items():
            per_category[variant][category].append(metric_values)
    scores = {}
    for variant, category_rows in per_category.items():
        per_category_scores = [{key: float(np.mean([row[key] for row in values])) for key in values[0]}
                               for values in category_rows.values()]
        scores[variant] = {key: float(np.mean([row[key] for row in per_category_scores]))
                           for key in per_category_scores[0]}
        scores[variant]["object_count"] = sum(len(points) for points in category_rows.values())
    return scores


def deploy(args):
    names, paths = zip(*args.parent)
    roots = [Path(path) for path in paths]
    checkpoint_model = Selector(args.checkpoint)
    if list(names) != checkpoint_model.metadata["parent_names"]:
        raise ValueError("Ordered parent names differ from the selector training checkpoint")
    if checkpoint_model.metadata["use_native"] and args.native_root is None:
        raise ValueError("Provide the native Hyper feature root for this checkpoint")
    feature_identity = checkpoint_model.metadata.get("native_producer_sha256")
    if feature_identity is not None and hash_file(args.native_root / "producer.json") != feature_identity:
        raise ValueError("Native feature producer differs from the training checkpoint")
    if args.recipe:
        if any(len(item) not in (5, 7, 9) for item in args.recipe):
            raise ValueError("Recipes require NAME SOFT COVER PENALTY MAX_MM [PROXY SPACING [REDISTRIBUTION REDISTRIBUTION_GAIN]]")
        recipes = [(item[0], Selection(*(float(x) for x in item[1:]))) for item in args.recipe]
    else:
        recipes = DEFAULT_RECIPES
    publish = args.mode == "predict"
    if publish and len(recipes) != 1:
        raise ValueError("Cache production requires exactly one explicit recipe")
    jobs = tokens(args.list)[:args.limit]
    if not jobs or len(jobs) != len(set(jobs)):
        raise ValueError("Expected a nonempty list with unique tokens")
    if publish:
        requested_train = [token for token in jobs if token_parts(token)[0] == "train"]
        clean_train(args, requested_train)
        args.cache.mkdir(parents=False, exist_ok=True)
    start = monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init, initargs=(
        roots, args.data, args.checkpoint, recipes, args.mode,
        getattr(args, "cache", None), getattr(args, "attrs", None), args.native_root,
    )) as pool:
        for i, row in enumerate(pool.map(deploy_task, jobs, chunksize=1), 1):
            rows.append(row)
            if i == 1 or i % 32 == 0 or i == len(jobs):
                print(json.dumps({"status": args.mode, "completed": i, "objects": len(jobs),
                                  "seconds": round(monotonic() - start, 2)}), flush=True)
    metadata = {
        "mode": args.mode,
        "selector_uses_gt": False,
        "list": str(args.list),
        "subset_tokens_sha256": hash_bytes("".join(f"{token}\n" for token in jobs).encode()),
        "list_sha256": hash_file(args.list),
        "checkpoint_dir": str(args.checkpoint),
        "checkpoint_sha256": hash_file(args.checkpoint / "model.npz"),
        "native_feature_root": str(args.native_root) if checkpoint_model.metadata["use_native"] else None,
        "native_producer_sha256": feature_identity,
        "parent_roots": args.parent,
        "objects": len(rows),
        "recipes": {name: asdict(recipe) for name, recipe in recipes},
        "runtime_seconds": round(monotonic() - start, 2),
    }
    if publish:
        metadata["cache"] = str(args.cache)
        metadata["attrs"] = str(args.attrs) if args.attrs is not None else None
        metadata["attrs_columns"] = [
            "source_index", "forward_cd_change_mm", "forward_soft_miss_change_x10",
            "reverse_coverage_change_mm", "reverse_soft_miss_change_x10",
            "forward_cd_mm", "forward_soft_miss_x10", "anchor_removal_cost_mm",
            "insertion_coverage_gain_mm", "nearest_original_anchor_slot",
        ]
        metadata["source_indices"] = [*names, "raw_partial", "raw_mirror_x", "raw_mirror_z"]
    else:
        metadata["macro"] = aggregate(rows, set())
        metadata["strict_macro"] = aggregate(rows, strict_val_excluded(args.val_exclusions))
    with args.output.open("x") as stream:
        json.dump({**metadata, "per_object": dict(rows)}, stream, indent=2, sort_keys=True)
    print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for command in ("fit", "validate", "predict"):
        sub = commands.add_parser(command)
        sub.add_argument("--parent", nargs=2, action="append", metavar=("NAME", "CACHE_ROOT"), required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--list", type=Path, required=True)
        sub.add_argument("--clean-list", type=Path, default=ROUND / "shared" / "train-view00.txt")
        sub.add_argument("--data", type=Path, default=DATA)
        sub.add_argument("--workers", type=int, default=12)
        sub.add_argument("--native-root", type=Path)
        if command == "fit":
            sub.add_argument("--limit", type=int, default=256)
            sub.add_argument("--offset", type=int, default=0)
            sub.add_argument("--slots", type=int, default=256)
            sub.add_argument("--seed", type=int, default=17)
            sub.add_argument("--width", type=int, default=112)
            sub.add_argument("--epochs", type=int, default=8)
            sub.add_argument("--fit-threads", type=int, default=6)
            sub.add_argument("--batch", type=int, default=2048)
            sub.add_argument("--geometry-step", type=float, default=.065)
            sub.add_argument("--per-source", type=int, default=4)
        else:
            sub.add_argument("--limit", type=int)
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--recipe", nargs="+", metavar="PARAM", action="append",
                             help="NAME SOFT COVER PENALTY MAX_MM [PROXY SPACING [REDISTRIBUTION REDISTRIBUTION_GAIN]]")
            if command == "validate":
                sub.add_argument("--val-exclusions", type=Path, default=DATA.parent / "PCN-train-exclusions.json")
            else:
                sub.add_argument("--cache", type=Path, required=True)
                sub.add_argument("--attrs", type=Path)
    args = parser.parse_args()
    fit(args) if args.mode == "fit" else deploy(args)


if __name__ == "__main__":
    main()
