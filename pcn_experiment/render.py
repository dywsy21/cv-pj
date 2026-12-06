"""Render held-out case comparisons and training curves from recorded runs."""

import csv

import matplotlib
import numpy as np
import torch

from .data import CATEGORIES, PCNDataset
from .model import VARIANTS
from .runtime import autocast_context, read_json, resolved_device, selected_checkpoint, sha256_file, write_json


matplotlib.use("Agg")
from matplotlib import pyplot as plt


CAMERA = {"elevation": 20, "azimuth": -60, "projection": "orthographic", "coordinates": ["x", "z", "y"]}
COLORS = {"A": "#385d8a", "B": "#9c6215", "C": "#13786e"}
TITLES = {"A": "A · PCN", "B": "B · Local", "C": "C · Gated local"}
RANK_RULE = (
    "Rank variant C objects equally by ascending CD-L1 and descending F@0.01, then by "
    "the sum of those two ranks. Smaller sums indicate better relative completion quality. "
    "Object key breaks all ties. Take the best ranks as success cases and the worst as failure cases."
)


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _model_results(args, splits, device):
    models, settings, states, metrics = {}, {}, {}, {}
    run_dirs = {}
    directories = args.evaluations or [run / f"eval-{args.split}" for run in args.runs]
    for run, directory in zip(args.runs, directories):
        network, spec, state, checkpoint = selected_checkpoint(run, device)
        variant = spec["variant"]
        if variant in models:
            raise ValueError(f"Repeated variant {variant} in --runs")
        report = read_json(directory / "evaluation.json")
        table = directory / "per_object.csv"
        if (
            report["variant"] != variant or report["split"] != args.split
            or report["split_sha256"] != splits.sha256 or spec["split_sha256"] != splits.sha256
            or report["selected_checkpoint_sha256"] != sha256_file(checkpoint)
            or report["per_object_sha256"] != sha256_file(table)
        ):
            raise ValueError(f"Evaluation in {directory} does not match the run, split or CSV")
        if spec["regime"] == "full" and (
            report["overlap_evidence_sha256"] != splits.overlap_evidence_sha256
            or report["strict_excluded_keys"] != sorted(splits.overlap_keys[args.split])
        ):
            raise ValueError(f"Evaluation in {directory} does not match the duplicate GT audit")
        rows = _read_csv(table)
        objects = {row["object_key"]: row for row in rows}
        if len(objects) != len(rows):
            raise ValueError(f"Repeated object entries in {table}")
        models[variant], settings[variant], states[variant], metrics[variant] = network, spec, state, objects
        run_dirs[variant] = run

    for variant in ("B", "C"):
        differing = {
            key for key, value in settings["A"].items()
            if key not in ("variant", "initial_local_sha256") and settings[variant].get(key) != value
        }
        if differing:
            raise ValueError(f"A and {variant} differ on controlled settings: {sorted(differing)}")
    if settings["B"]["initial_local_sha256"] != settings["C"]["initial_local_sha256"]:
        raise ValueError("B and C must share their initial local parameters")
    return models, settings, states, metrics, run_dirs


def _rank_cases(rows, requested):
    cd_order = sorted(rows, key=lambda key: (float(rows[key]["cd_l1_raw"]), key))
    f_order = sorted(rows, key=lambda key: (-float(rows[key]["f_at_0_01"]), key))
    cd_rank = {key: rank for rank, key in enumerate(cd_order, 1)}
    f_rank = {key: rank for rank, key in enumerate(f_order, 1)}
    ordered = sorted(rows, key=lambda key: (cd_rank[key] + f_rank[key], key))
    count = min(requested, len(ordered) // 2)
    if count < 1:
        raise ValueError("At least two evaluated objects are needed for paired qualitative examples")
    return [
        (label, key, cd_rank[key], f_rank[key])
        for label, keys in (("success", ordered[:count]), ("failure", list(reversed(ordered[-count:]))))
        for key in keys
    ]


def _plot_losses(output, run_dirs, states, strict):
    validation = {variant: _read_csv(run_dirs[variant] / "validation.csv") for variant in VARIANTS}
    has_f = all(rows and "f_at_0_01_percent" in rows[0] for rows in validation.values())
    figure, axes = plt.subplots(1, 3 if has_f else 2, figsize=(14 if has_f else 11, 4), layout="constrained")
    for variant in VARIANTS:
        train = _read_csv(run_dirs[variant] / "train_steps.csv")
        vals = validation[variant]
        axes[0].plot([int(row["step"]) for row in train], [float(row["loss_raw"]) for row in train],
                     color=COLORS[variant], label=TITLES[variant], linewidth=1.5, alpha=0.87)
        steps = [int(row["step"]) for row in vals]
        for axis, field in zip(axes[1:], ("fine_cd_l1_x1000", "f_at_0_01_percent")):
            if strict:
                official = [float(row[field]) for row in vals]
                axis.plot(steps, official, color=COLORS[variant], linestyle="--", alpha=0.46)
            selected = [float(row["strict_" + field] if strict else row[field]) for row in vals]
            axis.plot(steps, selected, color=COLORS[variant], linewidth=1.4, marker="o", markersize=3)
        best = states[variant]["best_step"]
        axes[1].scatter(best, states[variant]["best_val_cd_l1_raw"] * 1000,
                        color=COLORS[variant], marker="*", s=75, zorder=4)
        if has_f:
            axes[2].scatter(best, states[variant]["best_val_f_at_0_01"] * 100,
                            color=COLORS[variant], marker="*", s=75, zorder=4)
    axes[0].set(title="Training objective", xlabel="Optimizer step", ylabel="Coarse + fine CD-L1")
    axes[1].set(title="Validation CD-L1", xlabel="Optimizer step", ylabel="Fine CD-L1 × 1000")
    if has_f:
        axes[2].set(title="Validation F-score", xlabel="Optimizer step", ylabel="F@0.01 (%)")
    caption = "Solid: strict validation    Dashed: official validation    ★ Selected checkpoint" if strict else "★ Selected checkpoint"
    figure.suptitle(caption, fontsize=10, color="#52616b")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    figure.savefig(output / "loss_curves.png", dpi=180)
    plt.close(figure)


def _plot_case(path, case, limits):
    figure = plt.figure(figsize=(14.5, 3.7), facecolor="white")
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.03, top=0.74, wspace=0.02)
    row, predictions, clouds = case["details"], case["metrics"], case["clouds"]
    panels = ["Input", *VARIANTS, "Ground truth"]
    for index, name in enumerate(panels, 1):
        axis = figure.add_subplot(1, 5, index, projection="3d", proj_type="ortho")
        xyz = clouds[name][:, [0, 2, 1]]
        axis.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=0.9, c=COLORS.get(name, "#465462"),
                     alpha=0.68, linewidths=0, depthshade=False)
        axis.set(xlim=limits[0], ylim=limits[1], zlim=limits[2], box_aspect=(1, 1, 1))
        axis.view_init(elev=CAMERA["elevation"], azim=CAMERA["azimuth"])
        axis.set_axis_off()
        title = TITLES.get(name, name)
        if name in predictions:
            values = predictions[name]
            title += f"\nCD-L1 × 1000  {values['cd_l1_x1000']:.2f}   F  {values['f_at_0_01_percent']:.1f}%"
        axis.set_title(title, fontsize=9, pad=1)
    figure.text(0.027, 0.93, f"{row['label'].title()} example · {row['category']}", fontsize=14, weight="bold")
    figure.text(0.027, 0.855, f"{row['object_key']} · view 00", fontsize=9, color="#52616b")
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


@torch.no_grad()
def run_render(args, root, splits):
    device = resolved_device(args.device)
    models, settings, states, metrics, run_dirs = _model_results(args, splits, device)
    precision = settings["A"]["mixed_precision"]
    sanity = settings["A"]["regime"] == "sanity"
    dataset = PCNDataset(root, splits, args.split, settings["A"]["seed"], sanity=sanity, fixed_view=True)
    index_by_key = {record.key: index for index, record in enumerate(dataset.records)}
    if any(index_by_key.keys() != metrics[variant].keys() for variant in VARIANTS):
        raise ValueError("The evaluation tables do not cover the same official object keys")
    strict = not sanity
    eligible = {
        key: row for key, row in metrics["C"].items()
        if not strict or key not in splits.overlap_keys[args.split]
    }
    ranked = _rank_cases(eligible, args.cases_per_label)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    cases = []
    for label, key, cd_rank, f_rank in ranked:
        sample = dataset[index_by_key[key]]
        observed = sample["partial"][sample["valid_mask"]]
        partial = torch.from_numpy(sample["partial"]).unsqueeze(0).to(device)
        valid = torch.from_numpy(sample["valid_mask"]).unsqueeze(0).to(device)
        clouds = {"Input": observed, "Ground truth": sample["gt"]}
        values = {}
        for variant in VARIANTS:
            with autocast_context(device, precision):
                _, fine = models[variant](partial, valid)
            clouds[variant] = fine[0].float().cpu().numpy()
            row = metrics[variant][key]
            if int(row["input_view"]) != sample["view"] or int(row["valid_input_count"]) != len(observed):
                raise ValueError(f"Render and evaluation input do not agree for {key}")
            values[variant] = {
                name: float(row[name]) if row[name] else None
                for name in ("cd_l1_raw", "cd_l1_x1000", "f_at_0_01_percent", "input_fidelity_raw", "far_recall_at_0_01")
            }
        delta = {
            name: values["C"][name] - values["A"][name]
            if values["C"][name] is not None and values["A"][name] is not None else None
            for name in values["C"]
        }
        cases.append({
            "details": {
                "object_key": key, "category": CATEGORIES[sample["taxonomy"]],
                "label": label, "c_cd_rank": cd_rank, "c_f_rank": f_rank,
                "input_view": sample["view"], "valid_input_count": len(observed),
                "far_gt_count": int(metrics["C"][key]["far_gt_count"]),
            },
            "metrics": values, "c_minus_a": delta, "clouds": clouds,
        })

    all_points = np.concatenate([cloud for case in cases for cloud in case["clouds"].values()])[:, [0, 2, 1]]
    maximum, minimum = all_points.max(axis=0), all_points.min(axis=0)
    center = (maximum + minimum) / 2
    radius = max(float((maximum - minimum).max()) * 0.54, 1e-3)
    limits = np.stack((center - radius, center + radius), axis=1).tolist()
    selected = []
    label_counts = {"success": 0, "failure": 0}
    for case in cases:
        details = case["details"]
        label = details["label"]
        label_counts[label] += 1
        image = f"{label}-{label_counts[label]:02d}.png"
        _plot_case(output / image, case, limits)
        selected.append({**details, "image": image, "metrics": case["metrics"], "c_minus_a": case["c_minus_a"]})
    _plot_losses(output, run_dirs, states, strict)
    write_json(output / "selection.json", {
        "split": args.split, "split_sha256": splits.sha256, "evaluation_objects": len(dataset),
        "eligible_evaluation_objects": len(eligible),
        "overlap_evidence_sha256": splits.overlap_evidence_sha256,
        "ranking_population": "strict" if strict else "official",
        "seed": settings["A"]["seed"], "initial_shared_sha256": settings["A"]["initial_shared_sha256"],
        "rule": RANK_RULE, "camera": CAMERA, "common_axis_limits": limits,
        "selected_steps": {variant: states[variant]["best_step"] for variant in VARIANTS},
        "loss_curve": "loss_curves.png", "cases": selected,
    })
    print(f"Rendered {len(selected)} cases and loss curves in {output}", flush=True)
