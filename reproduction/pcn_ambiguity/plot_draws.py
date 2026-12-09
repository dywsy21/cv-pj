"""Plot paired object diversity and fixed-camera point-cloud examples."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial import cKDTree

from analyze_draws import (
    CASES, COARSE_RADIUS, EVIDENCE, FAR_RADIUS, MODELS, ROOT, SEEDS,
    atomic_writer, case_path, nearest, read_csv,
)


INK = "#162d3a"
MUTED = "#496473"
GRID = "#dbe5e9"
BLUE = "#315b91"
TEAL = "#007f70"
RUST = "#d74b2f"
GRAY = "#8fabb5"
FAR = "#287c71"
MODEL_NAMES = dict(zip(MODELS, ("Hyper-PCN", "Simba"), strict=True))
CATEGORIES = {
    "02691156": "飞机", "02933112": "柜体", "02958343": "汽车", "03001627": "椅子",
    "03636649": "灯具", "04256520": "沙发", "04379243": "桌子", "04530566": "船只",
}
MODEL_STYLE = {"hyper-pcn": (BLUE, "D"), "simba": (TEAL, "o")}


def configure_style():
    fonts = {font.name for font in fontManager.ttflist}
    cjk = [name for name in ("Noto Sans CJK SC", "FandolHei", "Droid Sans Fallback", "PingFang SC", "Microsoft YaHei") if name in fonts]
    if not cjk:
        raise RuntimeError("Install a CJK font such as Noto Sans CJK SC or FandolHei")
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", *cjk],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "svg.fonttype": "path",
        "svg.hashsalt": "pcn-ambiguity-draws",
    })


def object_scatter(objects, path):
    by_model = {model: {row["token"]: row for row in objects if row["model"] == model} for model in MODELS}
    if by_model[MODELS[0]].keys() != by_model[MODELS[1]].keys():
        raise ValueError("The object tables must pair the same tokens for both models")
    count = len(by_model[MODELS[0]])

    fig, axes = plt.subplots(1, 2, figsize=(9.45, 4.95))
    fig.subplots_adjust(left=0.105, right=0.97, bottom=0.21, top=0.78, wspace=0.31)
    fig.text(0.105, 0.925, "同一输入的八次生成差异", fontsize=17, weight="bold")
    fig.text(0.105, 0.865, f"{count} 个低分并集对象 · 每个标记汇总一个模型在同一对象上的 28 对输出", color=MUTED)
    cd_field = ("mean_pair_cd_l1_x1000", "抽样间平均 CD-L1 × 1,000", 1)
    coarse_field = ("mean_pair_over_0_02_fraction", "全点中最近邻距离 > 0.02（%）", 100)
    far_field = ("mean_pair_far_over_0_02_fraction", "远区中最近邻距离 > 0.02（%）", 100)
    panels = (
        (cd_field, coarse_field, "输出差异的幅度"),
        (coarse_field, far_field, "全点与远区的差异比例"),
    )
    for ax, (x_metric, y_metric, title) in zip(axes, panels, strict=True):
        x_name, x_label, x_scale = x_metric
        y_name, y_label, y_scale = y_metric
        x_max = y_max = 0.1
        for model in MODELS:
            xy = [(float(row[x_name]) * x_scale, float(row[y_name]) * y_scale) for row in by_model[model].values() if row[x_name] and row[y_name]]
            if xy:
                x, y = zip(*xy, strict=True)
                x_max, y_max = max(x_max, max(x)), max(y_max, max(y))
                color, marker = MODEL_STYLE[model]
                ax.scatter(x, y, color=color, marker=marker, s=30, alpha=0.75, linewidths=0.35, edgecolors="white", zorder=3)
        if x_metric == coarse_field:
            diagonal = min(x_max, y_max)
            ax.plot([0, diagonal], [0, diagonal], color="#99adb8", ls="--", lw=1, zorder=2)
        ax.set(xlim=(-0.055 * x_max, 1.06 * x_max), ylim=(-0.055 * y_max, 1.06 * y_max), xlabel=x_label, ylabel=y_label)
        ax.set_title(title, loc="left", fontsize=10.5, weight="bold", pad=11)
        ax.grid(color=GRID, lw=0.65)
        ax.xaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
        ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    handles = []
    for model in MODELS:
        color, marker = MODEL_STYLE[model]
        repeats = sum(row["unique_ordered_bitwise_draws"] == "1" for row in by_model[model].values())
        note = f"（{repeats} 个对象在原点重叠）" if repeats > 1 else ""
        handles.append(Line2D([], [], marker=marker, color=color, ls="", markersize=5.5, label=MODEL_NAMES[model] + note))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.034), ncol=len(handles), columnspacing=2.0)
    fig.savefig(path, facecolor="white", metadata={"Date": None})
    plt.close(fig)
    svg_lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in svg_lines) + "\n", encoding="utf-8")


def choose_examples(objects, pairs):
    def object_order(row):
        return float(row["mean_pair_far_over_0_02_fraction"] or -1), float(row["mean_pair_cd_l1_x1000"]), row["token"]

    largest = max(objects, key=object_order)
    model = largest["model"]
    ranked = sorted((row for row in objects if row["model"] == model), key=object_order)
    examples = [("maximum", largest)]
    if len(ranked) > 1:
        examples.insert(0, ("median", ranked[(len(ranked) - 1) // 2]))
    for role, case in examples:
        case_pairs = [row for row in pairs if row["token"] == case["token"] and row["model"] == model]
        pair = max(case_pairs, key=lambda row: (float(row["pair_far_over_0_02_fraction"] or -1), float(row["pair_cd_l1_x1000"])))
        yield role, case, pair


def fixed_camera():
    # Match the coursework point-cloud figures and preserve the PCN Y-up frame.
    azimuth, elevation = np.deg2rad([-62, 25])
    eye = np.array([np.cos(elevation) * np.cos(azimuth), np.sin(elevation), np.cos(elevation) * np.sin(azimuth)])
    right = np.cross([0, 1, 0], eye)
    right /= np.linalg.norm(right)
    return np.stack((right, np.cross(eye, right), eye), axis=1)


def point_panel(ax, projected, colors, sizes, center, span):
    points = projected - center
    order = np.argsort(points[:, 2], kind="stable")
    depth = np.clip(points[:, 2] / max(span[2], 1e-6) + 0.5, 0, 1)
    tone = (0.63 + 0.36 * depth)[:, None]
    tinted = 1 - tone * (1 - colors)
    ax.scatter(points[order, 0], points[order, 1], c=tinted[order], s=sizes[order], edgecolors="none")
    width, height = np.maximum(span[:2], 1e-6) * 0.55
    ax.set(xlim=(-width, width), ylim=(-height, height), aspect="equal")
    ax.axis("off")


def cloud_example(case, pair, scores, cases_root, path, show_all):
    directory = case_path(cases_root, case)
    raw = np.load(directory / "partial_raw.npy", allow_pickle=False)
    gt = np.load(directory / "gt.npy", allow_pickle=False)
    pair_seeds = (int(pair["noise_seed_a"]), int(pair["noise_seed_b"]))
    extra_seed = next(seed for seed in SEEDS if seed not in pair_seeds)
    show_seeds = list(SEEDS) if show_all else sorted((*pair_seeds, extra_seed))
    outputs = {}
    for model in MODELS:
        draws = np.load(directory / f"{model}.npy", allow_pickle=False, mmap_mode="r")
        outputs[model] = {seed: draws[SEEDS.index(seed)] for seed in show_seeds}

    camera = fixed_camera()
    panes = [[raw, *outputs[MODELS[0]].values()], [gt, *outputs[MODELS[1]].values()]]
    projected = [[cloud @ camera for cloud in row] for row in panes]
    aggregate = np.concatenate([cloud for row in projected for cloud in row])
    span = np.ptp(aggregate, axis=0)
    center = (aggregate.max(axis=0) + aggregate.min(axis=0)) / 2
    raw_tree = cKDTree(raw)
    other_trees = {
        model: dict(zip(pair_seeds, (cKDTree(outputs[model][seed]) for seed in reversed(pair_seeds)), strict=True))
        for model in MODELS
    }

    fig, axes = plt.subplots(2, len(show_seeds) + 1, figsize=(12.8, 4.60) if show_all else (10.85, 5.7))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.16, top=0.77, hspace=0.50, wspace=0.15)
    category = CATEGORIES.get(case["taxonomy_id"], case["category"])
    example_label = "最大差异样例" if show_all else "中位样例"
    fig.text(0.09, 0.935, f"固定同一输入的{example_label} · {category}", fontsize=17, weight="bold")
    subtitle = f"{case['token']}  ·  按 {MODEL_NAMES[case['model']]} 的远区差异选例"
    if show_all:
        subtitle += "  ·  列标签为噪声种子，图下为 F@0.01"
    fig.text(0.09, 0.869, subtitle, color=MUTED, fontsize=9.1)
    for col, seed in enumerate(show_seeds, 1):
        title = (str(seed) if show_all else f"噪声种子 {seed}") + (" ∗" if seed in pair_seeds else "")
        axes[0, col].set_title(title, fontsize=10.5, weight="bold", pad=9)
    axes[0, 0].set_title("共用参照", fontsize=10.5, weight="bold", pad=9)
    reference_edge = axes[0, 0].get_position(original=True).x1
    predictions_edge = axes[0, 1].get_position(original=True).x0
    divider = (reference_edge + predictions_edge) / 2
    fig.add_artist(Line2D([divider, divider], [0.16, 0.81], color=GRID, lw=0.9, transform=fig.transFigure))
    for row_no, (model, cloud_row, projected_row) in enumerate(zip(MODELS, panes, projected, strict=True)):
        y = axes[row_no, 0].get_position(original=True).y0
        y_mid = y + axes[row_no, 0].get_position(original=True).height / 2
        fig.text(0.052, y_mid, MODEL_NAMES[model], weight="bold", ha="center", va="center", rotation=90)
        for col, (ax, points, converted) in enumerate(zip(axes[row_no], cloud_row, projected_row, strict=True)):
            far = nearest(raw_tree, points) > FAR_RADIUS if row_no > 0 or col > 0 else np.zeros(len(points), dtype=bool)
            colors = np.tile(to_rgb(GRAY), (len(points), 1))
            sizes = np.full(len(points), 0.69)
            colors[far] = to_rgb(FAR)
            if col == 0 and row_no == 0:
                colors[:] = to_rgb(BLUE)
                sizes[:] = 1.65
            if col:
                seed = show_seeds[col - 1]
                if seed in pair_seeds:
                    moved = far & (nearest(other_trees[model][seed], points) > COARSE_RADIUS)
                    colors[moved] = to_rgb(RUST)
                    sizes[moved] = 1.07
                metrics = scores[(case["token"], model, seed)]
                f_score, cd = float(metrics["f_at_0_01_percent"]), float(metrics["cd_l1_x1000"])
                label = f"{f_score:.1f}%" if show_all else f"F@0.01 {f_score:.1f}% · CD×10³ {cd:.2f}"
            else:
                label = f"{'原始观测' if row_no == 0 else '完整真值'} · {len(points):,} 点"
            point_panel(ax, converted, colors, sizes, center, span)
            x = ax.get_position(original=True).x0 + ax.get_position(original=True).width / 2
            fig.text(x, y - 0.017, label, fontsize=8.1, color=MUTED, ha="center", va="top")
    handles = [
        Line2D([], [], marker="o", color=GRAY, linestyle="", label="距原观测 ≤ 0.03"),
        Line2D([], [], marker="o", color=FAR, linestyle="", label="距原观测 > 0.03"),
        Line2D([], [], marker="o", color=RUST, linestyle="", label="远区点距另一带 ∗ 输出 > 0.02"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.020), ncol=len(handles), columnspacing=1.45, fontsize=8.4)
    fig.savefig(path, dpi=230, facecolor="white")
    plt.close(fig)
    return show_seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configure_style()
    objects = read_csv(args.evidence / "draw-per-object.csv")
    pairs = read_csv(args.evidence / "draw-pairs.csv")
    scores = {(row["token"], row["model"], int(row["noise_seed"])): row for row in read_csv(args.evidence / "draw-per-seed.csv")}
    object_scatter(objects, args.output / "pcn-ambiguity-draw-diversity.svg")
    examples = []
    for index, (role, case, pair) in enumerate(choose_examples(objects, pairs), 1):
        filename = f"pcn-ambiguity-draw-example-{index}.png"
        seeds = cloud_example(case, pair, scores, args.cases, args.output / filename, show_all=role == "maximum")
        examples.append({
            "figure": filename, "role": role, "token": case["token"], "selected_by_model": case["model"], "seeds_shown": seeds,
            "seeds_with_difference_coloring": [int(pair["noise_seed_a"]), int(pair["noise_seed_b"])],
            "mean_pair_far_over_0_02_fraction": float(case["mean_pair_far_over_0_02_fraction"]) if case["mean_pair_far_over_0_02_fraction"] else None,
        })
    with atomic_writer(args.evidence / "draw-figure-cases.json") as stream:
        json.dump({
            "selection": "Rank models and objects by mean far-region >0.02 disagreement, then mean pair CD and token. Select the maximum and the median-ranked object for that model. Mark the pair of its draws with the greatest far-region >0.02 disagreement with pair CD breaking ties. Show all eight draws for the maximum and the marked pair plus the earliest remaining draw for the median.",
            "examples": examples,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
