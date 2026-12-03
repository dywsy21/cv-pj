"""Redraw the course report from its score tables and signed case coordinates."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
INK = "#172e39"
MUTED = "#516574"
GRID = "#dbe4e8"
BLUE = "#375a86"
TEAL = "#006c62"
RUST = "#b94f2c"
PALE = "#f5f8f9"
TEAL_PALE = "#ebf6f2"
TAXONOMIES = {
    "02691156": "飞机", "02933112": "柜体", "02958343": "汽车", "03001627": "椅子",
    "03636649": "灯具", "04256520": "沙发", "04379243": "桌子", "04530566": "船只",
}


def configure_style():
    available = {font.name for font in fontManager.ttflist}
    cjk = [name for name in ("FandolHei", "Noto Sans CJK SC", "Droid Sans Fallback", "PingFang SC", "Microsoft YaHei")
           if name in available]
    if not cjk:
        raise RuntimeError("Install a CJK sans-serif font, such as Noto Sans CJK SC or FandolHei")
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", *cjk],
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "svg.fonttype": "path",
        "svg.hashsalt": "pcn-course-report",
    })


def read_rows(evidence, name):
    with (evidence / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(fig, path):
    metadata = {"Date": None} if path.suffix == ".svg" else {}
    fig.savefig(path, dpi=300, facecolor="white", metadata=metadata)
    plt.close(fig)
    if path.suffix == ".svg":
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def pipeline(output):
    fig, ax = plt.subplots(figsize=(10.9, 2.1))
    fig.subplots_adjust(left=0.008, right=0.992, bottom=0.025, top=0.99)
    ax.set(xlim=(0, 12), ylim=(0, 2.4))
    ax.axis("off")
    stages = (
        ("残缺点云", "一张 XYZ 扫描", PALE, INK),
        ("四个冻结主干", "七份初始预测", PALE, INK),
        ("几何选择器", "逐点合成 Q", PALE, INK),
        ("E10 速度场", "四步得到 Q*", TEAL_PALE, TEAL),
        ("短程 B 速度场", "四步局部修正", TEAL_PALE, TEAL),
        ("MLS 与输出", "三次调整 · 16,384 点", PALE, INK),
    )
    lefts = np.array([0.14, 2.15, 4.16, 6.17, 8.18, 10.19])
    width = 1.67
    bottom = 0.32
    height = 1.02
    x_centers = lefts + width / 2
    for x, (title, detail, fill, accent) in zip(lefts, stages, strict=True):
        edge = "#a6c9c0" if accent == TEAL else GRID
        ax.add_patch(FancyBboxPatch((x, bottom), width, height,
                                   boxstyle="round,pad=0.035,rounding_size=0.12",
                                   facecolor=fill, edgecolor=edge, linewidth=1))
        ax.text(x + width / 2, bottom + 0.68, title, ha="center", va="center",
                color=accent, fontsize=12, weight="bold")
        ax.text(x + width / 2, bottom + 0.36, detail, ha="center", va="center",
                color=MUTED, fontsize=9)
    for left, right in zip(lefts[:-1], lefts[1:], strict=True):
        ax.add_patch(FancyArrowPatch((left + width + 0.05, bottom + height / 2),
                                     (right - 0.05, bottom + height / 2),
                                     arrowstyle="-|>", mutation_scale=11,
                                     shrinkA=0, shrinkB=0, color=MUTED, linewidth=1.0))
    ax.text(x_centers[3:5].mean(), 2.10, "共同条件 · 原扫描与五份参考点云",
            ha="center", va="center", color=TEAL, fontsize=10)
    ax.plot(x_centers[3:5], [1.80, 1.80], lw=1.0, color=TEAL)
    for x in x_centers[3:5]:
        ax.add_patch(FancyArrowPatch((x, 1.80), (x, bottom + height + 0.09),
                                     arrowstyle="-|>", mutation_scale=10, color=TEAL, linewidth=1.0))
    save(fig, output / "b17-pipeline.svg")


def centered_median(values, window):
    radius = window // 2
    return [float(np.median(values[max(0, i - radius):i + radius + 1])) for i in range(len(values))]


def training(evidence, output):
    rows = read_rows(evidence, "train-short-ab-s17.csv")
    records = [row for row in rows if row["arm"] == "B"]
    steps = [int(row["step"]) for row in records]
    losses = [float(row["total"]) for row in records]

    fig, ax = plt.subplots(figsize=(8.1, 2.45))
    fig.subplots_adjust(left=0.12, right=0.975, bottom=0.22, top=0.94)
    ax.scatter(steps, losses, s=22, color=TEAL, alpha=0.36, edgecolors="none", zorder=2)
    ax.plot(steps, centered_median(losses, 7), color=TEAL, lw=1.8)
    ax.set_xlabel("训练步数", labelpad=5)
    ax.set_ylabel("总损失", labelpad=7)
    ax.set_xticks([0, 320, 640, 960, 1280])
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=0.68)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.margins(x=0.025, y=0.12)
    save(fig, output / "training-loss.svg")


def category_effects(evidence, output):
    data = json.loads((evidence / "test-short-s17-paired.json").read_text())
    result = data["B_minus_Qstar"]["official"]
    values = result["by_taxonomy_delta"]
    intervals = result["bootstrap_95"]["by_taxonomy"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.65), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.16, top=0.89, wspace=0.15)
    keys = list(TAXONOMIES)
    labels = list(TAXONOMIES.values()) + ["八类宏平均"]
    y = np.arange(len(labels))
    for ax, (metric, title, unit, color) in zip(axes, (
        ("cd_l1_x1000", "ΔCD-L1 × 1,000", "负值表示距离降低", BLUE),
        ("f_at_0_01_percent", "ΔF@0.01（百分点）", "正值表示 F-score 提高", TEAL),
    ), strict=True):
        means = [values[key]["mean_across_seeds"][metric] for key in keys]
        ends = [intervals[key][metric] for key in keys]
        means += [result["category_macro_delta"]["mean_across_seeds"][metric]]
        ends += [result["bootstrap_95"]["category_macro"][metric]]
        ax.axhspan(7.5, 8.5, color=PALE)
        ax.axvline(0, color=MUTED, ls=(0, (3, 3)), lw=0.9)
        ax.hlines(y, [x["lower_95"] for x in ends], [x["upper_95"] for x in ends],
                  color=color, lw=1.5)
        ax.scatter(means[:-1], y[:-1], color=color, s=27, zorder=3)
        ax.scatter(means[-1], y[-1], color=color, s=43, marker="D", zorder=3)
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.set_xlabel(unit, labelpad=6)
        ax.set_ylim(8.6, -0.6)
        ax.set_yticks(y, labels=labels)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines["left"].set_visible(False)
        ax.margins(x=0.06)
    save(fig, output / "test-category-effects.svg")


def load_signed_clouds(case, root, roles):
    result = {}
    for role in roles:
        expected = case["arrays"][role]
        path = root / case["archive"] / case["group"] / f"{role}.npy"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Case coordinates differ from the signed file {path}")
            stream.seek(0)
            cloud = np.load(stream, allow_pickle=False)
        if (cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all()
                or (role != "raw" and len(cloud) != 16384) or not len(cloud)):
            raise ValueError(f"Invalid XYZ cloud {path}")
        result[role] = cloud
    return result


def fixed_camera():
    # Preserve PCN's Y-up frame and the camera from the archived test cases.
    azimuth, elevation = np.deg2rad([-62, 25])
    eye = np.array([np.cos(elevation) * np.cos(azimuth), np.sin(elevation),
                    np.cos(elevation) * np.sin(azimuth)])
    right = np.cross([0, 1, 0], eye)
    right /= np.linalg.norm(right)
    return np.stack((right, np.cross(eye, right), eye), axis=1)


def geometry(evidence, archive_root, output):
    cases = {case["group"]: case for case in json.loads((evidence / "qualitative-cases.json").read_text())}
    rows = (("lower-cd", "沙发（测试集）"), ("regressed", "灯具（验证集）"))
    roles = ("raw", "B", "gt")
    headers = ("残缺扫描", "B17 补全", "完整真值")
    colors = (BLUE, TEAL, "#6d7c86")
    camera = fixed_camera()

    fig, axes = plt.subplots(len(rows), len(roles), figsize=(9.0, 4.25))
    fig.subplots_adjust(left=0.06, right=0.96, bottom=0.12, top=0.885, hspace=0.46, wspace=0.12)
    for row_no, (group, label) in enumerate(rows):
        clouds = load_signed_clouds(cases[group], archive_root, roles)
        projected = {role: cloud @ camera for role, cloud in clouds.items()}
        combined = np.concatenate(list(projected.values()))
        span = np.ptp(combined, axis=0)
        center = (combined.max(axis=0) + combined.min(axis=0)) / 2
        # Mark misses in the GT panel with the same strict threshold used for recall.
        misses = cKDTree(clouds["B"]).query(clouds["gt"], k=1)[0] >= 0.01
        for col, (role, color, header) in enumerate(zip(roles, colors, headers, strict=True)):
            points = projected[role] - center
            order = np.argsort(points[:, 2], kind="stable")
            depth = np.clip(points[:, 2] / span[2] + 0.5, 0, 1)
            tone = (0.55 + 0.43 * depth)[:, None]
            base = np.tile(to_rgb(color), (len(points), 1))
            if role == "gt":
                base[misses] = to_rgb(RUST)
            tinted = 1 - tone * (1 - base)
            ax = axes[row_no, col]
            ax.scatter(points[order, 0], points[order, 1], color=tinted[order],
                       s=2.4 if role == "raw" else 0.48, edgecolors="none")
            ax.set(xlim=(-span[0] * 0.56, span[0] * 0.56), ylim=(-span[1] * 0.54, span[1] * 0.54))
            ax.set_aspect("equal")
            ax.axis("off")
            if row_no == 0:
                ax.set_title(header, fontsize=12, weight="bold", color=color, pad=17)
        below = axes[row_no, 0].get_position(original=True).y0
        fig.text(0.067, below - 0.028, label, weight="bold", va="center")
        if row_no + 1 < len(rows):
            fig.add_artist(Line2D([0.06, 0.96], [below - 0.067] * 2,
                                  transform=fig.transFigure, color=GRID, linewidth=0.75))
    save(fig, output / "completion-cases.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "docs/evidence")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures")
    parser.add_argument("--archive-root", type=Path,
                        help="workspace with the archived signed case arrays, required only to redraw the point clouds")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configure_style()
    pipeline(args.output)
    training(args.evidence, args.output)
    category_effects(args.evidence, args.output)
    if args.archive_root is not None:
        geometry(args.evidence, args.archive_root, args.output)


if __name__ == "__main__":
    main()
