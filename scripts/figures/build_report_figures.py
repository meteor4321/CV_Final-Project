"""產生報告中的 5 張圖，並印出圖中的主要數字。

    python scripts/figures/build_report_figures.py

使用 frozen_config.json 的參數。案例圖的計數會與 test_per_image.csv 核對。
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

# 共用模組放在專案根目錄的 src。
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_canny import Config, EdgeDetector
from boundary_eval import Matcher, load_image, load_truth, local_contrast

DATA = ROOT / "outputs" / "experiment"
OUT = ROOT / "outputs" / "report"

BLUE, ORANGE, GREEN, RED = "#0072B2", "#D55E00", "#009E73", "#D52828"
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
GIRAFFE, LYNX, BEAR = "253092", "326025", "100075"

# CVPR 單欄與雙欄的寬度（英吋）。
COLUMN, PAGE = 3.25, 6.875

plt.rcParams.update({
    "font.sans-serif": ["Microsoft JhengHei", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 7.5,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "savefig.dpi": 300,
    "axes.unicode_minus": False,
})


def settings():
    """讀取四種方法的參數與低對比臨界值。"""
    frozen = json.loads((DATA / "frozen_config.json").read_text(encoding="utf-8"))

    configs = {name: Config(**value) for name, value in frozen["configs"].items()}

    return configs, frozen["low_contrast_limit"]


def saved_counts():
    """讀取每張測試影像的配對計數。"""
    with open(DATA / "test_per_image.csv", encoding="utf-8") as file:
        return {
            (row["image_id"], row["method"], row["region"]):
            [int(row[key]) for key in ("tp_pred", "n_pred", "tp_gt", "n_gt")]
            for row in csv.DictReader(file)
        }


def rgb(image):
    """BGR 轉 RGB。"""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def paint(shape, *layers, thick=2):
    """在白底上依序畫出 (遮罩, 顏色)，線條加粗為 thick 像素。"""
    canvas = np.full((*shape, 3), 255, np.uint8)

    for mask, color in layers:
        value = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
        canvas[cv2.dilate(mask.astype(np.uint8), np.ones((thick, thick), np.uint8)) > 0] = value

    return canvas


def show(ax, panel, title=None, **options):
    """顯示影像並移除座標刻度。"""
    shown = ax.imshow(panel, **options)
    ax.set_xticks([])
    ax.set_yticks([])

    if title:
        ax.set_title(title, pad=3)

    return shown


def save(fig, name):
    """存成 PNG。"""
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------- 圖 1：門檻高低的影響 ----------

def threshold_sensitivity():
    """同一張影像在三種高門檻下的邊緣圖。"""
    configs, _ = settings()
    image = load_image("trainval", BEAR)
    detector = EdgeDetector(image, configs["fixed"].sigma)

    fig, axes = plt.subplots(2, 2, figsize=(COLUMN, 2.5), layout="constrained")
    show(axes[0, 0], rgb(image), "輸入影像")

    for ax, (name, high) in zip(axes.flat[1:], (("高門檻 60", 60), ("高門檻 40", 40), ("高門檻 15", 15))):
        edges = detector.detect(configs["fixed"].but(high=float(high)))
        show(ax, paint(edges.shape, (edges, INK)), name)
        print(f"圖 1 {name}：{np.count_nonzero(edges):,} 點")

    save(fig, "threshold_sensitivity")


# ---------- 圖 2：流程 ----------

def pipeline():
    """區域自適應的流程圖。"""
    configs, _ = settings()
    region = configs["region"]
    image = load_image("test", LYNX)
    detector = EdgeDetector(image, region.sigma)
    high = detector.high_threshold(region)

    thin = cv2.dilate(np.clip(detector.thin, 0, 90), np.ones((2, 2)))
    top = (
        (rgb(image), "輸入影像", {}),
        (np.clip(detector.magnitude, 0, 160), "Lab 彩色梯度", {"cmap": "gray"}),
        (thin, "非極大值抑制", {"cmap": "gray"}),
        (paint(high.shape, (detector.detect(region), INK)), "雙門檻連接後的邊緣圖", {}),
    )

    scale_colors = {"cmap": "cividis", "vmin": 0.5, "vmax": 1}
    bottom = (
        (detector.scale_map(region, False), "區塊縮放係數 $r_b$", scale_colors),
        (high, "插值後的高門檻 $T_H$", {"cmap": "cividis"}),
    )

    fig = plt.figure(figsize=(PAGE, 2.75))
    width, height, gap = 0.205, 0.342, 0.06

    def place(column, y, item):
        """在第 column 欄、高度 y 放一張圖。"""
        ax = fig.add_axes((column * (width + gap), y, width, height))
        panel, title, options = item
        shown = show(ax, panel, title, **options)
        return ax, shown

    axes = [place(i, 0.56, item)[0] for i, item in enumerate(top)]
    lower = [place(i + 1, 0.03, item) for i, item in enumerate(bottom)]

    def arrow(a, start, b, end):
        """從子圖 a 的 start 畫箭頭到子圖 b 的 end，座標以子圖寬高為單位。"""
        fig.add_artist(FancyArrowPatch(
            a.get_position().get_points()[0] + np.array(start) * a.get_position().size,
            b.get_position().get_points()[0] + np.array(end) * b.get_position().size,
            transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9,
            color=MUTED, linewidth=1.1,
        ))

    for left, right in zip(axes, axes[1:]):
        arrow(left, (1.02, 0.5), right, (-0.02, 0.5))

    arrow(axes[1], (0.5, -0.03), lower[0][0], (0.5, 1.17))
    arrow(lower[0][0], (1.02, 0.5), lower[1][0], (-0.02, 0.5))
    arrow(lower[1][0], (1.02, 0.5), axes[3], (0.5, -0.03))
    fig.text(0.0, 0.2, "下排：門檻估計\n（四種方法只有這裡不同）", va="center", color=INK)
    save(fig, "pipeline")

    t_global = detector.high_threshold(configs["global"])
    print(f"圖 2 區域高門檻：{high.min():.1f} 到 {high.max():.1f}，全圖 {t_global:.1f}")


# ---------- 圖 3：四種方法的高門檻 ----------

def threshold_maps():
    """四種方法在同一張影像上的高門檻。"""
    configs, _ = settings()
    detector = EdgeDetector(load_image("test", LYNX), configs["region"].sigma)
    names = (
        ("fixed", "固定門檻"),
        ("global", "全圖自適應"),
        ("region_step", "區域自適應（無插值）"),
        ("region", "區域自適應"),
    )

    fig, axes = plt.subplots(2, 2, figsize=(COLUMN, 2.35), layout="constrained")

    for ax, (method, title) in zip(axes.flat, names):
        high = np.broadcast_to(detector.high_threshold(configs[method]), detector.magnitude.shape)
        shown = show(ax, high, title, cmap="cividis", vmin=35, vmax=55)
        print(f"圖 3 {title}：{high.min():.1f} 到 {high.max():.1f}")

    bar = fig.colorbar(shown, ax=axes, shrink=0.8, aspect=25, ticks=(35, 40, 45, 50, 55))
    bar.set_label("高門檻")
    bar.outline.set_visible(False)
    save(fig, "threshold_maps")


# ---------- 圖 4：進步與退步案例 ----------

def analyse(image_id, configs, limit, saved):
    """計算一張測試影像的全圖自適應與區域自適應結果，並與 CSV 的計數核對。"""
    image, truths = load_image("test", image_id), load_truth("test", image_id)
    detector = EdgeDetector(image, configs["region"].sigma)
    matcher = Matcher(detector.thin > 0, truths)
    low = local_contrast(image) <= limit
    result = {}

    for method in ("global", "region"):
        edges = detector.detect(configs[method])
        counts = matcher.count(edges, [np.ones_like(low), low])

        for row, name in zip(counts, ("full", "low_contrast")):
            if row.tolist() != saved[image_id, method, name]:
                raise SystemExit(f"{image_id} {method} {name} 與 CSV 不同：{row.tolist()}")

        hits = list(matcher.match(edges))
        result[method] = {
            "edges": edges,
            "tp": np.any([h[0] for h in hits], axis=0),
            "found": [h[1] for h in hits],
        }

    t_region = np.broadcast_to(detector.high_threshold(configs["region"]), low.shape)
    ratio = t_region / detector.high_threshold(configs["global"])

    # 依門檻是否調高，分開統計低對比區域的變化。
    for name, area in (("調低或相同", ratio <= 1), ("調高", ratio > 1)):
        extra = [
            np.count_nonzero(r["edges"] & ~r["tp"] & low & area)
            for r in result.values()
        ]
        found = [
            sum(np.count_nonzero(f & low & area) for f in r["found"])
            for r in result.values()
        ]
        total = sum(np.count_nonzero(t & low & area) for t in truths)
        print(f"圖 4 {image_id} 門檻{name}：低對比未配對 {extra}，低對比找到 {found}／{total}")

    print(f"圖 4 {image_id} 比值 {ratio.min():.2f} 到 {ratio.max():.2f}")

    return image, truths, result, ratio


def cases():
    """進步與退步案例的比較圖。"""
    configs, limit = settings()
    saved = saved_counts()

    fig, axes = plt.subplots(
        2, 5, figsize=(PAGE, 3.35), layout="constrained",
        gridspec_kw={"height_ratios": (1.5, 0.667)},
    )
    titles = ("輸入影像", "全圖自適應", "區域自適應", "門檻比值（區域÷全圖）", "找到的輪廓差異")

    for row, image_id in zip(axes, (GIRAFFE, LYNX)):
        image, truths, result, ratio = analyse(image_id, configs, limit, saved)
        shape = ratio.shape
        found = {m: np.any(result[m]["found"], axis=0) for m in result}
        panels = [rgb(image)]
        panels += [
            paint(shape, (r["edges"] & ~r["tp"], ORANGE), (r["tp"], GREEN))
            for r in result.values()
        ]

        for ax, panel in zip(row, panels):
            show(ax, panel)

        shown = show(row[3], ratio, cmap="PuOr_r", vmin=0.6, vmax=1.4)
        show(row[4], paint(
            shape,
            (np.any(truths, axis=0), "#CDCDCD"),
            (found["region"] & ~found["global"], BLUE),
            (found["global"] & ~found["region"], RED),
            thick=3,
        ))

    for ax, title in zip(axes[0], titles):
        ax.set_title(title, pad=3)

    bar = fig.colorbar(shown, ax=axes, shrink=0.55, aspect=25, pad=0.01)
    bar.outline.set_visible(False)
    save(fig, "cases")


# ---------- 圖 5：原因分析 ----------

def causes():
    """門檻調高與調低的召回率，以及高門檻下限的影響。"""
    recall_file = DATA / "threshold_direction_recall.json"
    groups = json.loads(recall_file.read_text(encoding="utf-8"))["trainval"]
    configs, _ = settings()
    chosen = configs["region"]

    with open(DATA / "trainval_scan.csv", encoding="utf-8") as file:
        scan = list(csv.DictReader(file))

    keys = ("sigma", "ratio", "alpha", "percentile", "block", "clip_low", "clip_high")
    floor = sorted(
        (float(row["tau"]), 100 * float(row["P_low"]), 100 * float(row["R_low"]), 100 * float(row["F1"]))
        for row in scan
        if row["matching"] == "greedy" and row["method"] == "region"
        and all(np.isclose(float(row[key]), getattr(chosen, key)) for key in keys)
    )
    print("圖 5 高門檻下限（τ、低對比精確率、低對比召回率、全圖 F1）", floor)

    fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 1.95), layout="constrained")

    # (a) 依門檻是否調高分組。
    for shift, key, name, color in (
        (-0.2, "recall_global", "全圖自適應", BLUE),
        (0.2, "recall_region", "區域自適應", ORANGE),
    ):
        values = [100 * groups[g][key] for g in ("門檻降低、低對比", "門檻升高、低對比")]
        bars = left.bar(np.arange(2) + shift, values, 0.36, color=color, label=name)
        left.bar_label(bars, fmt="%.1f", padding=1, fontsize=6.5)

    left.set_xticks((0, 1), ("門檻\n沒有調高", "門檻\n調高"))
    left.set_ylim(0, 58)
    left.set_title("(a) 低對比召回率（%）")
    left.legend(
        frameon=False, fontsize=6.5, loc="upper left",
        handlelength=1, borderpad=0, labelspacing=0.2,
    )

    # (b) 只改變高門檻下限。
    tau, precision, recall, _ = zip(*floor)

    for values, name, color, marker, offset in (
        (precision, "精確率", BLUE, "o", (0, -11)),
        (recall, "召回率", ORANGE, "s", (4, 5)),
    ):
        right.plot(tau, values, color=color, marker=marker, markersize=3.5, linewidth=1.4)
        right.annotate(
            name, (tau[3], values[3]), xytext=offset, textcoords="offset points", fontsize=7,
        )

    right.axvline(chosen.tau, color=MUTED, linewidth=0.7, linestyle=":")
    right.annotate(
        "選定值 35", (chosen.tau, 84), xytext=(3, 0), textcoords="offset points",
        fontsize=6.5, color=MUTED,
    )
    right.set_xticks((25, 35, 45, 55))
    right.set_ylim(0, 90)
    right.set_xlabel("高門檻下限 $\\tau$", labelpad=1)
    right.set_title("(b) 低對比分數（%）")

    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, width=0.5)

    save(fig, "causes")

    parameter_table(scan)


def parameter_table(scan):
    """印出報告表 4 下半部：各參數值在粗略掃描中的最佳結果。"""
    # 只取所有設定都掃描過的 alpha 與 tau。
    grid = {
        85.0: (1.0, 1.2, 1.5, 1.8),
        90.0: (0.8, 1.0, 1.2, 1.4),
        95.0: (0.55, 0.7, 0.85, 1.0),
    }
    coarse = [
        row for row in scan
        if row["matching"] == "greedy" and row["method"] == "region"
        and row["sigma"] == "3.0" and row["ratio"] == "0.4" and row["tau"] in ("10.0", "40.0")
        and any(np.isclose(float(row["alpha"]), a) for a in grid[float(row["percentile"])])
    ]
    print(f"粗略掃描 {len(coarse)} 組")

    for fields in (("block",), ("percentile",), ("clip_low", "clip_high")):
        for value in sorted({tuple(row[f] for f in fields) for row in coarse}):
            pool = [row for row in coarse if tuple(row[f] for f in fields) == value]
            best = max(pool, key=lambda row: float(row["F1"]))
            result = {k: round(100 * float(best[k]), 1) for k in ("F1", "P_low", "R_low")}
            print(f"表 4 {'／'.join(fields)} = {'／'.join(value)}：{result}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)

    for build in (threshold_sensitivity, pipeline, threshold_maps, cases, causes):
        build()
