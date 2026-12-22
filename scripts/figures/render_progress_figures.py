"""Render the two report figures from the recorded BSDS500 baseline run."""

import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy.io import loadmat

# 共用模組放在專案根目錄的 src。
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from color_edges import detect_edges

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "outputs" / "baseline" / "100075"
# Exclusive right and bottom bounds in the original 481 × 321 image.
REGIONS = (
    ("A", "Chin and right foreleg", "#e63342", (43, 157, 182, 303)),
    ("B", "Hind leg", "#00c2de", (251, 148, 363, 287)),
)


def show_panel(ax, pixels, title=None):
    ax.imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=11, pad=7)


def main():
    config = json.loads((RUN_DIR / "run_config.json").read_text(encoding="utf-8"))
    dataset = ROOT / "Dataset_BSDS500"
    image = cv2.imread(str(dataset / config["image"]))
    if image is None:
        raise FileNotFoundError(dataset / config["image"])
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    annotations = loadmat(dataset / config["annotation"], simplify_cells=True)["groundTruth"]
    human = np.asarray(annotations[config["color_comparison"]["annotation_index"] - 1]["Boundaries"], dtype=bool)

    preprocessing = config["preprocessing"]
    canny = config["canny"]
    cases = {"grayscale": {**canny, "edge_pixels": config["edge_pixels"]}, **config["color_methods"]}
    maps = {}
    for name in ("grayscale", "channel_union", "di_zenzo", "di_zenzo_lab"):
        case = cases[name]
        maps[name] = detect_edges(
            image, name, (case["low_threshold"], case["high_threshold"]),
            gaussian_kernel=tuple(preprocessing["gaussian_kernel"]),
            gaussian_sigma=preprocessing["gaussian_sigma_x"],
            sobel_aperture=canny["sobel_aperture"],
            l2_gradient=canny["l2_gradient"],
        ) > 0
        if maps[name].sum() != case["edge_pixels"]:
            raise ValueError(f"{name} did not reproduce the recorded baseline edge count")

    fig, axes = plt.subplots(1, 4, figsize=(10, 2.12), layout="constrained")
    for ax, (title, pixels) in zip(axes, (
        ("Original", rgb), ("Grayscale Canny", maps["grayscale"]),
        ("RGB channel union", maps["channel_union"]), ("Human annotation", human),
    )):
        show_panel(ax, pixels, title)
    for letter, _, color, (left, top, right, bottom) in REGIONS:
        axes[0].add_patch(Rectangle((left - 0.5, top - 0.5), right - left, bottom - top,
                                    fill=False, edgecolor=color, linewidth=1.35))
        axes[0].text(left + 3, top + 3, letter, color="black", weight="bold", fontsize=9,
                     va="top", bbox={"facecolor": color, "edgecolor": "none", "pad": 1.5})
    fig.savefig(RUN_DIR / "report_figure_2.png", dpi=240)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 6.25), layout="constrained")
    grid = fig.add_gridspec(4, 4, height_ratios=(0.22, 3, 0.22, 3))
    panels = (
        ("RGB channel union", maps["channel_union"]), ("BGR Di Zenzo", maps["di_zenzo"]),
        ("Lab Di Zenzo", maps["di_zenzo_lab"]), ("Human annotation", human),
    )
    for row, (letter, region, color, (left, top, right, bottom)) in enumerate(REGIONS):
        label = fig.add_subplot(grid[2 * row, :])
        label.set_axis_off()
        label.text(0, 0.5, letter, color="black", weight="bold", fontsize=10,
                   va="center", bbox={"facecolor": color, "edgecolor": "none", "pad": 2})
        label.text(0.027, 0.5, region, fontsize=10, weight="bold", va="center")
        for column, (title, pixels) in enumerate(panels):
            ax = fig.add_subplot(grid[2 * row + 1, column])
            show_panel(ax, pixels[top:bottom, left:right], title if row == 0 else None)
            if letter == "B" and column == 2:
                ax.annotate("", xy=(81, 117), xytext=(87, 91), arrowprops={
                    "arrowstyle": "-|>", "color": "#65da9a", "lw": 1.6,
                })
            if letter == "B" and column == 3:
                ax.annotate("", xy=(100, 96), xytext=(82, 75), arrowprops={
                    "arrowstyle": "-|>", "color": "#ffc15c", "lw": 1.6,
                })
    fig.savefig(RUN_DIR / "report_figure_3.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
