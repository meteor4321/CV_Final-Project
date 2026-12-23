"""輸出例圖，並分析門檻調高與調低的影響。

    python render_results.py                      畫 trainval 的 100075 與 80099
    python render_results.py test 253092 326025   畫指定的 test 影像
    python render_results.py diagnose             依門檻是否調高，分組計算 trainval 的召回率
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np

# 共用模組放在專案根目錄的 src。
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from adaptive_canny import METHODS, Config, EdgeDetector
from boundary_eval import Matcher, image_ids, load_image, load_truth, local_contrast, scores
from experiment_core import parallel_map
from run_experiment import FROZEN, OUT

plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans",
]

NAMES = {
    "fixed": "固定門檻",
    "global": "全圖自適應",
    "region": "區域自適應",
    "region_step": "區域自適應（無插值）",
}

# 配對成功、未配對、只有全圖自適應找到、只有區域自適應找到
HIT, EXTRA, MISS, GAIN = (0, 158, 115), (230, 159, 0), (213, 40, 40), (0, 114, 178)


def settings():
    """讀取四種方法的參數與低對比臨界值。"""
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))

    return {m: Config(**frozen["configs"][m]) for m in METHODS}, frozen["low_contrast_limit"]


def draw(shape, *layers):
    """在白底上依序畫出 (遮罩, 顏色)，線條加粗為 2 像素。"""
    canvas = np.full((*shape, 3), 255, np.uint8)

    for mask, color in layers:
        canvas[cv2.dilate(mask.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = color

    return canvas


def analyse(image_id, methods=METHODS, split="trainval"):
    """計算一張影像在各方法下的邊緣、配對結果與分數。"""
    configs, limit = settings()
    image, truths = load_image(split, image_id), load_truth(split, image_id)

    detector = EdgeDetector(image, configs["fixed"].sigma)
    matcher = Matcher(detector.thin > 0, truths)
    low = local_contrast(image) <= limit
    out = {}

    for method in methods:
        edges = detector.detect(configs[method])
        hits = list(matcher.match(edges))

        out[method] = {
            "edges": edges,
            "tp": np.any([h[0] for h in hits], axis=0),
            "found": [h[1] for h in hits],
            "score": np.stack(scores(matcher.count(edges, [np.ones_like(low), low])), -1),
        }

    return image, truths, detector, configs, low, out


def figures(image_id, split="trainval"):
    """畫出四種方法的邊緣圖，以及全圖自適應與區域自適應的差異圖。"""
    image, truths, detector, configs, low, out = analyse(image_id, split=split)
    shape, rgb = low.shape, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    every = np.any(truths, axis=0)

    # 第一張：輸入影像、人工輪廓與四種方法。
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), layout="constrained")
    panels = [
        (rgb, "輸入影像"),
        (draw(shape, (every, (0, 0, 0))), "人工輪廓（所有標註者）"),
    ]

    for method in METHODS:
        o = out[method]
        (p, r, f), (_, rl, _) = o["score"]
        panels.append((
            draw(shape, (o["edges"] & ~o["tp"], EXTRA), (o["tp"], HIT)),
            f"{NAMES[method]}\nP={p:.2f}  R={r:.2f}  F1={f:.2f}  低對比 R={rl:.2f}",
        ))

    for ax, (panel, title) in zip(axes.flat, panels):
        ax.imshow(panel)
        ax.set_title(title, fontsize=13)
        ax.axis("off")

    fig.suptitle(f"影像 {image_id}（{split}）　綠：配到人工輪廓　橘：未配對", fontsize=14)
    fig.savefig(OUT / f"{image_id}_methods.png", dpi=150)
    plt.close(fig)

    # 第二張：門檻比值與輪廓差異。任一位標註者的輪廓點被找到，就算找到。
    found = {m: np.any(out[m]["found"], axis=0) for m in ("global", "region")}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    axes[0].imshow(rgb)
    axes[0].set_title("輸入影像", fontsize=13)

    scale = detector.high_threshold(configs["region"]) / detector.high_threshold(configs["global"])
    shown = axes[1].imshow(scale, cmap="PuOr_r", vmin=0.25, vmax=1.75)
    axes[1].set_title("區域組門檻 ÷ 全圖組門檻", fontsize=13)
    fig.colorbar(shown, ax=axes[1], shrink=0.8)

    axes[2].imshow(draw(
        shape,
        (every, (205, 205, 205)),
        (found["region"] & ~found["global"], GAIN),
        (found["global"] & ~found["region"], MISS),
    ))
    axes[2].set_title("藍：只有區域組找回　紅：只有全圖組找回", fontsize=13)

    for ax in axes:
        ax.axis("off")

    fig.savefig(OUT / f"{image_id}_region_vs_global.png", dpi=150)
    plt.close(fig)
    print(image_id, {m: np.round(out[m]["score"], 3).tolist() for m in METHODS})


def _scale_groups(image_id):
    """把人工輪廓點依門檻是否調高、是否低對比分成四組，計算兩種方法找到的點數。

    每組回傳 [輪廓點總數, 全圖自適應找到的點數, 區域自適應找到的點數]。
    """
    image, truths, detector, configs, low, out = analyse(image_id, ("global", "region"))
    raised = (
        detector.high_threshold(configs["region"]) > detector.high_threshold(configs["global"])
    )
    groups = [~raised & low, ~raised & ~low, raised & low, raised & ~low]

    return [
        [
            sum(np.count_nonzero(t & g) for t in truths),
            *(sum(np.count_nonzero(h & g) for h in out[m]["found"]) for m in ("global", "region")),
        ]
        for g in groups
    ]


def diagnose():
    """彙整 trainval 的分組召回率，寫入 threshold_direction_recall.json。"""
    ids = image_ids("trainval")

    # 「門檻降低」包含門檻相同的位置。
    names = ("門檻降低、低對比", "門檻降低、其他", "門檻升高、低對比", "門檻升高、其他")
    parts = np.array(parallel_map(_scale_groups, ids))
    result = {}

    for label, table in (
        ("trainval", parts.sum(0)),
        ("80099", parts[ids.index("80099")]),
        ("100075", parts[ids.index("100075")]),
    ):
        result[label] = {
            n: {
                "gt_points": int(a),
                "recall_global": b / a if a else None,
                "recall_region": c / a if a else None,
            }
            for n, (a, b, c) in zip(names, table)
        }

    text = json.dumps(result, ensure_ascii=False, indent=2)
    (OUT / "threshold_direction_recall.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if sys.argv[1:] == ["diagnose"]:
        diagnose()

    elif sys.argv[1:2] == ["test"]:
        for image_id in sys.argv[2:]:
            figures(image_id, "test")

    else:
        for image_id in ("100075", "80099"):
            figures(image_id)
