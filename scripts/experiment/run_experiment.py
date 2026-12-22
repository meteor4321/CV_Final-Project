"""四組門檻的選參與正式比較。

    python run_experiment.py tune       只用 trainval：低對比上限、掃描參數、凍結設定
    python run_experiment.py test       讀取凍結設定，在 test 200 張上比較四組
    python run_experiment.py trainval   同上，改在 trainval 上計算

選參規則（只看全圖 F1）：
1. 以初值（32x32、P90、[0.5, 1.5]）掃描。低／高門檻比例取固定、全圖、區域三組
   最佳 F1 的平均最高者，四組共用。
2. 區塊大小、百分位、係數範圍一次改一項，每次都重掃 alpha 與 tau，各取最佳值。
3. 把各項最佳值合併後重掃，與初值相比，取 F1 較高者。
4. 掃描用 GPU 近似配對；各組前三名改用最小成本配對重算，再定案。
5. 無插值組沿用區域組參數，不另外調整。
"""

import csv
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import scipy

# 共用模組放在專案根目錄的 src。
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from adaptive_canny import METHODS, Config
from boundary_eval import FIELDS, MAX_DIST, ROOT, image_ids, scores
from experiment_core import contour_contrast, evaluate

OUT = ROOT / "outputs" / "experiment"
FROZEN = OUT / "frozen_config.json"
MASKS = ("full", "low_contrast", "block_border")
TUNED = ("fixed", "global", "region")

# ---------- 搜尋範圍 ----------

RATIOS = (0.3, 0.4, 0.5)
HIGHS = tuple(range(60, 201, 10))
TAUS = (20, 40, 60, 80, 100)

# 百分位不同，梯度尺度也不同，alpha 的掃描範圍跟著平移。
ALPHAS = {
    85: np.arange(1.2, 3.01, 0.2),
    90: np.arange(1.0, 2.21, 0.1),
    95: np.arange(0.6, 1.51, 0.1),
}

VARIANTS = {
    "block": ({"block": 16}, {"block": 64}),
    "percentile": ({"percentile": 85.0}, {"percentile": 95.0}),
    "clip": ({"clip_low": 0.75, "clip_high": 1.25}, {"clip_low": 0.25, "clip_high": 1.75}),
}

FINALISTS = 3


def grid(base):
    """一個方法要掃描的所有設定。"""
    if base.method == "fixed":
        return [base.but(high=float(high)) for high in HIGHS]

    return [
        base.but(alpha=round(float(alpha), 3), tau=float(tau))
        for alpha in ALPHAS[int(base.percentile)]
        for tau in TAUS
    ]


# ---------- 選參 ----------

class Scan:
    """執行掃描、寫入 CSV，並記住每個設定的全圖 F1。"""

    def __init__(self, scanner, path):
        self.scanner, self.f1 = scanner, {}
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["matching", *Config.__dataclass_fields__,
                              "P", "R", "F1", "P_low", "R_low", "F1_low"])

    def best(self, base):
        """掃描 base 的整個範圍，回傳最高 F1。"""
        start = time.time()
        configs = grid(base)
        p, r, f = self.scanner.scores(configs)

        self.f1.update(zip(configs, f[:, 0]))
        self.save("greedy", configs, p, r, f)

        top = int(np.argmax(f[:, 0]))
        print(f"  {len(configs)} 組，{time.time() - start:.0f} 秒，"
              f"最佳 F1={f[top, 0]:.4f}　{describe(configs[top])}", flush=True)

        return f[top, 0]

    def save(self, matching, configs, p, r, f):
        for k, config in enumerate(configs):
            values = [f"{v:.5f}" for m in (0, 1) for v in (p[k, m], r[k, m], f[k, m])]
            self.writer.writerow([matching, *asdict(config).values(), *values])

        self.file.flush()


def describe(config):
    if config.method == "fixed":
        return f"fixed high={config.high:g} ratio={config.ratio}"

    text = f"{config.method} alpha={config.alpha:g} tau={config.tau:g} ratio={config.ratio} P{config.percentile:g}"

    if config.method == "global":
        return text

    return f"{text} block={config.block} clip=[{config.clip_low}, {config.clip_high}]"


def choose_ratio(scan):
    """三組最佳 F1 平均最高的低／高門檻比例，避免偏袒其中一組。"""
    means = {}

    for ratio in RATIOS:
        print(f"低／高門檻比例 {ratio}", flush=True)
        means[ratio] = np.mean([scan.best(Config(m, ratio=ratio)) for m in TUNED])

    return max(means, key=means.get)


def choose_region(scan, ratio):
    """一次改一項，再把各項最佳值合併，與初值比較。"""
    initial = Config("region")                                 # 其他項維持初值，比例為 0.4
    initial_f1 = max(scan.f1[c] for c in grid(initial))
    chosen = {}

    for name, options in VARIANTS.items():
        print(f"區域組改變 {name}", flush=True)
        trials = [({}, initial_f1)]
        trials += [(change, scan.best(initial.but(**change))) for change in options]
        chosen.update(max(trials, key=lambda trial: trial[1])[0])

    start = Config("region", ratio=ratio)

    if not chosen:
        return start

    print(f"區域組合併 {chosen}", flush=True)
    merged = start.but(**chosen)
    better = scan.best(merged) > max(scan.f1[c] for c in grid(start))

    return merged if better else start


def warn_if_on_edge(config):
    """最佳值落在搜尋範圍邊緣時提醒，代表範圍可能不夠寬。"""
    ranges = (
        {"high": HIGHS} if config.method == "fixed"
        else {"alpha": np.round(ALPHAS[int(config.percentile)], 3), "tau": TAUS}
    )

    for name, values in ranges.items():
        if getattr(config, name) in (min(values), max(values)):
            print(f"注意：{config.method} 的 {name}={getattr(config, name)} 在搜尋範圍邊緣", flush=True)


def tune():
    if FROZEN.exists():
        sys.exit(f"{FROZEN} 已存在。設定凍結後不應重新選參；要重來請先自行移走該檔。")

    # 只有選參需要 GPU，延後載入可避免 CPU 子程序也去初始化 GPU。
    from gpu_scan import BatchScanner, device_name

    OUT.mkdir(parents=True, exist_ok=True)
    ids = image_ids("trainval")
    print(f"裝置：{device_name()}　圖片：{len(ids)} 張", flush=True)

    limit = float(np.percentile(contour_contrast(ids), 25))
    print(f"低對比上限：{limit:g}", flush=True)

    scan = Scan(BatchScanner("trainval", ids, limit), OUT / "trainval_scan.csv")
    ratio = choose_ratio(scan)
    print(f"共用比例：{ratio}", flush=True)

    region = choose_region(scan, ratio)
    bases = {
        "fixed": Config("fixed", ratio=ratio),
        "global": Config("global", ratio=ratio, percentile=region.percentile),
        "region": region,
    }

    if region.percentile != Config("global").percentile:
        print("全圖組改用相同百分位", flush=True)
        scan.best(bases["global"])

    # 決選：所有候選一起算，讓每張圖的共用步驟只做一次。
    finalists = [
        config
        for base in bases.values()
        for config in sorted(grid(base), key=scan.f1.get, reverse=True)[:FINALISTS]
    ]
    print(f"用正式配對重算 {len(finalists)} 組決選設定", flush=True)
    p, r, f = scores(evaluate("trainval", ids, finalists, limit).sum(0))
    scan.save("exact", finalists, p, r, f)

    final = {}
    for method in TUNED:
        k = max((k for k, c in enumerate(finalists) if c.method == method), key=lambda k: f[k, 0])
        final[method] = finalists[k]
        print(f"定案 F1={f[k, 0]:.4f}　{describe(finalists[k])}", flush=True)
        warn_if_on_edge(finalists[k])

    final["region_step"] = final["region"].but(method="region_step")

    FROZEN.write_text(json.dumps({
        "low_contrast_limit": limit,
        "contrast_window": 15,
        "max_dist": MAX_DIST,
        "selected_on": "trainval (300 images), full-image F1",
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "scan_device": device_name(),
        "environment": environment(),
        "configs": {m: asdict(final[m]) for m in METHODS},
    }, indent=2), encoding="utf-8")
    print(f"已凍結：{FROZEN}", flush=True)


# ---------- 正式比較 ----------

def environment():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)

    return {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "git_commit": commit.stdout.strip(),
    }


def bootstrap(counts, repeats=2000, seed=327):
    """以圖為單位重抽樣，估計分數差異的不確定範圍。形狀 (repeats, 組, 遮罩, 3)。"""
    rng = np.random.default_rng(seed)
    n = len(counts)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=repeats)

    return np.stack(scores(np.tensordot(weights, counts, axes=(1, 0))), axis=-1)


def save_per_image(path, ids, counts):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "method", "region", *FIELDS])
        writer.writerows(
            [image_id, method, mask, *counts[i, j, k]]
            for i, image_id in enumerate(ids)
            for j, method in enumerate(METHODS)
            for k, mask in enumerate(MASKS)
        )


def compare(split):
    if not FROZEN.exists():
        sys.exit("還沒有凍結設定，請先執行 tune。")

    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    configs = [Config(**frozen["configs"][m]) for m in METHODS]
    ids = image_ids(split)
    print(f"{split}：{len(ids)} 張，四組正式配對", flush=True)

    counts = evaluate(split, ids, configs, frozen["low_contrast_limit"],
                      border_block=configs[METHODS.index("region")].block)
    save_per_image(OUT / f"{split}_per_image.csv", ids, counts)

    total = counts.sum(0)
    table = np.stack(scores(total), axis=-1)
    samples = bootstrap(counts)

    results = {
        method: {
            mask: {
                **dict(zip(("P", "R", "F1"), map(float, table[j, k]))),
                "unmatched_pred": int(total[j, k, 1] - total[j, k, 0]),
                **dict(zip(FIELDS, map(int, total[j, k]))),
            }
            for k, mask in enumerate(MASKS)
        }
        for j, method in enumerate(METHODS)
    }

    # 相鄰兩組只差一項設計，差值附 95% 區間。
    differences = {
        f"{METHODS[a]} - {METHODS[b]}": {
            mask: {
                name: {
                    "diff": float(table[a, k, s] - table[b, k, s]),
                    "ci95": np.percentile(samples[:, a, k, s] - samples[:, b, k, s],
                                          [2.5, 97.5]).tolist(),
                }
                for s, name in enumerate(("P", "R", "F1"))
            }
            for k, mask in enumerate(MASKS)
        }
        for a, b in ((1, 0), (2, 1), (2, 3))
    }

    (OUT / f"{split}_summary.json").write_text(json.dumps({
        "split": split,
        "images": len(ids),
        "low_contrast_limit": frozen["low_contrast_limit"],
        "environment": environment(),
        "results": results,
        "differences": differences,
    }, indent=2), encoding="utf-8")

    for k, mask in enumerate(MASKS):
        print(f"\n[{mask}]")
        for j, method in enumerate(METHODS):
            p, r, f = table[j, k]
            print(f"  {method:12s} P={p:.4f}  R={r:.4f}  F1={f:.4f}  "
                  f"未配對={total[j, k, 1] - total[j, k, 0]}")

    print("\n差值（95% 區間）")
    for pair, by_mask in differences.items():
        for mask in MASKS[:2]:
            text = "  ".join(f"{name} {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"
                             for name, v in by_mask[mask].items())
            print(f"  {pair:22s} {mask:13s} {text}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""

    if command == "tune":
        tune()

    elif command in ("trainval", "test"):
        compare(command)

    else:
        sys.exit(__doc__)
