"""四組門檻的選參與正式比較。

    python run_experiment.py tune       只用 trainval：低對比臨界值、掃描參數、凍結設定
    python run_experiment.py test       讀取凍結設定，在 test 200 張上比較四組
    python run_experiment.py trainval   同上，改在 trainval 上計算

選參規則（只看全圖 F1）：
1. 平滑強度 sigma 與低／高門檻比例由四組共用，兩者一起掃描，取固定、全圖、區域三組
   最佳 F1 的平均最高者，避免偏袒其中一組。
2. 區域組的區塊大小、百分位、係數範圍全部交叉組合掃描，每種組合都重掃 alpha 與 tau。
3. 在各組領先的設定附近，用更細的間距再掃一次。
4. 掃描用 GPU 近似配對；各組前兩名改用最小成本配對重算，再定案。
5. 無插值組沿用區域組參數，不另外調整。
"""

import csv
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from itertools import product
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

# 範圍依 15 張開發圖的快速檢查縮小：sigma 1、1.5 與 5 都較差，低／高門檻比例
# 影響很小，最佳高門檻隨 sigma 由 50 降到 20，最佳 alpha（P90）約 1.0 到 1.2。
SIGMAS = (2.0, 3.0, 4.0)
RATIOS = (0.4, 0.6)
HIGHS = (10, 20, 30, 40, 50, 60)
TAUS = (10, 40)

# 百分位不同，梯度尺度也不同，alpha 的掃描範圍跟著平移。
ALPHAS = {
    85: np.array([1.0, 1.2, 1.5, 1.8]),
    90: np.array([0.8, 1.0, 1.2, 1.4]),
    95: np.array([0.55, 0.7, 0.85, 1.0]),
}

BLOCKS = (16, 32, 64)
PERCENTILES = (85.0, 90.0, 95.0)

# 最後一種只調低、不調高門檻，用來檢查強梯度區塊漏掉輪廓的問題。
CLIPS = ((0.5, 1.5), (0.75, 1.25), (0.5, 1.0))

FINALISTS = 2


def grid(base):
    """一個方法的粗略掃描範圍。"""
    if base.method == "fixed":
        return [base.but(high=float(high)) for high in HIGHS]

    return [
        base.but(alpha=round(float(alpha), 3), tau=float(tau))
        for alpha in ALPHAS[int(base.percentile)]
        for tau in TAUS
    ]


def neighbours(config):
    """領先設定附近的細部範圍。"""
    if config.method == "fixed":
        return [config.but(high=config.high + step) for step in range(-10, 11, 5)
                if config.high + step > 0]

    return [
        config.but(alpha=round(config.alpha + d_alpha, 3), tau=config.tau + d_tau)
        for d_alpha in (-0.1, -0.05, 0.0, 0.05, 0.1)
        for d_tau in (-15, -5, 0, 5, 15)
        if config.tau + d_tau > 0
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

    def run(self, configs):
        """計算還沒掃過的設定，回傳這批設定中的最高 F1。"""
        fresh = [c for c in dict.fromkeys(configs) if c not in self.f1]

        if fresh:
            p, r, f = self.scanner.scores(fresh)
            self.f1.update(zip(fresh, f[:, 0]))
            self.save("greedy", fresh, p, r, f)

        return max(self.f1[c] for c in configs)

    def top(self, method, count, **shared):
        """某方法目前 F1 最高的幾個設定，可用 shared 限定共用參數。"""
        pool = [c for c in self.f1 if c.method == method
                and all(getattr(c, name) == value for name, value in shared.items())]

        return sorted(pool, key=self.f1.get, reverse=True)[:count]

    def save(self, matching, configs, p, r, f):
        for k, config in enumerate(configs):
            values = [f"{v:.5f}" for m in (0, 1) for v in (p[k, m], r[k, m], f[k, m])]
            self.writer.writerow([matching, *asdict(config).values(), *values])

        self.file.flush()


def describe(config):
    if config.method == "fixed":
        return f"fixed sigma={config.sigma} high={config.high:g} ratio={config.ratio}"

    text = (f"{config.method} sigma={config.sigma} alpha={config.alpha:g} tau={config.tau:g} "
            f"ratio={config.ratio} P{config.percentile:g}")

    if config.method == "global":
        return text

    return f"{text} block={config.block} clip=[{config.clip_low}, {config.clip_high}]"


def progress(done, total, start, text):
    elapsed = time.time() - start
    remaining = elapsed / done * (total - done)
    print(f"  {done}/{total}　已用 {elapsed:.0f} 秒，約剩 {remaining:.0f} 秒　{text}", flush=True)


def choose_shared(scan):
    """選出四組共用的 sigma 與低／高門檻比例。"""
    pairs = list(product(SIGMAS, RATIOS))
    means, start = {}, time.time()

    for done, (sigma, ratio) in enumerate(pairs, 1):
        best = [scan.run(grid(Config(m, sigma=sigma, ratio=ratio))) for m in TUNED]
        means[sigma, ratio] = np.mean(best)
        progress(done, len(pairs), start, f"sigma={sigma} ratio={ratio} "
                 + " ".join(f"{m}={v:.4f}" for m, v in zip(TUNED, best)))

    sigma, ratio = max(means, key=means.get)

    return {"sigma": sigma, "ratio": ratio}


def search_region(scan, shared):
    """區域組的區塊大小、百分位、係數範圍交叉掃描。"""
    combos = list(product(BLOCKS, PERCENTILES, CLIPS))
    start = time.time()

    for done, (block, percentile, (low, high)) in enumerate(combos, 1):
        best = scan.run(grid(Config("region", **shared, block=block, percentile=percentile,
                                    clip_low=low, clip_high=high)))

        if done % 6 == 0:
            progress(done, len(combos), start,
                     f"block={block} P{percentile:g} clip=[{low}, {high}] F1={best:.4f}")


def warn_if_on_edge(config):
    """最佳值落在搜尋範圍邊緣時提醒，代表範圍可能不夠寬。"""
    ranges = {"sigma": SIGMAS, "ratio": RATIOS}

    if config.method == "fixed":
        ranges["high"] = HIGHS
    else:
        ranges["alpha"] = np.round(ALPHAS[int(config.percentile)], 3)

    for name, values in ranges.items():
        value = getattr(config, name)

        if value <= min(values) or value >= max(values):
            print(f"注意：{config.method} 的 {name}={value} 在搜尋範圍邊緣", flush=True)


def tune():
    if FROZEN.exists():
        sys.exit(f"{FROZEN} 已存在。設定凍結後不應重新選參；要重來請先自行移走該檔。")

    # 只有選參需要 GPU，延後載入可避免 CPU 子程序也去初始化 GPU。
    from gpu_scan import BatchScanner, device_name

    OUT.mkdir(parents=True, exist_ok=True)
    ids = image_ids("trainval")
    print(f"裝置：{device_name()}　圖片：{len(ids)} 張", flush=True)

    print("\n準備 1／2：估計低對比臨界值", flush=True)
    limit = float(np.percentile(contour_contrast(ids), 25))
    print(f"低對比臨界值：{limit:g}", flush=True)

    print("\n準備 2／2：計算共用梯度並放進 GPU", flush=True)
    scan = Scan(BatchScanner("trainval", ids, limit, SIGMAS), OUT / "trainval_scan.csv")

    print("\n第 1 段：共用的平滑強度與門檻比例", flush=True)
    shared = choose_shared(scan)
    print(f"共用設定：{shared}", flush=True)

    print("\n第 2 段：區域組參數交叉掃描", flush=True)
    search_region(scan, shared)

    print("\n第 3 段：在領先設定附近細掃", flush=True)
    for config in scan.top("region", FINALISTS, **shared):
        scan.run(neighbours(config))

    # 全圖組與區域組用同一個百分位，差別才只剩「是否依位置調整」。
    percentile = scan.top("region", 1, **shared)[0].percentile
    scan.run(grid(Config("global", **shared, percentile=percentile)))
    limits = {"fixed": shared, "global": {**shared, "percentile": percentile},
              "region": {**shared, "percentile": percentile}}

    for method in ("fixed", "global"):
        scan.run(neighbours(scan.top(method, 1, **limits[method])[0]))

    # 決選：所有候選一起算，讓每張圖的共用步驟只做一次。
    finalists = [c for m in TUNED for c in scan.top(m, FINALISTS, **limits[m])]
    print(f"共掃描 {len(scan.f1)} 組設定", flush=True)
    print(f"\n第 4 段：用正式配對重算 {len(finalists)} 組決選設定", flush=True)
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
