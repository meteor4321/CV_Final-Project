"""用多個 CPU 核心平行計分，每個工作處理一張影像的所有設定。"""

import os
import time

# 每個子程序只用一條執行緒，避免互搶 CPU。這些變數要在載入 NumPy 前設定才有效。
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from multiprocessing import get_context

import cv2
import numpy as np

from adaptive_canny import EdgeDetector
from boundary_eval import Matcher, load_image, load_truth, local_contrast

# 四核以下全部使用，超過四核時保留兩核給其他程式。
_CORES = os.cpu_count() or 2
WORKERS = _CORES if _CORES <= 4 else _CORES - 2


def parallel_map(function, jobs):
    """平行執行 function，依序回傳結果並顯示進度。"""
    results, step, start = [], max(1, len(jobs) // 10), time.time()

    with get_context("spawn").Pool(WORKERS) as pool:
        for result in pool.imap(function, jobs):
            results.append(result)

            if len(results) % step == 0:
                elapsed = time.time() - start
                remaining = elapsed / len(results) * (len(jobs) - len(results))
                print(
                    f"  {len(results)}/{len(jobs)}　已用 {elapsed:.0f} 秒，約剩 {remaining:.0f} 秒",
                    flush=True,
                )

    return results


def _contour_contrast(image_id):
    """一張開發集影像中，人工輪廓位置的局部對比度。"""
    contrast = local_contrast(load_image("trainval", image_id))

    # 多人標註同一點時只計一次。
    return contrast[np.any(load_truth("trainval", image_id), axis=0)]


def contour_contrast(ids):
    """彙整所有影像的人工輪廓局部對比度，用來估計低對比臨界值。"""
    return np.concatenate(parallel_map(_contour_contrast, ids))


def near_block_border(shape, block, reach=2):
    """標出距離區塊交界 reach 像素以內的位置。"""

    def axis(size):
        offset = np.arange(size) % block
        near = (offset < reach) | (offset >= block - reach)

        # 影像外框不算區塊交界。
        near[:reach] = False

        if size % block == 0:
            near[size - reach:] = False

        return near

    return axis(shape[0])[:, None] | axis(shape[1])[None, :]


def _evaluate_image(job):
    """計算一張影像在所有設定下的配對計數，形狀 (設定, 遮罩, 4)。"""
    split, image_id, configs, limit, border_block = job
    cv2.setNumThreads(1)

    image, truths = load_image(split, image_id), load_truth(split, image_id)
    masks = [np.ones(image.shape[:2], bool)]

    if limit is not None:
        masks.append(local_contrast(image) <= limit)

    if border_block is not None:
        masks.append(near_block_border(image.shape[:2], border_block))

    # 每種平滑強度的細化結果不同，各準備一組偵測器與配對器。
    stages = {}

    for sigma in {config.sigma for config in configs}:
        detector = EdgeDetector(image, sigma)
        stages[sigma] = detector, Matcher(detector.thin > 0, truths)

    cache, result = {}, []

    for config in configs:
        detector, matcher = stages[config.sigma]
        edges = detector.detect(config)

        # 不同設定可能得到相同的邊緣圖，配對結果可以重複使用。
        key = np.packbits(edges).tobytes()

        if key not in cache:
            cache[key] = matcher.count(edges, masks)

        result.append(cache[key])

    return np.array(result)


def evaluate(split, ids, configs, limit=None, border_block=None):
    """以最小成本配對計分，回傳形狀 (影像, 設定, 遮罩, 4)。

    遮罩依序為全圖、低對比區域、區塊交界。limit 或 border_block 為 None 時省略對應遮罩。
    """
    jobs = [(split, image_id, configs, limit, border_block) for image_id in ids]

    return np.stack(parallel_map(_evaluate_image, jobs))
