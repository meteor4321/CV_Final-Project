"""CPU 平行計算：每個工作處理一張圖的所有設定，回傳可加總的計數。"""

import os
import time

# 每個子程序只用一條執行緒，避免互搶 CPU。必須在載入 NumPy 前設定。
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from multiprocessing import get_context

import cv2
import numpy as np

from adaptive_canny import EdgeDetector
from boundary_eval import Matcher, load_image, load_truth, local_contrast

# 個人電腦保留兩核給其他程式；Colab 免費版只有兩核，全部使用。
_CORES = os.cpu_count() or 2
WORKERS = _CORES if _CORES <= 4 else _CORES - 2


def parallel_map(function, jobs):
    """依序回傳各工作的結果，並定期顯示進度。"""
    results, step, start = [], max(1, len(jobs) // 10), time.time()

    with get_context("spawn").Pool(WORKERS) as pool:
        for result in pool.imap(function, jobs):
            results.append(result)

            if len(results) % step == 0:
                elapsed = time.time() - start
                remaining = elapsed / len(results) * (len(jobs) - len(results))
                print(f"  {len(results)}/{len(jobs)}　已用 {elapsed:.0f} 秒，約剩 {remaining:.0f} 秒", flush=True)

    return results


def _contour_contrast(image_id):
    contrast = local_contrast(load_image("trainval", image_id))

    # 同一張圖若有多人標同一點，只計一次。
    return contrast[np.any(load_truth("trainval", image_id), axis=0)]


def contour_contrast(ids):
    """所有人工輪廓位置的局部對比，用來估低對比臨界值。"""
    return np.concatenate(parallel_map(_contour_contrast, ids))


def near_block_border(shape, block, reach=2):
    """距離區塊交界 reach 像素以內的位置。"""

    def axis(size):
        offset = np.arange(size) % block
        near = (offset < reach) | (offset >= block - reach)
        near[:reach] = False                                   # 影像外框不是交界

        if size % block == 0:
            near[size - reach:] = False

        return near

    return axis(shape[0])[:, None] | axis(shape[1])[None, :]


def _evaluate_image(job):
    split, image_id, configs, limit, border_block = job
    cv2.setNumThreads(1)

    image, truths = load_image(split, image_id), load_truth(split, image_id)
    masks = [np.ones(image.shape[:2], bool)]

    if limit is not None:
        masks.append(local_contrast(image) <= limit)

    if border_block is not None:
        masks.append(near_block_border(image.shape[:2], border_block))

    # 平滑強度不同，細化結果就不同，因此每種 sigma 各準備一次。
    stages = {}

    for sigma in {config.sigma for config in configs}:
        detector = EdgeDetector(image, sigma)
        stages[sigma] = detector, Matcher(detector.thin > 0, truths)

    cache, result = {}, []

    for config in configs:
        detector, matcher = stages[config.sigma]
        edges = detector.detect(config)
        key = np.packbits(edges).tobytes()                     # 不同設定常得到相同邊緣圖

        if key not in cache:
            cache[key] = matcher.count(edges, masks)

        result.append(cache[key])

    return np.array(result)


def evaluate(split, ids, configs, limit=None, border_block=None):
    """正式配對。回傳 (圖, 設定, 遮罩, 4)，遮罩依序為全圖、低對比、區塊交界。"""
    jobs = [(split, image_id, configs, limit, border_block) for image_id in ids]

    return np.stack(parallel_map(_evaluate_image, jobs))
