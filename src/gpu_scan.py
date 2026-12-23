"""在 GPU 上一次處理整批影像，用來快速篩選參數。

有 CuPy 時使用 GPU，否則改用 NumPy 在 CPU 執行。篩選採用貪婪配對，依距離由近到遠
依序配對；最終分數由 boundary_eval.Matcher 的最小成本配對計算。
"""

import numpy as np

from adaptive_canny import EPSILON, EdgeDetector, interpolation_weights
from boundary_eval import MAX_DIST, load_image, load_truth, local_contrast, scores
from experiment_core import parallel_map

try:
    import cupy as xp
    from cupyx.scipy.ndimage import label

    xp.cuda.runtime.getDeviceCount()
    ON_GPU = True

# 沒有安裝 CuPy，或找不到 GPU。
except Exception:
    import numpy as xp
    from scipy.ndimage import label

    ON_GPU = False


# 一個 uint64 整數存放 64 張二值圖的同一個像素。
WORD = 64

# 八方向連接，只在同一張影像內進行。
STRUCTURE = np.zeros((3, 3, 3), int)
STRUCTURE[1] = 1


def device_name():
    """目前使用的運算裝置名稱。"""
    if not ON_GPU:
        return "CPU (NumPy)"

    return xp.cuda.runtime.getDeviceProperties(0)["name"].decode()


# ---------- 位元打包 ----------

def pack(maps, owner):
    """把 maps[owner] 的二值圖每 64 張壓成一張 uint64 圖。"""
    words = xp.zeros((-(-len(owner) // WORD), *maps.shape[1:]), xp.uint64)

    for bit in range(min(WORD, len(owner))):
        layer = maps[owner[bit::WORD]].astype(xp.uint64)
        words[:len(layer)] |= layer << xp.uint64(bit)

    return words


def any_by_image(words, owner, images):
    """還原打包的二值圖，並把同一張影像的各標註者結果取聯集。"""
    result = xp.zeros((images, *words.shape[1:]), bool)

    # 同一影像的標註者編號相鄰且少於 64 位，所以同一個位元層中每張影像最多出現一次。
    for bit in range(min(WORD, len(owner))):
        index = owner[bit::WORD]
        layer = (words[:len(index)] >> xp.uint64(bit)) & xp.uint64(1)
        result[index] |= layer.astype(bool)

    return result


def popcount(words):
    """計算所有整數中位元 1 的總數，依序合併相鄰的 2、4、8 個位元。"""
    m1, m2, m4 = (
        xp.uint64(v)
        for v in (0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F)
    )

    x = words - ((words >> xp.uint64(1)) & m1)
    x = (x & m2) + ((x >> xp.uint64(2)) & m2)
    x = (x + (x >> xp.uint64(4))) & m4
    x = (x * xp.uint64(0x0101010101010101)) >> xp.uint64(56)

    return int(x.sum())


# ---------- 批次配對 ----------

def offsets_by_distance(height, width):
    """容許距離內的所有位移，由近到遠排列。"""
    radius = MAX_DIST * np.hypot(height, width)
    r = int(radius)

    inside = [
        (np.hypot(dy, dx), dy, dx)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if np.hypot(dy, dx) <= radius
    ]

    return [(dy, dx) for _, dy, dx in sorted(inside)]


def greedy_match(pred, truth):
    """由近到遠做一對一配對，回傳配到的預測點與人工點，皆為打包格式。

    固定一個位移時，每個預測點只對應一個人工點，因此整張影像可以同時處理。
    """
    height, width = pred.shape[1:]
    free_pred, free_truth = pred.copy(), truth.copy()

    for dy, dx in offsets_by_distance(height, width):
        # 取出位移後重疊的範圍；p、t 是檢視，修改時會直接更新原陣列。
        p = free_pred[:, max(0, -dy):height - max(0, dy), max(0, -dx):width - max(0, dx)]
        t = free_truth[:, max(0, dy):height - max(0, -dy), max(0, dx):width - max(0, -dx)]

        matched = p & t
        p ^= matched
        t ^= matched

    return pred ^ free_pred, truth ^ free_truth


# ---------- 批次邊緣偵測 ----------

def _prepare(job):
    """在 CPU 準備一張影像的梯度、細化結果、低對比遮罩與人工輪廓。"""
    split, image_id, limit, sigmas = job
    image = load_image(split, image_id)
    detectors = [EdgeDetector(image, sigma) for sigma in sigmas]

    return (
        np.stack([d.magnitude for d in detectors]).astype(np.float32),
        np.stack([d.thin for d in detectors]).astype(np.float32),
        local_contrast(image) <= limit,
        np.stack(load_truth(split, image_id)),
    )


class ImageBatch:
    """尺寸相同的一批影像。"""

    def __init__(self, items, sigmas):
        magnitude, thin, low, truths = zip(*items)

        # 以 sigma 為鍵，各存一批梯度與細化結果。
        self.magnitude = dict(zip(sigmas, xp.asarray(np.stack(magnitude, axis=1))))
        self.thin = dict(zip(sigmas, xp.asarray(np.stack(thin, axis=1))))
        self.low = xp.asarray(np.stack(low))

        # owner[a] 是第 a 份標註所屬的影像編號。
        self.owner = xp.asarray(np.repeat(np.arange(len(items)), [len(t) for t in truths]))
        maps = xp.asarray(np.concatenate(truths))
        self.truth = pack(maps, xp.arange(len(maps)))
        self.low_words = pack(self.low, self.owner)
        self.n_truth = popcount(self.truth), popcount(self.truth & self.low_words)

        self._global, self._blocks = {}, {}

    def q_global(self, sigma, percentile):
        """各影像的全圖梯度百分位數。"""
        if (sigma, percentile) not in self._global:
            magnitude = self.magnitude[sigma]
            flat = magnitude.reshape(len(magnitude), -1)
            self._global[sigma, percentile] = xp.percentile(flat, percentile, axis=1)

        return self._global[sigma, percentile]

    def q_blocks(self, sigma, block, percentile):
        """各影像各區塊的梯度百分位數，形狀 (影像, 列, 行)。"""
        key = sigma, block, percentile

        if key not in self._blocks:
            magnitude = self.magnitude[sigma]
            count, height, width = magnitude.shape

            rows = [
                xp.stack([
                    xp.percentile(
                        magnitude[:, y:y + block, x:x + block].reshape(count, -1),
                        percentile, axis=1,
                    )
                    for x in range(0, width, block)
                ], axis=1)
                for y in range(0, height, block)
            ]
            self._blocks[key] = xp.stack(rows, axis=1)

        return self._blocks[key]

    def high_threshold(self, config):
        """各影像的高門檻，公式與 adaptive_canny.EdgeDetector 相同。"""
        if config.method == "fixed":
            return config.high

        q = self.q_global(config.sigma, config.percentile)[:, None, None]
        t_global = xp.maximum(config.alpha * q, config.tau)

        if config.method == "global":
            return t_global

        q_blocks = self.q_blocks(config.sigma, config.block, config.percentile)
        ratio = xp.clip(q_blocks / xp.maximum(q, EPSILON), config.clip_low, config.clip_high)
        wy, wx = (
            xp.asarray(interpolation_weights(size, config.block))
            for size in self.low.shape[1:]
        )

        return xp.maximum(t_global * (wy @ ratio @ wx.T), config.tau)

    def detect(self, config):
        """回傳整批影像的邊緣布林圖。"""
        high = self.high_threshold(config)
        thin = self.thin[config.sigma]
        candidate = (thin > config.ratio * high) & (thin > 0)
        strong = candidate & (thin > high)

        labels, count = label(candidate, structure=STRUCTURE)
        keep = xp.zeros(int(count) + 1, bool)
        keep[labels[strong]] = True

        return keep[labels] & candidate

    def count(self, config):
        """回傳全圖與低對比區域的配對計數，形狀 (2, 4)，欄位見 boundary_eval.FIELDS。"""
        edges = self.detect(config)
        hit_pred, hit_truth = greedy_match(pack(edges, self.owner), self.truth)
        any_hit = any_by_image(hit_pred, self.owner, len(edges))

        return np.array([
            [int(any_hit.sum()), int(edges.sum()), popcount(hit_truth), self.n_truth[0]],
            [
                int((any_hit & self.low).sum()), int((edges & self.low).sum()),
                popcount(hit_truth & self.low_words), self.n_truth[1],
            ],
        ])


class BatchScanner:
    """參數掃描器。資料只載入 GPU 一次，每組參數只重算門檻、連接與配對。"""

    def __init__(self, split, ids, limit, sigmas=(1.0,)):
        jobs = [(split, image_id, limit, sigmas) for image_id in ids]

        items = parallel_map(_prepare, jobs)

        # BSDS500 有橫式與直式兩種尺寸，分成兩批處理。
        shapes = sorted({item[2].shape for item in items})
        self.batches = [
            ImageBatch([item for item in items if item[2].shape == shape], sigmas)
            for shape in shapes
        ]

    def scores(self, configs):
        """回傳精確率、召回率與 F1，形狀皆為 (設定, 2)，第二維是全圖與低對比區域。"""
        totals = [sum(batch.count(config) for batch in self.batches) for config in configs]

        return scores(np.array(totals))
