"""四組門檻方法。四組共用 Lab Di Zenzo 梯度、NMS 與 hysteresis，只有門檻圖不同。

fixed          整個資料集共用一個高門檻
global         每張圖一個高門檻 T_g = max(alpha * q_g, tau)
region         各區塊 T_b = T_g * clip(q_b / q_g)，再雙線性插值到每個像素
region_step    與 region 相同，但不插值
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from color_edges import DI_ZENZO_SCALE, LAB_GRADIENT_SCALE, di_zenzo_gradient

METHODS = ("fixed", "global", "region", "region_step")
EPSILON = 1e-6


@dataclass(frozen=True)
class Config:
    method: str
    sigma: float = 1.0           # 高斯平滑強度，四組共用
    ratio: float = 0.4           # 低門檻 / 高門檻，四組共用
    high: float = 84.0           # 只有 fixed 使用
    alpha: float = 1.5           # 以下只有自適應組使用
    tau: float = 20.0
    percentile: float = 90.0
    block: int = 32
    clip_low: float = 0.5
    clip_high: float = 1.5

    def but(self, **changes):
        return replace(self, **changes)


def lab_gradient(image_bgr, sigma=1.0):
    """回傳梯度大小，以及取整後的 x、y 分量（與 color_edges.detect_edges 相同）。"""
    lab = cv2.cvtColor(image_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    size = 2 * int(np.ceil(2 * sigma)) + 1                     # sigma 越大，視窗越大；1.0 時為 5x5
    lab = cv2.GaussianBlur(lab, (size, size), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_DEFAULT)
    magnitude, direction = di_zenzo_gradient(lab)
    magnitude = magnitude * (DI_ZENZO_SCALE * LAB_GRADIENT_SCALE)
    dx = np.rint(magnitude * np.cos(direction)).astype(np.int16)
    dy = np.rint(magnitude * np.sin(direction)).astype(np.int16)
    return magnitude, dx, dy


def non_maximum_suppression(dx16, dy16):
    """依 cv2.Canny 的規則細化邊緣，回傳保留點的梯度大小，其餘為 0。"""
    dx, dy = dx16.astype(np.int64), dy16.astype(np.int64)
    m = dx * dx + dy * dy
    p = np.pad(m, 1)

    def shift(a, b):
        return p[1 + a:p.shape[0] - 1 + a, 1 + b:p.shape[1] - 1 + b]

    ax, ay = np.abs(dx), np.abs(dy) << 15
    tg22 = ax * 13573
    tg67 = tg22 + (ax << 16)
    keep = np.where(
        ay < tg22, (m > shift(0, -1)) & (m >= shift(0, 1)),
        np.where(
            ay > tg67, (m > shift(-1, 0)) & (m >= shift(1, 0)),
            np.where((dx ^ dy) >= 0,
                     (m > shift(-1, -1)) & (m > shift(1, 1)),
                     (m > shift(-1, 1)) & (m > shift(1, -1)))))
    return np.where(keep, np.sqrt(m), 0.0)


def hysteresis(thin, high, low):
    """保留達低門檻、且八方向連得到強邊緣的點。high、low 可為數值或逐像素陣列。"""
    candidate = (thin > low) & (thin > 0)
    strong = candidate & (thin > high)
    count, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[labels[strong]] = True
    keep[0] = False
    return keep[labels]


def block_percentiles(magnitude, block, percentile):
    """各區塊的梯度百分位。圖邊不足一格也保留。"""
    height, width = magnitude.shape

    return np.array([
        [np.percentile(magnitude[y:y + block, x:x + block], percentile)
         for x in range(0, width, block)]
        for y in range(0, height, block)
    ])


def interpolation_weights(size, block):
    """一維線性插值的權重矩陣，形狀 (像素, 區塊)。

    控制點是各區塊的幾何中心，超出最外側中心時沿用該中心的值。
    """
    centers = np.array([(start + min(start + block, size) - 1) / 2
                        for start in range(0, size, block)])
    pixels = np.arange(size)

    return np.stack([np.interp(pixels, centers, row) for row in np.eye(len(centers))], axis=1)


class EdgeDetector:
    """快取一張圖的共用步驟，讓不同門檻設定只重算門檻與連接。"""

    def __init__(self, image_bgr, sigma=1.0):
        self.magnitude, self.dx, self.dy = lab_gradient(image_bgr, sigma)
        self.thin = non_maximum_suppression(self.dx, self.dy)
        self._global, self._blocks = {}, {}

    def q_global(self, percentile):
        if percentile not in self._global:
            self._global[percentile] = float(np.percentile(self.magnitude, percentile))
        return self._global[percentile]

    def scale_map(self, config, smooth):
        """逐像素的區塊縮放係數 r。"""
        key = (config.block, config.percentile)
        if key not in self._blocks:
            self._blocks[key] = block_percentiles(self.magnitude, *key)

        ratio = np.clip(self._blocks[key] / max(self.q_global(config.percentile), EPSILON),
                        config.clip_low, config.clip_high)
        height, width = self.magnitude.shape
        b = config.block

        if smooth:
            return (interpolation_weights(height, b) @ ratio
                    @ interpolation_weights(width, b).T)

        return np.repeat(np.repeat(ratio, b, 0), b, 1)[:height, :width]

    def high_threshold(self, config):
        if config.method == "fixed":
            return config.high
        t_global = max(config.alpha * self.q_global(config.percentile), config.tau)
        if config.method == "global":
            return t_global
        if config.method not in ("region", "region_step"):
            raise ValueError(f"Unknown method: {config.method!r}")
        scale = self.scale_map(config, smooth=config.method == "region")
        return np.maximum(t_global * scale, config.tau)

    def detect(self, config):
        high = self.high_threshold(config)
        return hysteresis(self.thin, high, config.ratio * high)
