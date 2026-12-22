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
    ratio: float = 0.4           # 低門檻 / 高門檻
    high: float = 84.0           # 只有 fixed 使用
    alpha: float = 1.5           # 以下只有自適應組使用
    tau: float = 20.0
    percentile: float = 90.0
    block: int = 32
    clip_low: float = 0.5
    clip_high: float = 1.5

    def but(self, **changes):
        return replace(self, **changes)


def lab_gradient(image_bgr, sigma=1.0, kernel=(5, 5)):
    """回傳梯度大小，以及取整後的 x、y 分量（與 color_edges.detect_edges 相同）。"""
    lab = cv2.cvtColor(image_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab = cv2.GaussianBlur(lab, kernel, sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_DEFAULT)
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
    """各區塊的梯度百分位，以及區塊幾何中心。圖邊不足一格也保留。"""
    height, width = magnitude.shape
    ys, xs = range(0, height, block), range(0, width, block)
    q = np.array([[np.percentile(magnitude[y:y + block, x:x + block], percentile)
                   for x in xs] for y in ys])
    cy = np.array([(y + min(y + block, height) - 1) / 2 for y in ys])
    cx = np.array([(x + min(x + block, width) - 1) / 2 for x in xs])
    return q, cy, cx


def _weights(size, centers):
    """一維線性插值的權重矩陣，超出兩端時沿用最外側的中心值。"""
    basis = np.eye(len(centers))
    return np.stack([np.interp(np.arange(size), centers, row) for row in basis], axis=1)


class EdgeDetector:
    """快取一張圖的共用步驟，讓不同門檻設定只重算門檻與連接。"""

    def __init__(self, image_bgr):
        self.magnitude, self.dx, self.dy = lab_gradient(image_bgr)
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
            q, cy, cx = block_percentiles(self.magnitude, *key)
            height, width = self.magnitude.shape
            self._blocks[key] = q, _weights(height, cy), _weights(width, cx)
        q, wy, wx = self._blocks[key]
        ratio = np.clip(q / max(self.q_global(config.percentile), EPSILON),
                        config.clip_low, config.clip_high)
        if smooth:
            return wy @ ratio @ wx.T
        height, width = self.magnitude.shape
        b = config.block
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
