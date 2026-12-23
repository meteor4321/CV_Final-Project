"""四種門檻方法。梯度、非極大值抑制與雙門檻連接共用，只有高門檻不同。

fixed          固定門檻：所有影像共用一個高門檻
global         全圖自適應：每張影像一個高門檻 T_g = max(alpha * q_g, tau)
region         區域自適應：各區塊 T_b = T_g * clip(q_b / q_g)，再插值到每個像素
region_step    區域自適應（無插值）：區塊內直接使用 T_b

q_g、q_b 分別是全圖與區塊梯度大小的百分位數。
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from color_edges import DI_ZENZO_SCALE, LAB_GRADIENT_SCALE, di_zenzo_gradient

METHODS = ("fixed", "global", "region", "region_step")
EPSILON = 1e-6


@dataclass(frozen=True)
class Config:
    """一種方法的完整參數。"""

    method: str

    # 四種方法共用
    sigma: float = 1.0           # 高斯平滑強度
    ratio: float = 0.4           # 低門檻 / 高門檻

    # fixed 使用
    high: float = 84.0           # 高門檻

    # global、region、region_step 使用
    alpha: float = 1.5           # 全圖倍率
    tau: float = 20.0            # 高門檻下限
    percentile: float = 90.0     # 梯度百分位

    # region、region_step 使用
    block: int = 32              # 區塊邊長（像素）
    clip_low: float = 0.5        # 區塊縮放係數的下限
    clip_high: float = 1.5       # 區塊縮放係數的上限

    def but(self, **changes):
        """複製設定並更換指定的參數。"""
        return replace(self, **changes)


def lab_gradient(image_bgr, sigma=1.0):
    """計算 Lab 彩色梯度，回傳梯度大小與取整後的 x、y 分量。"""
    lab = cv2.cvtColor(image_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

    # 視窗半徑取 2 sigma，例如 sigma = 1 時為 5x5。
    size = 2 * int(np.ceil(2 * sigma)) + 1
    lab = cv2.GaussianBlur(
        lab, (size, size), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_DEFAULT,
    )

    magnitude, direction = di_zenzo_gradient(lab)
    magnitude = magnitude * (DI_ZENZO_SCALE * LAB_GRADIENT_SCALE)
    dx = np.rint(magnitude * np.cos(direction)).astype(np.int16)
    dy = np.rint(magnitude * np.sin(direction)).astype(np.int16)

    return magnitude, dx, dy


def non_maximum_suppression(dx16, dy16):
    """沿梯度方向只留最大值，規則與 cv2.Canny 相同。回傳保留點的梯度大小，其餘為 0。"""
    dx, dy = dx16.astype(np.int64), dy16.astype(np.int64)
    m = dx * dx + dy * dy
    p = np.pad(m, 1)

    def shift(a, b):
        """各像素往下 a 格、往右 b 格的鄰點。"""
        return p[1 + a:p.shape[0] - 1 + a, 1 + b:p.shape[1] - 1 + b]

    # 以整數計算 tan 22.5° 與 tan 67.5°（放大 2^15 倍），把方向分成水平、垂直與兩條對角線。
    ax, ay = np.abs(dx), np.abs(dy) << 15
    tg22 = ax * 13573
    tg67 = tg22 + (ax << 16)

    keep = np.where(
        ay < tg22,
        (m > shift(0, -1)) & (m >= shift(0, 1)),
        np.where(
            ay > tg67,
            (m > shift(-1, 0)) & (m >= shift(1, 0)),
            np.where(
                (dx ^ dy) >= 0,
                (m > shift(-1, -1)) & (m > shift(1, 1)),
                (m > shift(-1, 1)) & (m > shift(1, -1)),
            ),
        ),
    )

    return np.where(keep, np.sqrt(m), 0.0)


def hysteresis(thin, high, low):
    """雙門檻連接：保留高於低門檻，且八方向連得到強邊緣的點。

    high、low 可以是單一數值，也可以是逐像素的陣列。
    """
    candidate = (thin > low) & (thin > 0)
    strong = candidate & (thin > high)

    # 只留下含有強邊緣的連通區域。
    count, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[labels[strong]] = True
    keep[0] = False

    return keep[labels]


def block_percentiles(magnitude, block, percentile):
    """各區塊的梯度百分位數。影像邊緣不足一格的部分也算一個區塊。"""
    height, width = magnitude.shape

    return np.array([
        [np.percentile(magnitude[y:y + block, x:x + block], percentile)
         for x in range(0, width, block)]
        for y in range(0, height, block)
    ])


def interpolation_weights(size, block):
    """一維線性插值的權重矩陣，形狀 (像素, 區塊)。

    門檻放在各區塊的中心，最外側中心以外沿用該中心的值。
    """
    centers = np.array([(start + min(start + block, size) - 1) / 2
                        for start in range(0, size, block)])
    pixels = np.arange(size)

    return np.stack([np.interp(pixels, centers, row) for row in np.eye(len(centers))], axis=1)


class EdgeDetector:
    """一張影像的邊緣偵測器。梯度與細化只算一次，換設定時只重算門檻與連接。"""

    def __init__(self, image_bgr, sigma=1.0):
        self.magnitude, self.dx, self.dy = lab_gradient(image_bgr, sigma)
        self.thin = non_maximum_suppression(self.dx, self.dy)
        self._global, self._blocks = {}, {}

    def q_global(self, percentile):
        """全圖梯度百分位數 q_g。"""
        if percentile not in self._global:
            self._global[percentile] = float(np.percentile(self.magnitude, percentile))

        return self._global[percentile]

    def scale_map(self, config, smooth):
        """逐像素的區塊縮放係數。smooth 為真時做雙線性插值。"""
        key = (config.block, config.percentile)

        if key not in self._blocks:
            self._blocks[key] = block_percentiles(self.magnitude, *key)

        ratio = np.clip(
            self._blocks[key] / max(self.q_global(config.percentile), EPSILON),
            config.clip_low, config.clip_high,
        )
        height, width = self.magnitude.shape
        b = config.block

        if smooth:
            return (
                interpolation_weights(height, b) @ ratio @ interpolation_weights(width, b).T
            )

        return np.repeat(np.repeat(ratio, b, 0), b, 1)[:height, :width]

    def high_threshold(self, config):
        """依方法算出高門檻，回傳單一數值或逐像素陣列。"""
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
        """回傳邊緣的布林圖。"""
        high = self.high_threshold(config)

        return hysteresis(self.thin, high, config.ratio * high)
