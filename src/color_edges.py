"""彩色梯度與固定門檻的 Canny。輸入為 OpenCV 讀入的 BGR 影像。"""

import cv2
import numpy as np


# 三個通道相同時，讓合成梯度等於單一通道的梯度。
DI_ZENZO_SCALE = 1.0 / np.sqrt(3.0)

# L 的範圍是 0 到 100，換算到 0 到 255；a、b 使用同一個倍率。
LAB_GRADIENT_SCALE = 255.0 / 100.0


def di_zenzo_gradient(blurred_channels, sobel_aperture=3):
    """合成各通道的 Sobel 梯度，回傳梯度大小與方向（弧度）。

    Di Zenzo (1986), https://doi.org/10.1016/0734-189X(86)90223-9
    """
    dx = cv2.Sobel(
        blurred_channels, cv2.CV_32F, 1, 0, ksize=sobel_aperture,
        borderType=cv2.BORDER_REPLICATE,
    )
    dy = cv2.Sobel(
        blurred_channels, cv2.CV_32F, 0, 1, ksize=sobel_aperture,
        borderType=cv2.BORDER_REPLICATE,
    )

    # 結構張量的三個元素。
    xx = np.sum(dx * dx, axis=2)
    yy = np.sum(dy * dy, axis=2)
    xy = np.sum(dx * dy, axis=2)

    # 較大的特徵值是最大變化量的平方。
    span = np.hypot(xx - yy, 2 * xy)
    magnitude = np.sqrt(0.5 * (xx + yy + span))
    direction = 0.5 * np.arctan2(2 * xy, xx - yy)

    return magnitude, direction


def detect_edges(
    image_bgr,
    method,
    thresholds,
    *,
    gaussian_kernel=(5, 5),
    gaussian_sigma=1.0,
    sobel_aperture=3,
    l2_gradient=True,
    float_smoothing=True,
):
    """用固定雙門檻偵測邊緣，回傳 0 與 255 的二值圖。

    method            grayscale、channel_union、di_zenzo 或 di_zenzo_lab
    thresholds        (低門檻, 高門檻)
    float_smoothing   BGR Di Zenzo 是否先轉成浮點數再平滑
    """
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError("Expected an 8-bit BGR image with three channels")

    low, high = thresholds
    if not 0 <= low < high < np.inf:
        raise ValueError("Thresholds must satisfy 0 <= low < high and be finite")

    uses_di_zenzo = method in {"di_zenzo", "di_zenzo_lab"}
    if not uses_di_zenzo and method not in {"grayscale", "channel_union"}:
        raise ValueError(f"Unknown edge detection method: {method!r}")

    # 依方法轉換色彩空間，再做高斯平滑。
    source = image_bgr
    if method == "grayscale":
        source = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    elif method == "di_zenzo_lab":
        source = cv2.cvtColor(image_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    elif method == "di_zenzo" and float_smoothing:
        source = image_bgr.astype(np.float32)

    blurred = cv2.GaussianBlur(
        source, gaussian_kernel, sigmaX=gaussian_sigma, sigmaY=gaussian_sigma,
        borderType=cv2.BORDER_DEFAULT,
    )

    if uses_di_zenzo:
        if not l2_gradient:
            raise ValueError("Di Zenzo requires the Euclidean (L2) gradient magnitude")
        if sobel_aperture not in (3, 5, 7):
            raise ValueError("Di Zenzo requires a 3, 5, or 7 pixel Sobel aperture")

        magnitude, direction = di_zenzo_gradient(blurred, sobel_aperture)

        # OpenCV 使用 7×7 Sobel 時，會把梯度與門檻都乘上 1/16。
        sobel_scale = 1 / 16 if sobel_aperture == 7 else 1
        magnitude *= DI_ZENZO_SCALE * sobel_scale
        if method == "di_zenzo_lab":
            magnitude *= LAB_GRADIENT_SCALE

        # cv2.Canny 接受 16 位元整數的 x、y 梯度分量。
        dx = np.rint(magnitude * np.cos(direction)).astype(np.int16)
        dy = np.rint(magnitude * np.sin(direction)).astype(np.int16)

        return cv2.Canny(dx, dy, low * sobel_scale, high * sobel_scale, L2gradient=True)

    canny_options = {"apertureSize": sobel_aperture, "L2gradient": l2_gradient}

    if method == "grayscale":
        return cv2.Canny(blurred, low, high, **canny_options)

    # 三個通道各自偵測，再取聯集。
    channel_edges = [
        cv2.Canny(channel, low, high, **canny_options)
        for channel in cv2.split(blurred)
    ]

    return np.bitwise_or.reduce(channel_edges, axis=0)
