"""檢查偵測、門檻、配對與批次版的計算結果。"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import percentile_filter

# 共用模組放在專案根目錄的 src。
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from adaptive_canny import Config, EdgeDetector, hysteresis
from boundary_eval import Matcher, image_ids, load_image, load_truth, local_contrast
from gpu_scan import BatchScanner, device_name


def main():
    # 固定門檻與 cv2.Canny 比對；縮放係數固定為 1 時，區域自適應應等於全圖自適應。
    for image_id in ["100075", "80099", *image_ids("trainval")[::30]]:
        det = EdgeDetector(load_image("trainval", image_id))

        for high in (30, 84, 150.5):
            ref = cv2.Canny(det.dx, det.dy, 0.4 * high, high, L2gradient=True) > 0
            assert np.array_equal(det.detect(Config("fixed", high=high)), ref), image_id

        flat = dict(alpha=1.2, tau=15, clip_low=1.0, clip_high=1.0)
        same = det.detect(Config("global", **flat))

        for method in ("region", "region_step"):
            assert np.array_equal(det.detect(Config(method, **flat)), same), "係數全為 1 應等於全圖組"

    print("OK 固定組與 cv2.Canny 逐像素相同；係數鎖在 1 時區域組等於全圖組")

    # 門檻公式：q_g = 100、alpha = 0.8、q_b = 30，區塊中心的門檻應為 80 * 0.5 = 40。
    det = EdgeDetector(np.full((96, 96, 3), 128, np.uint8))
    assert not det.detect(Config("region", tau=1)).any(), "平坦圖不應有邊緣"

    det.magnitude = np.full((96, 96), 100.0)
    det.magnitude[32:64, 32:64] = 30.0
    det._global, det._blocks = {}, {}

    config = Config("region_step", alpha=0.8, tau=1, percentile=85)
    assert np.isclose(det.high_threshold(config)[48, 48], 40)

    # 插值後，相鄰像素的門檻變化要比無插值小。
    smooth = det.high_threshold(config.but(method="region"))
    assert np.isclose(smooth[47:49, 47:49].mean(), 41.25, atol=1.3)
    assert (
        np.abs(np.diff(smooth, axis=1)).max()
        < 2
        < np.abs(np.diff(det.high_threshold(config), axis=1)).max()
    )
    print("OK 門檻公式與插值")

    # 雙門檻連接：連到強邊緣的弱點保留，孤立的弱點移除。
    thin = np.zeros((5, 9))
    thin[2, 1:5], thin[2, 7] = (90, 40, 40, 40), 40
    assert hysteresis(thin, 80, 30).sum() == 4, "孤立弱點應移除"

    # 預測點在 0、2，人工點在 1、4，容許距離為 2 像素時，兩組都能配對。
    pred, truth = np.zeros((1, 100), bool), np.zeros((1, 100), bool)
    pred[0, [2, 0]], truth[0, [1, 4]] = True, True
    hp, ht = next(Matcher(pred, [truth], 2 / np.hypot(1, 100)).match(pred))
    assert hp.sum() == ht.sum() == 2

    # 用人工輪廓當作預測，應全部配對成功。
    truths = load_truth("trainval", "80099")
    full = Matcher(truths[0], truths[:1]).count(truths[0], [np.ones_like(truths[0])])[0]
    assert full[0] == full[1] == full[2] == full[3]
    print("OK 雙門檻連接與一對一配對")

    check_contrast()
    check_batch()


def check_contrast():
    """局部對比度要與 SciPy 的百分位濾波相同。"""
    for image_id in ("100075", "80099"):
        image = load_image("trainval", image_id)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

        p90, p10 = (percentile_filter(gray, q, size=15, mode="mirror") for q in (90, 10))
        assert np.array_equal(local_contrast(image), p90 - p10), image_id

    print("OK 局部對比與 SciPy 相同")


def check_batch():
    """批次版的邊緣圖要與單張版一致。"""
    ids = image_ids("trainval")[::75]
    scanner = BatchScanner("trainval", ids, 50, sigmas=(1.0, 2.0))
    configs = [
        Config("fixed", high=100),
        Config("global", tau=60),
        Config("region", tau=60),
        Config("region", sigma=2.0, tau=30, clip_high=1.0),
        Config("region", block=16, percentile=85, alpha=1.8, clip_low=0.25, clip_high=1.75),
    ]

    singles = {
        s: [EdgeDetector(load_image("trainval", i), s) for i in ids]
        for s in (1.0, 2.0)
    }

    for config in configs:
        for batch in scanner.batches:
            shape = batch.low.shape[1:]
            expected = np.stack([
                d.detect(config) for d in singles[config.sigma] if d.thin.shape == shape
            ])
            actual = batch.detect(config)
            actual = actual.get() if hasattr(actual, "get") else actual
            differ = np.count_nonzero(actual != expected)

            # GPU 以單精度計算，差異比例的上限設為 0.1%。
            assert differ <= 1e-3 * np.count_nonzero(expected), (config, differ)

    print(f"OK 批次版與單張版一致（{device_name()}）")


if __name__ == "__main__":
    main()
