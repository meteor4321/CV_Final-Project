"""輪廓配對與計分。

規則參考 BSDS500 評估程式（https://github.com/BIDS/BSDS500）：
1. 預測點分別與每位標註者的輪廓點，在容許距離內做一對一配對。
2. 預測點配到任一位標註者就算命中；人工輪廓點依標註者分別累加。
"""

from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_array, csr_array
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "Dataset_BSDS500"
MAX_DIST = 0.0075          # 容許距離，以影像對角線長度的比例表示
OUTLIER_COST = 100.0       # 未配對的成本，以容許距離的倍數表示

# 命中的預測點、預測點總數、命中的人工點、人工點總數
FIELDS = ("tp_pred", "n_pred", "tp_gt", "n_gt")


def image_ids(split):
    """trainval 或 test 的所有影像 ID。"""
    return sorted(p.stem for p in (DATASET / "images" / split).glob("*.jpg"))


def load_image(split, image_id):
    """讀取 BGR 影像。用 imdecode 才能在 Windows 讀取含中文的路徑。"""
    data = np.fromfile(DATASET / "images" / split / f"{image_id}.jpg", dtype=np.uint8)

    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_truth(split, image_id):
    """讀取每位標註者的輪廓，回傳布林圖的清單。"""
    mat = loadmat(DATASET / "ground_truth" / split / f"{image_id}.mat", simplify_cells=True)

    return [np.asarray(t["Boundaries"], bool) for t in np.atleast_1d(mat["groundTruth"])]


def local_contrast(image_bgr, size=15):
    """局部對比度：灰階視窗內第 90 與第 10 百分位數的差，影像邊緣以鏡射補值。

    對每個灰階值 v，用方框濾波數出視窗內不大於 v 的像素數；數量未達指定名次時，
    百分位數就比 v 大。比逐視窗排序快，結果與 scipy.ndimage.percentile_filter 相同。
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    high, low = (int(size * size * q) for q in (0.9, 0.1))

    p90, p10 = np.zeros(gray.shape, np.int16), np.zeros(gray.shape, np.int16)

    # 從影像的最小灰階開始累加，兩者少算的起點相同，相減後抵銷。
    for value in range(int(gray.min()), int(gray.max())):
        inside = (gray <= value).astype(np.uint8)
        count = cv2.boxFilter(
            inside, cv2.CV_16S, (size, size), normalize=False,
            borderType=cv2.BORDER_REFLECT_101,
        )
        p90 += count <= high
        p10 += count <= low

    return (p90 - p10).astype(np.float32)


def candidate_graph(pred, truth, max_dist=MAX_DIST):
    """找出容許距離內的所有點對，回傳稀疏矩陣（列為預測點，行為人工點）與容許距離。

    矩陣存的是距離加 1，因為稀疏矩陣把 0 視為沒有連線。
    """
    height, width = pred.shape
    radius = max_dist * np.hypot(height, width)
    r = int(radius)

    # 圓形範圍內的所有位移。
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    dist = np.hypot(oy, ox)
    inside = dist <= radius
    oy, ox, dist = oy[inside], ox[inside], dist[inside]

    # 人工點的編號圖，外圍補 r 格，讓查詢不超出邊界。
    index = np.full((height + 2 * r, width + 2 * r), -1, np.int32)
    ty, tx = np.nonzero(truth)
    index[ty + r, tx + r] = np.arange(len(ty))

    # 每個預測點查詢圓內各位置的人工點編號。
    py, px = np.nonzero(pred)
    neighbour = index[py[:, None] + r + oy, px[:, None] + r + ox]
    rows, cols = np.nonzero(neighbour >= 0)

    graph = csr_array(
        (dist[cols] + 1.0, (rows, neighbour[rows, cols])),
        shape=(len(py), len(ty)),
    )

    return graph, radius


def _minimum_cost_pairs(graph, radius):
    """最小成本的一對一配對，回傳配對的預測點與人工點編號。

    互不相連的點群彼此獨立，分開求解的總和仍是全域最佳。超出容許距離的點對，
    成本設為兩點都不配對的 2 * OUTLIER_COST * radius，求解後再移除。
    """
    n, m = graph.shape
    links = coo_array(graph)

    # 把預測點與人工點放進同一張圖，找出互不相連的點群。
    joint = csr_array((np.ones(links.nnz), (links.row, links.col + n)), shape=(n + m, n + m))
    count, labels = connected_components(joint, directed=False)

    # 依點群排序，cut_* 記錄每一群的起訖位置。
    order_n, order_m = (
        np.argsort(labels[:n], kind="stable"),
        np.argsort(labels[n:], kind="stable"),
    )
    edge_order = np.argsort(labels[links.row], kind="stable")
    bounds = np.arange(count + 1)
    cut_n = np.searchsorted(labels[:n][order_n], bounds)
    cut_m = np.searchsorted(labels[n:][order_m], bounds)
    cut_e = np.searchsorted(labels[links.row][edge_order], bounds)

    # 各點在排序後的位置。
    place_n, place_m = np.empty(n, int), np.empty(m, int)
    place_n[order_n], place_m[order_m] = np.arange(n), np.arange(m)

    unmatched = 2 * OUTLIER_COST * radius
    rows, cols = [], []

    for k in np.nonzero(np.diff(cut_e))[0]:
        e = edge_order[cut_e[k]:cut_e[k + 1]]

        cost = np.full((cut_n[k + 1] - cut_n[k], cut_m[k + 1] - cut_m[k]), unmatched)
        cost[
            place_n[links.row[e]] - cut_n[k],
            place_m[links.col[e]] - cut_m[k],
        ] = links.data[e] - 1.0

        i, j = linear_sum_assignment(cost)
        real = cost[i, j] < unmatched
        rows.append(order_n[cut_n[k] + i[real]])
        cols.append(order_m[cut_m[k] + j[real]])

    return np.concatenate(rows), np.concatenate(cols)


class Matcher:
    """一張影像的配對器。候選點對只建一次，各邊緣圖取用其中對應的列。

    base 是細化後的所有點，任何邊緣圖都是它的子集。
    """

    def __init__(self, base, truths, max_dist=MAX_DIST):
        self.base, self.truths = base, truths
        self.graphs = [candidate_graph(base, truth, max_dist)[0] for truth in truths]
        self.radius = max_dist * np.hypot(*base.shape)

    def match(self, pred):
        """逐一與每位標註者配對，產生兩張布林圖：配到的預測點、配到的人工點。"""
        if np.any(pred & ~self.base):
            raise ValueError("Edge map contains pixels outside the candidate set")

        select = np.nonzero(pred[self.base])[0]
        py, px = np.nonzero(pred)

        for truth, whole in zip(self.truths, self.graphs):
            hit_pred, hit_truth = np.zeros_like(pred), np.zeros_like(truth)
            graph = whole[select]

            if graph.nnz:
                rows, cols = _minimum_cost_pairs(graph, self.radius)
                ty, tx = np.nonzero(truth)
                hit_pred[py[rows], px[rows]] = True
                hit_truth[ty[cols], tx[cols]] = True

            yield hit_pred, hit_truth

    def count(self, pred, masks):
        """在全圖完成配對，再依各遮罩計數。回傳形狀 (遮罩數, 4)，欄位見 FIELDS。"""
        any_hit = np.zeros_like(pred)
        result = np.zeros((len(masks), 4), np.int64)

        for truth, (hit_pred, hit_truth) in zip(self.truths, self.match(pred)):
            any_hit |= hit_pred

            for row, mask in zip(result, masks):
                row[2] += np.count_nonzero(hit_truth & mask)
                row[3] += np.count_nonzero(truth & mask)

        for row, mask in zip(result, masks):
            row[0] = np.count_nonzero(any_hit & mask)
            row[1] = np.count_nonzero(pred & mask)

        return result


def scores(counts):
    """把 FIELDS 的計數換算成精確率、召回率與 F1。分母為零時得到 nan。"""
    tp_pred, n_pred, tp_gt, n_gt = np.moveaxis(np.asarray(counts, float), -1, 0)

    with np.errstate(invalid="ignore", divide="ignore"):
        p, r = tp_pred / n_pred, tp_gt / n_gt
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)

    return p, r, f
