"""輪廓配對與計分：容許距離內一對一配對，依位置遮罩另外統計。

參考 BSDS500 bench 的規則：預測分別與每位標註者配對；預測點配到任一位就算
一次命中，人工點逐份累加。未配對成本沿用 bench 的 100 倍容許距離。
"""

from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import percentile_filter
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_array, csr_array
from scipy.sparse.csgraph import connected_components, maximum_flow

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "Dataset_BSDS500"
MAX_DIST = 0.0075
OUTLIER_COST = 100.0
FIELDS = ("tp_pred", "n_pred", "tp_gt", "n_gt")


def image_ids(split):
    return sorted(p.stem for p in (DATASET / "images" / split).glob("*.jpg"))


def load_image(split, image_id):
    # cv2.imread 在 Windows 無法讀含中文的路徑，改用 imdecode。
    data = np.fromfile(DATASET / "images" / split / f"{image_id}.jpg", dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_truth(split, image_id):
    mat = loadmat(DATASET / "ground_truth" / split / f"{image_id}.mat", simplify_cells=True)
    return [np.asarray(t["Boundaries"], bool) for t in np.atleast_1d(mat["groundTruth"])]


def local_contrast(image_bgr, size=15):
    """灰階視窗內 P90 - P10，圖邊以鏡射補值。"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return (percentile_filter(gray, 90, size=size, mode="mirror")
            - percentile_filter(gray, 10, size=size, mode="mirror"))


def candidate_graph(pred, truth, max_dist=MAX_DIST):
    """容許距離內的點對，資料值為距離加 1（避免稀疏矩陣把 0 當成沒有連線）。"""
    height, width = pred.shape
    radius = max_dist * np.hypot(height, width)
    r = int(radius)
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    dist = np.hypot(oy, ox)
    inside = dist <= radius
    oy, ox, dist = oy[inside], ox[inside], dist[inside]
    index = np.full((height + 2 * r, width + 2 * r), -1, np.int32)
    ty, tx = np.nonzero(truth)
    index[ty + r, tx + r] = np.arange(len(ty))
    py, px = np.nonzero(pred)
    neighbour = index[py[:, None] + r + oy, px[:, None] + r + ox]
    rows, cols = np.nonzero(neighbour >= 0)
    graph = csr_array((dist[cols] + 1.0, (rows, neighbour[rows, cols])),
                      shape=(len(py), len(ty)))
    return graph, radius


def _minimum_cost_pairs(graph, radius):
    """最小成本配對。互不相連的點群彼此獨立，分開求解的總和仍是全域最佳。

    兩點都未配對的成本是 2 * OUTLIER_COST * radius。把不可配的點對填成這個成本，
    就能直接解長方形指派問題，再丟掉不可配的點對。
    """
    n, m = graph.shape
    links = coo_array(graph)
    joint = csr_array((np.ones(links.nnz), (links.row, links.col + n)), shape=(n + m, n + m))
    count, labels = connected_components(joint, directed=False)
    order_n, order_m = np.argsort(labels[:n], kind="stable"), np.argsort(labels[n:], kind="stable")
    edge_order = np.argsort(labels[links.row], kind="stable")
    bounds = np.arange(count + 1)
    cut_n = np.searchsorted(labels[:n][order_n], bounds)
    cut_m = np.searchsorted(labels[n:][order_m], bounds)
    cut_e = np.searchsorted(labels[links.row][edge_order], bounds)
    place_n, place_m = np.empty(n, int), np.empty(m, int)
    place_n[order_n], place_m[order_m] = np.arange(n), np.arange(m)
    unmatched = 2 * OUTLIER_COST * radius
    rows, cols = [], []
    for k in np.nonzero(np.diff(cut_e))[0]:
        e = edge_order[cut_e[k]:cut_e[k + 1]]
        cost = np.full((cut_n[k + 1] - cut_n[k], cut_m[k + 1] - cut_m[k]), unmatched)
        cost[place_n[links.row[e]] - cut_n[k], place_m[links.col[e]] - cut_m[k]] = links.data[e] - 1.0
        i, j = linear_sum_assignment(cost)
        real = cost[i, j] < unmatched
        rows.append(order_n[cut_n[k] + i[real]])
        cols.append(order_m[cut_m[k] + j[real]])
    return np.concatenate(rows), np.concatenate(cols)


def _maximum_pairs(graph):
    """最多配對數，以最大流求解。maximum_bipartite_matching 在少數圖上會慢到數秒。"""
    n, m = graph.shape
    links = coo_array(graph)
    source, sink = n + m, n + m + 1
    rows = np.concatenate([np.full(n, source), links.row, n + np.arange(m)]).astype(np.int32)
    cols = np.concatenate([np.arange(n), n + links.col, np.full(m, sink)]).astype(np.int32)
    network = csr_array((np.ones(len(rows), np.int32), (rows, cols)), shape=(sink + 1, sink + 1))
    flow = coo_array(maximum_flow(network, source, sink, method="dinic").flow)
    used = (flow.data > 0) & (flow.row < n) & (flow.col < sink)
    return flow.row[used], flow.col[used] - n


class Matcher:
    """一張圖的配對器。候選點對只建一次，不同邊緣圖再取用自己的那幾列。

    base 是所有可能被選為邊緣的點（NMS 後不為零），任何邊緣圖都是它的子集。
    """

    def __init__(self, base, truths, max_dist=MAX_DIST):
        self.base, self.truths = base, truths
        self.graphs = [candidate_graph(base, truth, max_dist)[0] for truth in truths]
        self.radius = max_dist * np.hypot(*base.shape)

    def match(self, pred, exact=True):
        """逐位標註者回傳兩張布林圖：配到的預測點、配到的人工點。

        exact=True  最小成本配對（距離總和加未配對成本最低）。
        exact=False 只求最多配對數，速度快，用於大量掃描參數。
        """
        if np.any(pred & ~self.base):
            raise ValueError("Edge map contains pixels outside the candidate set")
        select = np.nonzero(pred[self.base])[0]
        py, px = np.nonzero(pred)
        for truth, whole in zip(self.truths, self.graphs):
            hit_pred, hit_truth = np.zeros_like(pred), np.zeros_like(truth)
            graph = whole[select]
            if graph.nnz:
                if exact:
                    rows, cols = _minimum_cost_pairs(graph, self.radius)
                else:
                    rows, cols = _maximum_pairs(graph)
                ty, tx = np.nonzero(truth)
                hit_pred[py[rows], px[rows]] = True
                hit_truth[ty[cols], tx[cols]] = True
            yield hit_pred, hit_truth

    def count(self, pred, masks, exact=True):
        """先全圖配對，再依各遮罩計數。回傳形狀 (遮罩數, 4)，欄位見 FIELDS。"""
        any_hit = np.zeros_like(pred)
        result = np.zeros((len(masks), 4), np.int64)
        for truth, (hit_pred, hit_truth) in zip(self.truths, self.match(pred, exact)):
            any_hit |= hit_pred
            for row, mask in zip(result, masks):
                row[2] += np.count_nonzero(hit_truth & mask)
                row[3] += np.count_nonzero(truth & mask)
        for row, mask in zip(result, masks):
            row[0] = np.count_nonzero(any_hit & mask)
            row[1] = np.count_nonzero(pred & mask)
        return result


def scores(counts):
    """加總後的 (tp_pred, n_pred, tp_gt, n_gt) 轉成 P、R、F1。分母為零時為 nan。"""
    tp_pred, n_pred, tp_gt, n_gt = np.moveaxis(np.asarray(counts, float), -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p, r = tp_pred / n_pred, tp_gt / n_gt
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return p, r, f
