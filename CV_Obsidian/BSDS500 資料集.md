BSDS500 有 500 張自然照片，每張附有多位標註者畫的輪廓。本機的資料已按用途分好，資料根目錄是 `Dataset_BSDS500`。

## 本機檔案怎麼找

| 用途 | 照片 | 人工輪廓 | 張數 |
| --- | --- | --- | --- |
| 開發，試跑、正式調參與估低對比切點 | `images/trainval/` | `ground_truth/trainval/` | 300 |
| 測試，設定固定後才使用 | `images/test/` | `ground_truth/test/` | 200 |

本機的 `trainval` 合併了 BSDS500 原本的 `train`（200 張）和 `val`（100 張）。

照片是 `.jpg`，同一影像 ID 的人工標註是 `.mat`。例如 `images/trainval/100075.jpg` 對應 `ground_truth/trainval/100075.mat`。官方封包解壓後也可見 `BSDS500/data/images/<split>/<id>.jpg` 和 `BSDS500/data/groundTruth/<split>/<id>.mat`，以實際解壓內容為準。

## 下載與評估

- [Berkeley 官方下載頁](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)
- [BIDS 鏡像](https://github.com/BIDS/BSDS500)
- [Kaggle 資料頁](https://www.kaggle.com/datasets/balraj98/berkeley-segmentation-dataset-500-bsds500)

讀檔方式見 [[實作與評估_索引#先跑通一張圖|先跑通一張圖]]。資料集與評分出處見 [[Arbeláez 等人（2011）]]，評估程式入口見 [[程式工具與文件]]。
