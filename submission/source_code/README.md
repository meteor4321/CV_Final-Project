# 區域自適應邊緣偵測：原始程式碼

B133040020 鄭浩仁，2026 電腦視覺期末專案。

程式比較四種 Canny 門檻：固定門檻、全圖自適應、區域自適應、區域自適應（無插值）。

## 檔案說明

| 位置 | 內容 |
| --- | --- |
| `src/color_edges.py` | 彩色梯度（Di Zenzo），以及固定門檻的試跑方法 |
| `src/adaptive_canny.py` | 核心方法：四種門檻、非極大值抑制、雙門檻連接 |
| `src/boundary_eval.py` | 讀取資料、局部對比度、輪廓配對與計分 |
| `src/experiment_core.py` | 用多個 CPU 核心平行計分 |
| `src/gpu_scan.py` | 用 GPU 快速篩選參數（近似配對） |
| `scripts/experiment/check_methods.py` | 檢查程式是否正確 |
| `scripts/experiment/run_experiment.py` | 選參數、在測試集上比較四種方法 |
| `scripts/experiment/render_results.py` | 畫例圖、分析門檻調高與調低的影響 |
| `scripts/figures/build_report_figures.py` | 產生報告中的 5 張圖 |
| `notebooks/four_methods_colab.ipynb` | 正式實驗的執行紀錄（Colab T4 GPU） |
| `notebooks/canny_baseline.ipynb` | 早期的固定門檻試跑 |
| `outputs/experiment/` | 選定的參數、逐張分數與彙總結果 |

## 準備資料

資料集來自 <https://github.com/BIDS/BSDS500>，資料夾結構如下。`trainval` 是原本的 `train` 與 `val` 合併，共 300 張。

```
Dataset_BSDS500/
  images/trainval/*.jpg
  images/test/*.jpg
  ground_truth/trainval/*.mat
  ground_truth/test/*.mat
```

`four_methods_colab.ipynb` 包含下載與整理資料的步驟。

## 執行方式

```
pip install -r requirements.txt
python scripts/experiment/check_methods.py
python scripts/experiment/run_experiment.py test
python scripts/experiment/render_results.py diagnose
python scripts/figures/build_report_figures.py
```

- `run_experiment.py test` 使用已選定的參數，會覆寫 `outputs/experiment/` 裡的測試結果。
- 重新選擇參數：移走 `outputs/experiment/frozen_config.json`，再執行 `run_experiment.py tune`。正式實驗使用 Colab T4 GPU。

正式實驗的環境：Python 3.13.18、OpenCV 4.14.0、NumPy 2.4.6、SciPy 1.16.3。

## 外部程式碼與資料

- BSDS500 資料集與評估規則：<https://github.com/BIDS/BSDS500>（配對與計分以 Python 重新實作）
- OpenCV、NumPy、SciPy、Matplotlib、CuPy
