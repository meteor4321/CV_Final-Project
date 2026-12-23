# 區域自適應邊緣偵測

2026 電腦視覺期末專案。比較四種 Canny 門檻：固定、全圖自適應、區域自適應，以及不做插值的區域自適應。

## 資料夾

| 位置 | 內容 |
| --- | --- |
| `src/` | 共用模組：梯度、四組門檻、配對評分、GPU 掃描 |
| `scripts/experiment/` | 實驗流程：檢查程式、選參數、正式比較、畫結果圖 |
| `scripts/figures/` | 產生報告與簡報用的圖 |
| `notebooks/` | 筆記本：固定門檻試跑、Colab GPU 正式實驗 |
| `outputs/baseline/` | 固定門檻試跑的輸出 |
| `outputs/experiment/` | 四組正式比較的輸出 |
| `docs/diagrams/` | draw.io 圖表 |
| `docs/notes/` | 講稿、算法說明、待辦 |
| `submission/` | 繳交用的程式碼整理版（壓縮檔只在本機） |
| `CV_Obsidian/` | Obsidian 研究筆記 |
| `author-kit-CVPR2026-v1-latex/` | LaTeX 提案、進度報告與範本 |
| `References/papers/`、`References/course/` | 論文、課程說明（只在本機） |
| `Dataset_BSDS500/` | 資料集（只在本機） |

## 執行實驗

在 VS Code 開啟 `notebooks/four_methods_colab.ipynb`，用 Colab 擴充功能連到 GPU 後全部執行。各步驟也可以單獨執行：

```
python scripts/experiment/check_methods.py
python scripts/experiment/run_experiment.py tune
python scripts/experiment/run_experiment.py test
python scripts/experiment/render_results.py
```
