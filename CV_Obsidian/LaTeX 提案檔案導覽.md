要找整份 LaTeX 提案，先開 `main.tex`。作者和題名在主檔，正文按章節放在 `sec/`，書目在 `main.bib`。提案內容也整理在 [[研究提案]]。

## 正文在哪裡

以下路徑以 `author-kit-CVPR2026-v1-latex/proposal/` 為起點，順序與目前 `main.tex` 載入的一致。

| 要找的內容 | 檔案 |
| --- | --- |
| 題名、作者、章節順序 | `main.tex` 的 `\title{...}`、`\author{...}` 和 `\input{...}` |
| 摘要 | `sec/0_abstract.tex` |
| 研究動機與問題 | `sec/1_intro.tex` |
| 相關研究 | `sec/2_related_work.tex` |
| 共用流程、門檻公式、插值與連接 | `sec/3_method.tex` |
| 資料、四組比較與輪廓評分 | `sec/4_evaluation.tex` |
| 個人背景 | `sec/5_background.tex` |
| 論文與資料來源 | `main.bib` |

要換作者名稱或學號，編輯主檔 `\author{...}` 的內容即可。在 LaTeX 中，`\\` 可以換行。

## 範本與版面檔

| 檔案 | 用途 |
| --- | --- |
| `preamble.tex` | 共用套件和設定。 |
| `cvpr.sty` | CVPR 版面，包括雙欄、字級與頁面配置。 |
| `ieeenat_fullname.bst` | 參考文獻的排版方式。 |
| `.latexmkrc`、`.vscode/` | 使用 XeLaTeX 編譯，將 PDF 和中間檔放進 `build/`。 |
| `archive/` | 保留原本依課程檔名命名的提案 PDF。 |

## 新報告從哪裡開始

複製與 `proposal/` 並排的 `template/`。開啟新資料夾裡的 `main.tex` 填寫題名和作者，正文寫在 `sec/`。在新資料夾執行 `latexmk main.tex`，即可在該份報告的 `build/` 找到 PDF。

- **進度報告**：將資料夾命名為 `progress-report/`，把 `main.tex` 的 `\progressreportfalse` 改成 `\progressreporttrue`。正文寫在 `sec/progress.tex`，目標三頁，交代已做的工作、原目標有無調整，並展示基準程式在目標資料上成功執行的證據。
- **期末報告**：將資料夾命名為 `final-report/`，沿用預設章節。正文至少四頁，參考文獻另計。將文獻和外部程式碼、資料集的連結加入 `main.bib`，在正文引用，再開啟主檔的書目設定。繳交報告 PDF、投影片和原始程式碼。

同一層的 `cvpr-original/` 收著原始 CVPR 壓縮檔、說明和審稿回覆範例。要查原本的排版示例或補充資料格式，可從壓縮檔開啟。

一般修改報告正文集中在 `sec/`，引用改 `main.bib`，版面設定沿用 CVPR 範本。回到 [[專案導覽]]。
