# 網頁試用頁

`index.html` 在瀏覽器裡跑 BlackBear-Flash-ASR（onnxruntime-web，WASM）。錄音不離開使用者的電腦。

1. 匯出：`python scripts/export_onnx.py --model <Flash 資料夾> --out web/ --quantize int8`（或 `int4`）。
2. 把 `tokenizer.json` 複製到 `web/`。
3. 靜態主機單檔上限 25 MB 時，切檔：`split -b 20m web/flash.int8.onnx web/flash.int8.part.`，再寫 `web/flash.int8.json`：`{"parts": ["flash.int8.part.aa", "flash.int8.part.ab", "flash.int8.part.ac"]}`，用 `index.html?model=flash.int8.json` 開啟。
4. 任何靜態伺服器都能開，例如 `python -m http.server -d web`。

匯出只量化 MatMul（onnxruntime-web 沒有 ConvInteger），而且 Mel 濾波器那個 MatMul 保持 fp32：功率譜的數值範圍太大，量化後錯誤率會變成 83%。

實測（Common Voice 22 臺灣國語 1,000 句，CPU 單執行緒）：fp32 192.3 MB、17.30%；int8 51.5 MB、17.34%；int4 33.4 MB、19.23%。
