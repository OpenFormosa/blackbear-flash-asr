# 用自己的錄音微調 BlackBear-Flash-ASR

Flash 只用 CTC 損失訓練，不經過語言模型。所以微調很便宜，一張小 GPU 就夠。

## 1. 準備資料

每段錄音配一行 JSON，存成 `train.jsonl` 和 `dev.jsonl`：

```json
{"audio": "clips/0001.wav", "text": "今天我們來講梯度下降", "language": "zh"}
```

- `audio`：相對於 jsonl 檔的路徑，任何取樣率都可以，程式會轉成 16 kHz 單聲道。
- `text`：說了什麼就寫什麼。標點會被拿掉，不用特別整理。
- `language`：`zh`、`nan` 或 `auto`。
- 每段建議 2 到 30 秒，超過 30 秒的會被略過。
- `dev.jsonl` 要用**不同的講者或不同天的錄音**，不然分數會太樂觀。

也可以用 BlackBear-ASR 的 `scripts/prepare_manifest.py` 產生同樣格式的檔案。

## 2. 先量微調前的分數

```bash
python scripts/evaluate.py --model OpenFormosa/blackbear-flash-asr --manifest data/dev.jsonl
```

## 3. 微調

```bash
python scripts/finetune.py --model OpenFormosa/blackbear-flash-asr \
    --train data/train.jsonl --dev data/dev.jsonl --out runs/my-flash --train-part all
```

| `--train-part` | 調哪些參數 | 適合 |
| --- | --- | --- |
| `head` | 只有輸出層（530 萬） | 錄音環境和原本差不多，只是多了新詞 |
| `top` | 最後一層＋輸出層 | 介於兩者之間 |
| `all` | 全部（4,764 萬） | 新的麥克風、教室、戶外環境或口音 |

程式每 250 步量一次 dev 錯誤率，只保留最好的版本。輸出資料夾和原本的格式相同，可以直接載入：

```python
asr = BlackBearFlash.from_pretrained("runs/my-flash")
```

## 4. 實測

⏳ 微調實驗結果（CV22 3,000 段，三種做法的 dev 錯誤率、記憶體、時間）待補。

## 5. 檢查有沒有變差

場景變準以後，記得用一般國語測試集再跑一次 `evaluate.py`，確認一般辨識沒有退步。
