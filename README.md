# BlackBear-Flash-ASR

BlackBear-Flash-ASR 是 [BlackBear-ASR](https://github.com/OpenFormosa/blackbear-asr) 的小型版。它只保留聲學編碼器的前 4 個區塊和 CTC 頭，拿掉 Barbet 語言模型。參數量從 13.39 億降到約 4,764 萬，大約是原本的 1/28。

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/blackbear-flash-asr"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-64584c?style=flat-square" alt="Python 3.10 or later">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><b>繁體中文</b> · <a href="README.en.md">English</a></p>

## 為什麼做這個

完整版 BlackBear-ASR 很準，也能照指示改稿或回答問題。不過它要載入 11 億參數的語言模型，手機和小型裝置很難跑。很多情境其實只需要逐字稿，例如課堂筆記、vlog 字幕和店內口述紀錄。

完整版在訓練時，編碼器第一段本來就有一個 CTC 頭，負責直接把聲音轉成文字。Flash 把這條路徑單獨切出來。轉寫指令事先算成固定的向量，所以不需要語言模型。輸出和完整版的 CTC 頭完全相同，匯出腳本會逐一比對確認。

代價是準確度。Flash 沒有語言模型幫忙補字和加標點，錯誤率大約是完整版的兩倍。它的價值在小、快，而且可以用自己的錄音微調。

## 快速開始

1. 安裝：

   ```bash
   git clone https://github.com/OpenFormosa/blackbear-flash-asr && cd blackbear-flash-asr
   pip install -e .
   ```

2. 辨識一段錄音。第一次執行會從 Hugging Face 下載約 191 MB 的權重，需要先在模型頁填寫申請表，送出後自動核准：

   ```python
   from blackbear_flash import BlackBearFlash
   asr = BlackBearFlash.from_pretrained("OpenFormosa/blackbear-flash-asr")
   print(asr.transcribe("audio.wav"))
   ```

3. 畫面會印出不含標點的逐字稿。

## 安裝

| 項目 | 需求 |
| --- | --- |
| Python | 3.10 以上 |
| 作業系統 | Linux、macOS（Windows 尚未測試） |
| 硬體 | 一般桌機 CPU 就夠：10 秒錄音約 0.09 秒辨識完（桌上型 CPU 實測，約 115 倍即時） |
| 磁碟 | 權重 191 MB（fp32）；bf16 版 96 MB |

只需要 PyTorch、tokenizers 和 safetensors，不需要 transformers。

## 使用範例

### 臺語寫成中文

```python
asr.transcribe("taigi.wav", language="nan")
```

`language` 可以是 `zh`（臺灣國語，預設）、`nan`（臺語，輸出中文）或 `auto`。`hak`、`en`、`ja` 是實驗性質。

### 一次處理很多檔案

```python
texts = asr.transcribe_batch(["a.wav", "b.wav", "c.wav"])
```

### 帶時間的分段（做字幕）

```python
for start, end, text in asr.segments("talk.wav"):
    print(f"{start:6.2f} → {end:6.2f}  {text}")
```

時間取自 CTC 吐出字的位置。模型不偷看未來的聲音，所以時間會比實際說話晚零點幾秒。

### 即時字幕

```python
for event in asr.stream("talk.wav"):
    print(event["new"], end="", flush=True)
```

每 0.64 秒更新一次。編碼器只看過去的聲音，所以已經出現的字不會再改。

## 效果

錯誤率是每 100 個字錯幾個，越低越好。計分方式和 BlackBear-ASR 相同（[scoring.py](src/blackbear_flash/scoring.py)）。

| 測試 | 句數 | Flash ↓ | 完整版 BlackBear-ASR ↓ |
| --- | ---: | ---: | ---: |
| Common Voice 22 臺灣國語朗讀 | 1,000 | 17.31 | 9.18 |
| ML2021 臺大課堂，國語夾英文 | 1,000 | 16.71\* | 9.26 |
| FormosaSpeech 國語朗讀 | 178 | 21.73\* | 11.79 |

Common Voice 用匯出的 Flash 權重在 CPU 上實測。\* 這兩項是裁剪前用完整版的 CTC 頭量的；匯出時已確認 Flash 和它的輸出完全相同（logit 差異為 0）。bf16 權重的錯誤率是 17.26，98% 的句子和 fp32 輸出一字不差。

| 項目 | Flash | 完整版 |
| --- | ---: | ---: |
| 參數量 | 4,764 萬 | 13.39 億 |
| 權重檔 | 191 MB（bf16 96 MB） | 5.4 GB |
| CPU 速度（比即時快幾倍） | 93 倍 | 約 3 倍 |
| 即時串流每 0.64 秒的處理時間（CPU） | 約 0.18 秒 | — |

速度在同一台桌上型 CPU 上量，批次處理 Common Voice 1,000 句。

## 用自己的錄音微調

Flash 只有 CTC 損失，不需要語言模型，所以一張小 GPU 就能微調。

```bash
python scripts/finetune.py --model OpenFormosa/blackbear-flash-asr \
    --train data/train.jsonl --dev data/dev.jsonl --out runs/my-flash --train-part all
```

`--train-part` 決定調哪些參數：`head` 只調輸出層，適合補新詞；`top` 多調最後一層；`all` 全部，適合新的麥克風、教室或口音。每行資料是 `{"audio": "clips/0001.wav", "text": "逐字稿", "language": "zh"}`。詳見[微調教學](docs/tutorials/finetune.md)。

實測：14 小時課堂錄音混入一般朗讀錄音（約 2:1）微調 900 步，沒看過的講次錯誤率 12.32% → 10.28%，一般國語 17.26% → 16.82%（沒有變差）。只用課堂錄音時一般國語會退步到 20.12%，所以建議混入一般資料。

適合微調的情境：

| 情境 | 建議準備的資料 |
| --- | --- |
| 課堂逐字稿 | 課程術語、國語夾英文、教室遠距收音 |
| Vlog 字幕 | 自然口語、戶外環境音、不同麥克風 |
| 店內商品口述 | 自家品牌、商品名、價格與數字的讀法 |

## 限制

- 沒有標點。需要標點、改稿、回答問題時，請用完整版 BlackBear-ASR。
- 沒有語言模型幫忙，同音字和罕見詞比完整版容易寫錯。
- 不支援專有名詞清單（熱詞）。可以改用微調補詞。
- 臺語的輸出是中文，而且沒有語言模型重新排列語序，品質尚未有公開測試集的數字。
- 醫療、法律、新聞等需要高度準確的場合，一定要人工校對。

## 參與貢獻

OpenFormosa 是社群專案，每個人都可以是貢獻者。

- 討論與提問：[Discord](https://discord.gg/N4YnrjjcW7) 或 [社群頁](https://openformosa.com/community/)
- 回報問題：[Issues](../../issues)。請描述錄音類型和期望輸出，不要上傳含個資的錄音。
- 送出修改：請先讀 [CONTRIBUTING.md](CONTRIBUTING.md)
- 一般聯絡：<hello@openformosa.com>；安全問題：<security@openformosa.com>

## 授權

程式碼、文件與模型權重都以 [Apache License 2.0](LICENSE) 釋出，© 2026 OpenFormosa contributors。

## 致謝

本專案的運算資源與研究支持來自 Taipei-1、臺大語音實驗室（NTU Speech Lab）與 NTU SPML Lab。感謝每一位提出問題、送出 PR 與參與討論的貢獻者。

## 引用

```bibtex
@misc{openformosablackbearflash2026,
  title  = {{BlackBear-Flash-ASR}: A Small CTC Speech Recognizer for Taiwanese Mandarin},
  author = {{OpenFormosa contributors}},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/blackbear-flash-asr}
}
```
