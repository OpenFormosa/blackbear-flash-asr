# BlackBear-Flash-ASR

BlackBear-Flash-ASR is the small version of [BlackBear-ASR](https://github.com/OpenFormosa/blackbear-asr). It keeps the first 4 blocks of the acoustic encoder and their CTC head, and drops the Barbet language model. Parameters go from 1.339 B to 47.6 M, about 1/28.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/blackbear-flash-asr"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-64584c?style=flat-square" alt="Python 3.10 or later">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><a href="README.md">繁體中文</a> · <b>English</b></p>

## Why

The full BlackBear-ASR is accurate and follows instructions, but it loads a 1.1 B-parameter language model. That is hard on phones and small devices. Many uses only need a plain transcript: lecture notes, vlog captions, spoken notes in a shop.

During training, the first encoder stage of BlackBear-ASR already has a CTC head that turns sound directly into text. Flash cuts out this path. The transcription instruction is computed once and stored as a fixed tensor, so no language model is needed. The output is identical to the CTC head of the full model; the export script checks this before writing anything.

The price is accuracy. Without a language model there is no punctuation and the error rate is about twice that of the full model. Flash is for when small and fast matter, and it can be fine-tuned on your own recordings.

## Quick start

```bash
git clone https://github.com/OpenFormosa/blackbear-flash-asr && cd blackbear-flash-asr
pip install -e .
```

```python
from blackbear_flash import BlackBearFlash
asr = BlackBearFlash.from_pretrained("OpenFormosa/blackbear-flash-asr")   # 191 MB; fill in the access form on the model page first
print(asr.transcribe("audio.wav"))
```

## Install

| Item | Requirement |
| --- | --- |
| Python | 3.10 or later |
| OS | Linux, macOS (Windows not tested) |
| Hardware | A desktop CPU is enough: a 10 s recording takes about 0.09 s (about 115x real time, measured) |
| Disk | 191 MB (fp32); 96 MB (bf16) |

Only PyTorch, tokenizers and safetensors are needed; no transformers.

## Usage

```python
asr.transcribe("taigi.wav", language="nan")        # Taiwanese Hokkien -> Mandarin characters; also "zh" (default), "auto"
asr.transcribe_batch(["a.wav", "b.wav"])           # many files in one pass
for start, end, text in asr.segments("talk.wav"):  # timed segments for subtitles (times lag speech by a few tenths of a second)
    print(start, end, text)
for event in asr.stream("talk.wav"):               # live captions every 0.64 s; emitted text is never revised
    print(event["new"], end="")
```

## Results

Error rate per 100 characters, lower is better, scored as in BlackBear-ASR ([scoring.py](src/blackbear_flash/scoring.py)).

| Test | Clips | Flash ↓ | Full BlackBear-ASR ↓ |
| --- | ---: | ---: | ---: |
| Common Voice 22, Taiwanese Mandarin | 1,000 | 17.31 | 9.18 |
| ML2021 NTU lectures, Mandarin with English terms | 1,000 | 16.71\* | 9.26 |
| FormosaSpeech, read Mandarin | 178 | 21.73\* | 11.79 |

Common Voice was measured with the exported Flash weights on CPU. \* Measured before the cut with the full model's CTC head; the export confirms that Flash gives the same logits (difference 0). bf16 weights: 17.26, and 98% of clips give the same text as fp32.

| | Flash | Full model |
| --- | ---: | ---: |
| Parameters | 47.6 M | 1.339 B |
| Weights | 191 MB (bf16 96 MB; int8 ONNX 51.5 MB) | 5.4 GB |
| CPU speed (x real time, Common Voice batch) | 93x | about 3x |
| Live captions, CPU time per 0.64 s chunk | about 0.18 s | — |


### Compared with Whisper of similar size

Same 1,000 Common Voice 22 Taiwanese Mandarin clips and the same scoring (Whisper output converted to Traditional Chinese, punctuation removed). Whisper: fp32, `language="zh"`, greedy decoding. Speed: CPU, one thread, one 10 s clip.

| Model | Parameters | Error rate ↓ | 10 s clip |
| --- | ---: | ---: | ---: |
| Whisper tiny | 37.8 M | 33.30 | 0.49 s |
| **Flash** | **47.6 M** | **17.31** | **0.37 s (int8 ONNX 0.15 s)** |
| Whisper base | 72.6 M | 22.72 | 0.88 s |
| Whisper small | 242 M | 13.92 | 3.08 s |

At the same size, Flash makes about half the errors of Whisper tiny, and it is more accurate than the larger Whisper base. Whisper small, 5x larger, is more accurate than Flash.

Other errors of the small Whisper models (same 1,000 clips):

| | Whisper tiny | Whisper base | Whisper small | Flash |
| --- | ---: | ---: | ---: | ---: |
| Same 1–6 characters repeated 4+ times in a row | 8 | 1 | 1 | 1\* |
| Whole output in English | 2 | 3 | 1 | 0 |
| Output contains Simplified characters | 137 | 94 | 140 | 0 |

Scoring converts Simplified to Traditional, but users see the Simplified text. \* The reference itself repeats here (議論紛紛，紛紛沒聽到); not a hallucination.

## Optional: decoding with an n-gram language model

Greedy decoding is the default and the fastest. For a little more accuracy, use beam search with an 18.7 MB 3-gram language model:

```python
asr.use_lm("lm/zh-wiki-3gram.bin")   # downloaded from HF on first use; needs pip install kenlm
asr.transcribe("audio.wav")
asr.use_lm(greedy=True)              # back to greedy
```

On Python 3.13 the kenlm package on PyPI (0.3.0) does not build (its pre-generated Cython code is too old). Use Python 3.10–3.12, or regenerate it and install from source:

```bash
pip install cython && git clone https://github.com/kpu/kenlm && cython --cplus -3 kenlm/python/kenlm.pyx -o kenlm/python/kenlm.cpp && pip install ./kenlm
```

The language model is built from Chinese Wikipedia (converted to Taiwan Traditional) over the model's own BPE tokens, so no word segmentation is needed. `segments()` and `stream()` stay greedy.

Common Voice 22 Taiwanese Mandarin test, 1,000 clips (change from greedy, 95% confidence interval):

| Decoding | Error rate ↓ |
| --- | ---: |
| greedy (default) | 17.31 |
| beam 16, no language model | 17.02 (−0.29) |
| **beam 16 + Wikipedia 3-gram** | **15.67 (−1.64, −2.24 to −1.03)** |

- α (language model weight) 0.35 and β (bonus per token) 3 were chosen on dev only; test was run once. Every sentence overlapping dev or test was removed from the language model's text.
- int8 ONNX with the language model: 15.60, same as fp32. Decoding adds about 50 ms per clip (CPU, one thread).
- Why 3-gram: on dev, a 1-gram only goes from 13.90 to 13.52, 2-gram 12.38, 3-gram 11.41, 4-gram 11.43. How common each token is helps little, since CTC already knows it; what helps is what usually comes next. The 4-gram is no better and 12 times larger.
- Caveats: keep α small (0.5 or more is worse). The typical new error is a dropped character. Gains on conversation or specialist domains may be smaller; build your own with [scripts/build_lm.py](scripts/build_lm.py) and tune α, β on your dev set with [scripts/tune_lm.py](scripts/tune_lm.py).
- `lm/zh-wiki-3gram.bin` is derived from Wikipedia and released under CC BY-SA 4.0; the model weights remain Apache 2.0.

## Quantization and the browser

`scripts/export_onnx.py` exports ONNX, optionally int8 or int4. int8: 51.5 MB, error rate 17.34 (fp32 17.31), 79x real time on one CPU thread (ONNX fp32: 29x). int4: 33.4 MB, 19.23. The Mel-filter layer stays in fp32; quantizing it raises the error rate to 83%. Try it in the browser at [openformosa.com/try/flash](https://openformosa.com/try/flash/); the page is in [web/](web/).

### File size: int8 Flash and other models

| Model | Parameters | Official weights (Hugging Face) | Flash int8 is |
| --- | ---: | ---: | ---: |
| Qwen3-ASR-1.7B | 2.35 B | 4.70 GB (bf16) | 1/91 |
| Whisper large-v3 | 1.54 B | 3.09 GB (fp16) | 1/60 |
| Breeze-ASR-25 | 1.54 B | 3.09 GB (bf16) | 1/60 |
| Qwen3-ASR-0.6B | 0.94 B | 1.88 GB (bf16) | 1/36 |
| Whisper large-v3-turbo | 0.81 B | 1.62 GB (fp16) | 1/31 |
| Whisper small | 242 M | 967 MB (fp32) | 1/19 |
| **BlackBear-Flash-ASR int8** | **47.6 M** | **51.5 MB** | 1 |

This compares download size, not accuracy. Other models can be quantized too; if all were int8, the size ratio would be about the parameter ratio (Whisper large-v3: about 1/32).

## Fine-tuning

Flash is trained with CTC only, without the language model, so fine-tuning is cheap (full model: about 7 GB of GPU memory).

```bash
python scripts/finetune.py --model OpenFormosa/blackbear-flash-asr \
    --train data/train.jsonl --dev data/dev.jsonl --out runs/my-flash --train-part all
```

`--train-part head | top | all` chooses the output layer only, the last block as well, or everything. Each line of the data is `{"audio": "clips/0001.wav", "text": "transcript", "language": "zh"}`. See the [tutorial](docs/tutorials/finetune.md) (Chinese).

Measured: 14 h of lecture recordings mixed about 2:1 with general read speech, 900 steps. Error rate on unseen lectures 12.32% → 10.28%; general Mandarin 17.26% → 16.82% (no regression). With lecture data alone, general Mandarin degrades to 20.12%, so mix in general data.

## Limitations

- No punctuation. For punctuation, editing or questions about the audio, use the full BlackBear-ASR.
- Without a language model, homophones and rare words are more often wrong.
- No hotword list; use fine-tuning to add words.
- Taiwanese Hokkien output is Mandarin text and has no public test-set number yet.
- Always proofread for medical, legal or news use.

## Contributing

Questions: [Discord](https://discord.gg/N4YnrjjcW7) or the [community page](https://openformosa.com/community/). Issues: [Issues](../../issues) (please do not upload recordings with personal information). Contact: <hello@openformosa.com>; security: <security@openformosa.com>.

## License

Code, documentation and model weights: [Apache License 2.0](LICENSE), © 2026 OpenFormosa contributors. The optional language model `lm/zh-wiki-3gram.bin` is derived from Wikipedia and released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Acknowledgements

Compute comes from Taipei-1, used jointly with our partner ASUS. Research labs such as NTU Speech Lab and NTU SPML Lab, the public sector, and industry also support the work. Thanks to everyone who filed issues, sent pull requests and joined the discussion.

The full list of people and institutions we thank is on the [OpenFormosa website](https://openformosa.com/community/#thanks).

## Citation

```bibtex
@misc{openformosablackbearflash2026,
  title  = {{BlackBear-Flash-ASR}: A Small CTC Speech Recognizer for Taiwanese Mandarin},
  author = {{OpenFormosa contributors}},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/blackbear-flash-asr}
}
```
