"""BlackBear-Flash-ASR: public inference API.

    from blackbear_flash import BlackBearFlash
    asr = BlackBearFlash.from_pretrained("OpenFormosa/blackbear-flash-asr")
    asr.transcribe("audio.wav")                         # Taiwanese Mandarin
    asr.transcribe("audio.wav", language="nan")         # Taiwanese Hokkien -> Mandarin characters
    asr.transcribe_batch(["a.wav", "b.wav"])            # many files in one pass
    asr.segments("talk.wav")                            # [(start_s, end_s, text)], e.g. for subtitles
    for event in asr.stream("talk.wav"): print(event)   # live captions, one event per 640 ms; emitted text is never revised
    asr.use_lm("lm/zh-wiki-3gram.bin")                  # optional: beam search + n-gram language model for transcribe(_batch)

The release folder holds config.json (model shape + metadata), model.safetensors (weights and the fixed instruction tensor
of each language) and tokenizer.json (the CTC vocabulary, byte-level BPE with 8,192 entries, id 0 = blank).
Output has no punctuation: the CTC head was trained on text without punctuation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch

from .model import FlashModel, load_config

SAMPLE_RATE = 16000
CHUNK_SECONDS = 0.64
LANGUAGES = ('zh', 'nan', 'auto', 'hak', 'en', 'ja')


def load_audio(audio, sample_rate: int | None = None) -> np.ndarray:
    """path / int16 or float array -> int16 mono at 16 kHz (the same input BlackBear-ASR sees)"""
    if isinstance(audio, (str, Path)):
        import soundfile as sf
        audio, sample_rate = sf.read(str(audio), dtype='float32', always_2d=True)
        audio = audio.mean(1)
    else:
        if sample_rate is None: raise ValueError('sample_rate is required when audio is an array')
        audio = np.asarray(audio)
        if audio.ndim == 2: audio = audio.mean(1) if audio.shape[1] <= 8 else audio.mean(0)
        audio = audio.astype(np.float32) / 32768. if audio.dtype == np.int16 else audio.astype(np.float32)
    if sample_rate != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sample_rate), SAMPLE_RATE); audio = resample_poly(audio, SAMPLE_RATE // g, int(sample_rate) // g).astype(np.float32)
    return (np.clip(audio, -1., 1.) * 32767.).astype(np.int16)


class BlackBearFlash:
    def __init__(self, model: FlashModel, tokenizer, device, meta=None, dtype=torch.float32):
        self.model = model; self.tokenizer = tokenizer; self.device = torch.device(device); self.meta = meta or {}
        self.dtype = dtype; self.decoding = None              # None = greedy; else dict(lm, alpha, beta, beam) from use_lm()

    @classmethod
    def from_pretrained(cls, path_or_repo: str, device: str | None = None, revision: str | None = None, token: str | None = None,
                        dtype: str = 'auto') -> 'BlackBearFlash':
        """dtype: 'auto' (bfloat16 autocast on CUDA, float32 elsewhere), 'float32' or 'bfloat16'"""
        from tokenizers import Tokenizer
        path = Path(path_or_repo)
        if not path.exists():
            from huggingface_hub import snapshot_download
            # lm/ (optional language models) is fetched only when use_lm() asks for it
            path = Path(snapshot_download(str(path_or_repo), revision=revision, token=token, ignore_patterns=['lm/*']))
            hub = dict(repo=str(path_or_repo), revision=revision, token=token)
        else: hub = None
        cfg, meta = load_config(path); meta = dict(meta or {}, _path=str(path), _hub=hub)
        model = FlashModel(cfg).load_flash(path / 'model.safetensors')
        if device is None: device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if dtype == 'auto': dt = torch.bfloat16 if torch.device(device).type == 'cuda' else torch.float32
        else: dt = getattr(torch, dtype)
        model.to(device).eval().requires_grad_(False)
        return cls(model, Tokenizer.from_file(str(path / 'tokenizer.json')), device, meta, dt)

    def use_lm(self, lm=None, alpha: float = 0.35, beta: float = 3.0, beam: int = 16, greedy: bool = False):
        """Decode transcribe() and transcribe_batch() with CTC beam search and an n-gram language model (see lm.py).
        lm: path to an ARPA (.arpa / .arpa.gz) or KenLM binary file over token ids, or a loaded model; None = beam search
        without a language model.  greedy=True goes back to the default greedy decoding.  segments() and stream() stay greedy.
        The defaults are the values tuned on Common Voice 22 zh-TW dev for the Wikipedia 3-gram (lm/zh-wiki-3gram.bin); retune them for your data."""
        if greedy: self.decoding = None; return self
        from .lm import load_lm
        if isinstance(lm, (str, Path)):
            path = Path(lm)
            if not path.exists() and self.meta.get('_path') and (Path(self.meta['_path']) / lm).exists(): path = Path(self.meta['_path']) / lm
            elif not path.exists() and self.meta.get('_hub'):           # e.g. "lm/zh-wiki-3gram.bin" from the model repo
                from huggingface_hub import hf_hub_download
                h = self.meta['_hub']
                path = Path(hf_hub_download(h['repo'], str(lm), revision=h['revision'], token=h['token']))
            lm = load_lm(path)
        self.decoding = dict(lm=lm, alpha=alpha, beta=beta, beam=beam)
        return self

    def _decode_rows(self, logits, n) -> list[list[int]]:
        if self.decoding is None:
            best = logits.argmax(-1).cpu()
            return [self._collapse(best[k, :int(n[k])].tolist())[0] for k in range(logits.shape[0])]
        from .lm import beam_search
        lp = torch.log_softmax(logits.float(), -1).cpu().numpy()
        return [beam_search(lp[k, :int(n[k])], **self.decoding) for k in range(logits.shape[0])]

    # ------------------------------------------------------------------ core
    @torch.no_grad()
    def _logits(self, waves: list[np.ndarray], language: str, return_chunks=False):
        if language not in self.model.prompts: raise ValueError(f'language must be one of {sorted(self.model.prompts)}')
        n = torch.tensor([len(w) for w in waves]); x = torch.zeros(len(waves), max(1, int(n.max())))
        for i, w in enumerate(waves): x[i, :len(w)] = torch.from_numpy(w.astype(np.float32) / 32768.)
        x = x.to(self.device); n = n.to(self.device)
        use_amp = self.dtype != torch.float32
        with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=use_amp):
            return self.model(x, n, SAMPLE_RATE, [language] * len(waves), return_chunks=return_chunks)

    @staticmethod
    def _collapse(ids, last=None):
        """greedy CTC: drop repeats and blanks (id 0); `last` = the frame before (for streaming)"""
        out = []
        for t in ids:
            if t != last and t != 0: out.append(t)
            last = t
        return out, last

    def _decode(self, ids) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    # ------------------------------------------------------------------ public API
    def transcribe(self, audio, sample_rate: int | None = None, language: str = 'zh') -> str:
        return self.transcribe_batch([audio], sample_rate, language)[0]

    def transcribe_batch(self, audios: Iterable, sample_rate: int | None = None, language: str = 'zh', batch_seconds: float = 600.) -> list[str]:
        """Recordings are sorted by length and padded together up to `batch_seconds` of audio per forward pass."""
        waves = [load_audio(a, sample_rate) for a in audios]; out = [''] * len(waves)
        order = sorted(range(len(waves)), key=lambda i: len(waves[i])); group = []
        def run(g):
            logits, n = self._logits([waves[i] for i in g], language)
            for i, ids in zip(g, self._decode_rows(logits, n)): out[i] = self._decode(ids)
        for i in order:
            if group and (len(group) + 1) * len(waves[i]) > batch_seconds * SAMPLE_RATE: run(group); group = []
            group.append(i)
        if group: run(group)
        return out

    def segments(self, audio, sample_rate: int | None = None, language: str = 'zh', pause: float = 0.6) -> list[tuple[float, float, str]]:
        """Split the transcript where the CTC head emits nothing for at least `pause` seconds.  Times come from the frames where the
        tokens are emitted; the encoder has no look-ahead, so they lag the speech by a few tenths of a second."""
        wave = load_audio(audio, sample_rate); logits, n = self._logits([wave], language)
        best = logits[0, :int(n[0])].argmax(-1).cpu().tolist(); fs = self.model.config.frame_seconds
        segs = []; cur = []; start = end = None; last = None; gap = 0
        for j, t in enumerate(best):
            if t != 0 and t != last:
                if cur and gap * fs >= pause: segs.append((start, end, self._decode(cur))); cur = []
                if not cur: start = j * fs
                cur.append(t); end = (j + 1) * fs; gap = 0
            elif t == 0: gap += 1
            last = t
        if cur: segs.append((start, end, self._decode(cur)))
        return [(round(a, 2), round(b, 2), s) for a, b, s in segs if s]

    def stream(self, audio=None, sample_rate: int | None = None, language: str = 'zh', chunks: Iterable[np.ndarray] | None = None,
               context_seconds: float | None = None) -> Iterator[dict]:
        """Live captions.  Feed a recording (replayed in 640 ms chunks) or an iterator of int16 16 kHz chunks of any size.
        Yields {'text': transcript so far, 'new': text added by this chunk, 'final': bool}.  The encoder is chunk-causal, so the
        frames of a finished chunk never change and emitted text is never revised.
        context_seconds: audio kept for re-encoding; by default the encoder's receptive field (about 13 s for the one-stage model),
        which keeps the cost per chunk constant.  The result is the same as encoding the whole recording."""
        step = int(CHUNK_SECONDS * SAMPLE_RATE)
        if chunks is None:
            wave = load_audio(audio, sample_rate); chunks = (wave[i:i + step] for i in range(0, len(wave), step))
        keep = context_seconds if context_seconds is not None else self.receptive_field()
        keep_chunks = None if keep is None else math.ceil(keep / CHUNK_SECONDS) + 1
        buf = np.zeros(0, dtype=np.int16); base = 0          # base: chunks dropped from the front of buf
        done = 0; emitted = 0; ids: list[int] = []; last = None; text = ''

        def emit(final):
            nonlocal emitted, last, ids, text
            logits, n, ch = self._logits([buf], language, return_chunks=True)
            best = logits[0, :int(n[0])].argmax(-1).cpu(); ch = ch[0, :int(n[0])].cpu() + base
            limit = None if final else base + done_local()
            sel = (ch > emitted) if final else ((ch > emitted) & (ch <= limit))
            new, last = self._collapse(best[sel].tolist(), last); ids += new
            if not final: emitted = limit
            t = self._decode(ids); added = t[len(text):] if t.startswith(text) else t; text = t
            return {'text': text, 'new': added, 'final': final}

        def done_local(): return done // step

        for c in chunks:
            buf = np.concatenate([buf, np.asarray(c, dtype=np.int16)])
            while (len(buf) - done) >= step:
                done += step
                yield emit(False)
                if keep_chunks is not None and done // step > keep_chunks:
                    drop = (done // step - keep_chunks) * step
                    buf = buf[drop:]; done -= drop; base += drop // step
        yield emit(True)

    def receptive_field(self) -> float | None:
        """Seconds of past audio that can reach one output frame; None when it is so long that cropping does not pay off."""
        cfg = self.model.config; total = 0.
        for i, nb in enumerate(cfg.blocks_per_stage):
            conv = 30 * cfg.hop_length * 2 ** (i + 1) / cfg.sample_rate          # depthwise kernel 31 at this stage's rate
            total += nb * (cfg.left_windows_ms[i] / 1000 + CHUNK_SECONDS + conv)
        return total + 1.0 if total < 30 else None
