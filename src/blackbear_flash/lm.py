"""Optional decoding with an n-gram language model: CTC prefix beam search with shallow fusion.

    asr = BlackBearFlash.from_pretrained("OpenFormosa/blackbear-flash-asr")
    asr.use_lm("lm/zh-wiki-3gram.bin")                  # KenLM binary (pip install kenlm) or .arpa / .arpa.gz
    asr.transcribe("audio.wav")                          # beam search + language model
    asr.use_lm(None)                                     # back to greedy

The language model works on the model's own tokens (the 8,192-entry byte-level BPE of tokenizer.json), so it needs no word
segmentation and lines up with the CTC output one to one.  In the ARPA file every token is written as its id, for example
"1234 56 789", with the usual <s> and </s>.  Build one with KenLM from text tokenized by tokenizer.json (scripts/build_lm.py).

Score of a hypothesis = log P_ctc + alpha * log P_lm + beta * (number of tokens).  beta offsets the language model's
preference for short outputs.  Tune alpha and beta on held-out data, never on the test set: a large alpha (0.5 or more on
Common Voice) makes the result worse than greedy.

Two back ends, with the same results:
- kenlm (pip install https://github.com/kpu/kenlm/archive/master.zip): fast, reads .arpa or the smaller binary format.
- pure Python ARPA reader (no dependency): fine for small models; a large ARPA file takes a lot of memory.
"""
from __future__ import annotations

import gzip
import math
from pathlib import Path

import numpy as np

LN10 = math.log(10.)
NEG_INF = -float('inf')


def _logaddexp(a: float, b: float) -> float:
    if a == NEG_INF: return b
    if b == NEG_INF: return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


class ArpaLM:
    """Back-off n-gram model read from an ARPA file whose words are token ids.  Scores are natural logs."""
    def __init__(self, path: str | Path):
        self.order = 0; self.grams: list[dict] = [{}]           # grams[n][tuple] = (logprob, backoff), n = 1..order
        opener = gzip.open if str(path).endswith('.gz') else open
        section = 0
        with opener(path, 'rt', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                if line.startswith('\\') and line.endswith('-grams:'):
                    section = int(line[1:line.index('-')]); self.order = max(self.order, section)
                    while len(self.grams) <= section: self.grams.append({})
                    continue
                if line == '\\end\\': break
                if section == 0: continue                        # \data\ header
                parts = line.split('\t') if '\t' in line else line.split()
                if '\t' in line:
                    lp = float(parts[0]); words = parts[1].split(); bo = float(parts[2]) if len(parts) > 2 else 0.
                else:
                    lp = float(parts[0]); words = parts[1:1 + section]; bo = float(parts[1 + section]) if len(parts) > 1 + section else 0.
                self.grams[section][tuple(self._id(w) for w in words)] = (lp * LN10, bo * LN10)

    @staticmethod
    def _id(w: str):
        return w if w in ('<s>', '</s>', '<unk>') else int(w)

    def begin(self):
        return ('<s>',)

    def _prob(self, context: tuple, w) -> float:
        bo = 0.
        for k in range(min(len(context), self.order - 1), -1, -1):
            ctx = context[len(context) - k:] if k else ()
            hit = self.grams[k + 1].get(ctx + (w,))
            if hit is not None: return bo + hit[0]
            if k:
                b = self.grams[k].get(ctx)
                if b is not None: bo += b[1]
        unk = self.grams[1].get(('<unk>',))
        return bo + (unk[0] if unk else -100.)

    def _state(self, context: tuple) -> tuple:
        context = context[-(self.order - 1):] if self.order > 1 else ()
        while context and context not in self.grams[len(context)]: context = context[1:]   # keep only contexts the model knows
        return context

    def score(self, state, token: int):
        return self._prob(state, token), self._state(state + (token,))

    def end(self, state) -> float:
        return self._prob(state, '</s>')


class KenLM:
    """The same interface on top of the kenlm Python module."""
    def __init__(self, path: str | Path):
        import kenlm
        self.m = kenlm.Model(str(path)); self.order = self.m.order; self._kenlm = kenlm

    def begin(self):
        s = self._kenlm.State(); self.m.BeginSentenceWrite(s); return s

    def score(self, state, token: int):
        out = self._kenlm.State(); lp = self.m.BaseScore(state, str(token), out); return lp * LN10, out

    def end(self, state) -> float:
        return self.m.BaseScore(state, '</s>', self._kenlm.State()) * LN10


def load_lm(path: str | Path):
    """KenLM when the module is installed (needed for .bin files), else the pure Python ARPA reader."""
    is_arpa = str(path).endswith(('.arpa', '.arpa.gz'))
    try:
        return KenLM(path)
    except ImportError:
        if not is_arpa: raise ImportError('pip install kenlm to read a binary language model')
        return ArpaLM(path)
    except OSError:
        if not is_arpa: raise
        return ArpaLM(path)                                  # e.g. a 1-gram model, which KenLM cannot load


class _Hyp:
    __slots__ = ('pb', 'pnb', 'lm', 'state', 'n')
    def __init__(self, pb, pnb, lm, state, n):
        self.pb = pb; self.pnb = pnb; self.lm = lm; self.state = state; self.n = n


def beam_search(log_probs: np.ndarray, lm=None, alpha: float = 0.35, beta: float = 3.0, beam: int = 16,
                token_beam: int | None = None, blank: int = 0) -> list[int]:
    """CTC prefix beam search over [T, V] log-probabilities (natural log, after log_softmax).  Returns token ids.
    lm=None gives plain beam search (alpha and beta are then ignored).  token_beam: tokens tried per frame (default: beam)."""
    if lm is None: alpha = beta = 0.
    k = token_beam or beam
    start = lm.begin() if lm is not None else None
    hyps: dict[tuple, _Hyp] = {(): _Hyp(0., NEG_INF, 0., start, 0)}
    lm_cache: dict[tuple, tuple] = {}

    def total(h: _Hyp) -> float:
        return _logaddexp(h.pb, h.pnb) + alpha * h.lm + beta * h.n

    for t in range(log_probs.shape[0]):
        row = log_probs[t]
        cand = np.argpartition(-row, k)[:k] if k < row.shape[0] else np.arange(row.shape[0])
        nxt: dict[tuple, _Hyp] = {}

        def get(prefix, parent: _Hyp, token=None):
            h = nxt.get(prefix)
            if h is None:
                if token is None: h = _Hyp(NEG_INF, NEG_INF, parent.lm, parent.state, parent.n)
                else:
                    if lm is not None:
                        key = (prefix[:-1], token)
                        if key not in lm_cache: lm_cache[key] = lm.score(parent.state, token)
                        lp, st = lm_cache[key]
                    else: lp, st = 0., None
                    h = _Hyp(NEG_INF, NEG_INF, parent.lm + lp, st, parent.n + 1)
                nxt[prefix] = h
            return h

        pblank = float(row[blank])
        for prefix, h in hyps.items():
            ph = _logaddexp(h.pb, h.pnb)
            s = get(prefix, h); s.pb = _logaddexp(s.pb, ph + pblank)                       # blank: prefix unchanged
            last = prefix[-1] if prefix else None
            for c in cand:
                c = int(c)
                if c == blank: continue
                p = float(row[c])
                if c == last:
                    s.pnb = _logaddexp(s.pnb, h.pnb + p)                                    # repeat without blank: same prefix
                    e = get(prefix + (c,), h, c); e.pnb = _logaddexp(e.pnb, h.pb + p)       # blank in between: new token
                else:
                    e = get(prefix + (c,), h, c); e.pnb = _logaddexp(e.pnb, ph + p)
        hyps = dict(sorted(nxt.items(), key=lambda kv: total(kv[1]), reverse=True)[:beam])

    def final(h: _Hyp) -> float:
        return total(h) + (alpha * lm.end(h.state) if lm is not None else 0.)
    best = max(hyps.items(), key=lambda kv: final(kv[1]))
    return list(best[0])
