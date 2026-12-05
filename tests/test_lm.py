"""Beam search and the ARPA reader against brute force on tiny problems."""
import itertools, math, sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_flash.lm import ArpaLM, beam_search, load_lm  # noqa: E402

ARPA = """\\data\\
ngram 1=5
ngram 2=4

\\1-grams:
-1.0\t<s>\t-0.3
-0.5\t</s>
-0.7\t1\t-0.2
-0.9\t2\t-0.1
-2.0\t<unk>

\\2-grams:
-0.2\t<s> 1
-0.4\t1 2
-0.3\t2 </s>
-0.6\t1 1

\\end\\
"""


@pytest.fixture
def arpa(tmp_path):
    p = tmp_path / 'tiny.arpa'; p.write_text(ARPA, encoding='utf-8'); return p


def lm_total(lm, seq):
    s = lm.begin(); tot = 0.
    for t in seq:
        lp, s = lm.score(s, t); tot += lp
    return tot + lm.end(s)


def test_arpa_backoff(arpa):
    lm = ArpaLM(arpa); L = math.log(10)
    # <s> 1 2 </s>: all bigrams present
    assert lm_total(lm, [1, 2]) == pytest.approx((-0.2 - 0.4 - 0.3) * L)
    # <s> 2: backoff(<s>) + p(2);  2 1: backoff(2) + p(1);  1 </s>: backoff(1) + p(</s>)
    assert lm_total(lm, [2, 1]) == pytest.approx((-0.3 - 0.9) * L + (-0.1 - 0.7) * L + (-0.2 - 0.5) * L)


def ctc_brute(lp, alpha=0., beta=0., lm=None):
    T, V = lp.shape; scores = {}
    for path in itertools.product(range(V), repeat=T):
        out = []; last = None
        for t in path:
            if t != last and t != 0: out.append(t)
            last = t
        p = sum(lp[i, t] for i, t in enumerate(path)); key = tuple(out)
        scores[key] = np.logaddexp(scores.get(key, -np.inf), p)
    def total(y):
        return scores[y] + (alpha * lm_total(lm, list(y)) + beta * len(y) if lm is not None else 0.)
    return list(max(scores, key=total))


@pytest.mark.parametrize('seed', range(6))
def test_beam_matches_brute_force(seed, arpa):
    rng = np.random.default_rng(seed); T, V = 6, 3
    x = rng.normal(size=(T, V)) * 2; lp = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
    assert beam_search(lp, None, beam=10_000) == ctc_brute(lp)
    lm = ArpaLM(arpa)
    assert beam_search(lp, lm, alpha=0.8, beta=0.5, beam=10_000) == ctc_brute(lp, 0.8, 0.5, lm)


def test_kenlm_agrees(arpa):
    pytest.importorskip('kenlm')
    py, ken = ArpaLM(arpa), load_lm(arpa)
    for seq in ([1, 2], [2, 1], [1, 1, 2], [2, 2, 2]):
        assert lm_total(ken, seq) == pytest.approx(lm_total(py, seq), abs=1e-4)


def test_unigram_arpa_loads(tmp_path):
    """KenLM refuses order-1 models; load_lm must fall back to the Python reader."""
    p = tmp_path / 'uni.arpa'
    p.write_text('\\data\\\nngram 1=4\n\n\\1-grams:\n-1.0\t<s>\n-0.5\t</s>\n-0.7\t1\n-0.9\t2\n\n\\end\\\n', encoding='utf-8')
    lm = load_lm(p); L = math.log(10)
    assert lm_total(lm, [1, 2]) == pytest.approx((-0.7 - 0.9 - 0.5) * L)
