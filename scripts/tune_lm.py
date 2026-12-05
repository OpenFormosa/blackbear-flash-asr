#!/usr/bin/env python3
"""Pick alpha (language model weight) and beta (bonus per token) for asr.use_lm() on a held-out manifest.

    python scripts/tune_lm.py --model OpenFormosa/blackbear-flash-asr --lm lm/my-4gram.arpa --manifest data/dev.jsonl \
        --alpha 0.2 0.35 0.5 --beta 1 2 3 4 --beam 16

The acoustic model runs once; every (alpha, beta) pair then only re-decodes.  Tune on dev data, then report the chosen pair on
the test set once (scripts/evaluate.py --lm ... --alpha ... --beta ...).  Greedy and beam search without the language model are
printed for comparison.
"""
import argparse, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blackbear_flash.api import BlackBearFlash, load_audio  # noqa: E402
from blackbear_flash.lm import beam_search, load_lm  # noqa: E402
from blackbear_flash.scoring import error_rate  # noqa: E402
from finetune import read_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='OpenFormosa/blackbear-flash-asr'); ap.add_argument('--lm', required=True)
    ap.add_argument('--manifest', required=True); ap.add_argument('--limit', type=int); ap.add_argument('--device')
    ap.add_argument('--alpha', type=float, nargs='+', default=[0.2, 0.3, 0.35, 0.4, 0.5])
    ap.add_argument('--beta', type=float, nargs='+', default=[1., 2., 3., 4.]); ap.add_argument('--beam', type=int, default=16)
    a = ap.parse_args()
    rows = read_manifest(a.manifest); rows = rows[:a.limit] if a.limit else rows
    asr = BlackBearFlash.from_pretrained(a.model, device=a.device, dtype='float32'); lm = load_lm(a.lm)
    probs = []
    for r in rows:
        logits, n = asr._logits([load_audio(r['audio'])], r.get('language', 'zh'))
        probs.append(torch.log_softmax(logits[0, :int(n[0])].float(), -1).cpu().numpy())
    refs = [r['text'] for r in rows]; dec = asr._decode

    def score(ids_list): return 100 * error_rate(list(zip(refs, [dec(i) for i in ids_list])))
    greedy = [asr._collapse(p.argmax(-1).tolist())[0] for p in probs]
    print(f'greedy: {score(greedy):.2f}%')
    print(f'beam {a.beam}, no LM: {score([beam_search(p, None, beam=a.beam) for p in probs]):.2f}%')
    best = None
    for al in a.alpha:
        for be in a.beta:
            t0 = time.time(); e = score([beam_search(p, lm, alpha=al, beta=be, beam=a.beam) for p in probs])
            ms = 1000 * (time.time() - t0) / len(probs)
            print(f'alpha {al:<5} beta {be:<5} {e:.2f}%  ({ms:.0f} ms per clip)', flush=True)
            if best is None or e < best[0]: best = (e, al, be)
    print(f'best: alpha {best[1]}, beta {best[2]} -> {best[0]:.2f}% on {len(rows)} clips')


if __name__ == '__main__': main()
