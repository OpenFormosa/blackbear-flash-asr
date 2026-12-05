#!/usr/bin/env python3
"""Build an n-gram language model over BlackBear-Flash-ASR's tokens, for asr.use_lm().

    python scripts/build_lm.py --tokenizer <model folder>/tokenizer.json --text corpus.txt [more.txt ...] \
        --exclude data/dev.jsonl data/test.jsonl --order 4 --out lm/my-4gram

Each text line is normalized like the CTC targets (finetune.ctc_text), tokenized with tokenizer.json and written as
space-separated token ids.  Lines that equal, contain or are contained in a transcript of an --exclude manifest are dropped,
so the model never sees the sentences you will measure on (many public sentence lists are cut from the same sources).
KenLM's lmplz then estimates a modified Kneser-Ney model (<out>.arpa); build_binary, when found, also writes <out>.bin,
which loads faster and needs the kenlm Python module.  --quantize writes a trie with 8-bit probabilities instead: about a
sixth of the default size, with the same error rate in our tests (the released lm/zh-wiki-3gram.bin is built this way).  Get both tools from https://github.com/kpu/kenlm.
"""
import argparse, shutil, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import ctc_text, read_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tokenizer', required=True); ap.add_argument('--text', nargs='+', required=True)
    ap.add_argument('--exclude', nargs='*', default=[], help='manifests whose transcripts must not reach the language model')
    ap.add_argument('--order', type=int, default=4); ap.add_argument('--prune', default='', help="lmplz --prune, e.g. '0 0 1 1'")
    ap.add_argument('--out', required=True); ap.add_argument('--lmplz', default='lmplz'); ap.add_argument('--memory', default='20%')
    ap.add_argument('--quantize', action='store_true', help='binary as a trie with 8-bit probabilities and backoffs (much smaller)')
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    held = {ctc_text(r['text']) for m in a.exclude for r in read_manifest(m)} - {''}
    held_list = sorted(held, key=len)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    corpus = out.with_suffix('.tokens.txt'); kept = dropped = 0
    with open(corpus, 'w', encoding='utf-8') as f:
        for path in a.text:
            for line in open(path, encoding='utf-8'):
                t = ctc_text(line)
                if not t: continue
                if t in held or any(h in t or t in h for h in held_list if len(h) >= 4 or h == t): dropped += 1; continue
                f.write(' '.join(map(str, tok.encode(t).ids)) + '\n'); kept += 1
    print(f'{kept:,} lines kept, {dropped:,} dropped for overlapping the --exclude transcripts -> {corpus}')
    arpa = out.with_suffix('.arpa')
    cmd = [a.lmplz, '-o', str(a.order), '-S', a.memory, '--discount_fallback']
    if a.prune: cmd += ['--prune', *a.prune.split()]
    with open(corpus, 'rb') as fin, open(arpa, 'wb') as fout: subprocess.run(cmd, stdin=fin, stdout=fout, check=True)
    print('wrote', arpa)
    bb = shutil.which('build_binary') or (str(Path(a.lmplz).with_name('build_binary')) if Path(a.lmplz).with_name('build_binary').exists() else None)
    if bb:
        opts = ['-a', '22', '-q', '8', '-b', '8', 'trie'] if a.quantize else []
        subprocess.run([bb, *opts, str(arpa), str(out.with_suffix('.bin'))], check=True); print('wrote', out.with_suffix('.bin'))


if __name__ == '__main__': main()
