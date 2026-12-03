#!/usr/bin/env python3
"""Error rate and CPU speed of the ONNX exports (fp32 / int8 / int4) on a manifest, scored like README.md.

    python scripts/evaluate_onnx.py --onnx onnx/flash.onnx onnx/flash.int8.onnx --tokenizer <model folder>/tokenizer.json \
        --manifest data/test.jsonl --threads 1
Audio is resampled 16 kHz -> 24 kHz with the model's own polyphase filter, as a page would hand 24 kHz samples to the graph.
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_flash.api import load_audio, SAMPLE_RATE  # noqa: E402
from blackbear_flash.model import FlashConfig, FrontEnd  # noqa: E402
from blackbear_flash.scoring import error_rate  # noqa: E402
from finetune import read_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--onnx', nargs='+', required=True); ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--manifest', required=True); ap.add_argument('--limit', type=int); ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer); fe = FrontEnd(FlashConfig())
    rows = read_manifest(a.manifest); rows = rows[:a.limit] if a.limit else rows
    waves = []
    for r in rows:
        w = torch.from_numpy(load_audio(r['audio']).astype(np.float32) / 32768.)[None]
        n_out = torch.tensor([(w.shape[1] * 24000 + SAMPLE_RATE - 1) // SAMPLE_RATE])
        waves.append(fe.resample(w, SAMPLE_RATE, n_out)[:, :int(n_out)].numpy().astype(np.float32))
    seconds = sum(w.shape[1] for w in waves) / 24000
    for path in a.onnx:
        o = ort.SessionOptions(); o.intra_op_num_threads = a.threads
        s = ort.InferenceSession(path, o, providers=['CPUExecutionProvider']); pairs = []; t0 = time.time()
        for r, w in zip(rows, waves):
            ids = s.run(None, {'audio': w})[0][0].argmax(-1); out = []; last = None
            for t in ids:
                if t != last and t != 0: out.append(int(t))
                last = t
            pairs.append((r['text'], tok.decode(out, skip_special_tokens=True).strip()))
        wall = time.time() - t0
        print(f'{Path(path).name}: {Path(path).stat().st_size / 1e6:.1f} MB, error rate {100 * error_rate(pairs):.2f}% on {len(pairs)} clips, '
              f'{seconds / wall:.0f}x real time ({a.threads} thread)', flush=True)


if __name__ == '__main__': main()
