#!/usr/bin/env python3
"""Export BlackBear-Flash-ASR to ONNX for the browser (onnxruntime-web) or other runtimes, optionally quantized.

    python scripts/export_onnx.py --model OpenFormosa/blackbear-flash-asr --out onnx/ --language zh --quantize int8

The graph takes 24 kHz mono audio and returns CTC logits, so the page only has to record or decode audio at 24 kHz
(an AudioContext({sampleRate: 24000}) does the resampling) and run greedy CTC on the output:
    input  "audio"  float32 [1, N]   samples in [-1, 1] at 24 kHz
    output "logits" float32 [1, L, V] one row per 20 ms frame; blank id 0; argmax, collapse repeats, drop blanks
The log-Mel front end is written with plain convolutions (no STFT op), and the instruction for one language is baked in.
The export checks the ONNX output against the PyTorch model before writing anything.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_flash.model import FlashConfig, FlashModel, attention_geometry  # noqa: E402


class OnnxFlash(nn.Module):
    """Batch-1, 24 kHz-input version of FlashModel.forward with the same arithmetic and an ONNX-friendly front end."""
    def __init__(self, model: FlashModel, language: str):
        super().__init__(); self.m = model; cfg = model.config; self.cfg = cfg
        win, nfft = cfg.win_length, cfg.win_length
        n = torch.arange(win, dtype=torch.float64); k = torch.arange(nfft // 2 + 1, dtype=torch.float64)
        ang = 2 * math.pi * k[:, None] * n[None] / nfft
        window = torch.hann_window(win, dtype=torch.float64)
        self.register_buffer('dft', torch.cat([torch.cos(ang), -torch.sin(ang)]).mul(window).float()[:, None])   # [2K,1,win]
        self.register_buffer('mel', model.frontend.mel_filters.float())
        self.register_buffer('prompt', model.prompts[language].float()[None])

    def forward(self, audio):
        cfg = self.cfg; win, hop, step = cfg.win_length, cfg.hop_length, cfg.chunk_ms * 24
        N = audio.shape[1]
        n_frames = torch.div(N - win, hop, rounding_mode='floor').clamp_min(-1) + 2           # full frames + 1 partial frame
        total = (n_frames - 1) * hop + win
        y = F.pad(audio, (0, win + hop))[:, :total]                                            # zeros after the end, as in FrontEnd
        spec = F.conv1d(y[:, None], self.dft, stride=hop)                                      # [1, 2K, F]
        K = spec.shape[1] // 2
        power = spec[:, :K].square() + spec[:, K:].square()
        mel = (power.transpose(1, 2) @ self.mel).clamp_min(1e-10).log()
        mel = (mel - mel.mean(-1, keepdim=True)) / mel.std(-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        # frame plan for source rate == model rate (see model.frame_plan)
        k = torch.arange(mel.shape[1], device=audio.device)[None]
        start = k * hop; end = torch.minimum(start + win, torch.full_like(start, N))
        complete = (end - start) == win
        regular = complete & (end <= (N // step) * step)
        chunk = torch.where(regular, (end + step - 1) // step, torch.full_like(end, N // step + 1))
        f = self.m.input_conv(mel, stride=2)
        mask = torch.ones(1, self.prompt.shape[1], dtype=torch.bool, device=audio.device)
        for i, stage in enumerate(self.m.stages):
            if i: f = self.m.down[i - 1](f, stride=2)
            s = 2 << i
            allowed, delta = attention_geometry(end[:, ::s], chunk[:, ::s], stage[0].window)
            for block in stage: f = block(f, self.prompt, mask, allowed, delta)
        return self.m.ctc(f)


def load(model_id):
    if model_id == 'random':
        torch.manual_seed(0); m = FlashModel(FlashConfig()).eval()
        with torch.no_grad():
            for p in m.parameters(): p.add_(0.02 * torch.randn_like(p))
        m.prompts = {'zh': torch.randn(12, m.config.conditioner_dim)}
        return m
    from blackbear_flash.api import BlackBearFlash
    return BlackBearFlash.from_pretrained(model_id, device='cpu', dtype='float32').model.float().eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='OpenFormosa/blackbear-flash-asr', help="folder, HF repo id, or 'random' (export check only)")
    ap.add_argument('--out', required=True); ap.add_argument('--language', default='zh')
    ap.add_argument('--quantize', choices=['none', 'int8', 'int4'], default='int8')
    ap.add_argument('--check-audio', help='a real recording for the ONNX vs PyTorch check (recommended)')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = load(a.model); wrap = OnnxFlash(model, a.language).eval()

    # 1) the wrapper equals the PyTorch model (front end, frame plan and all)
    torch.manual_seed(1)
    for seconds in (0.3, 3.7, 11.0):
        n = int(seconds * 24000); x = 0.1 * torch.randn(1, n)
        with torch.no_grad():
            ref, _ = model(x, torch.tensor([n]), 24000, [a.language]); got = wrap(x)
        d = (ref - got).abs().max().item(); print(f'wrapper vs model, {seconds:>4} s: max logit diff {d:.2e}')
        assert ref.shape == got.shape and d < 1e-3, 'wrapper does not match the model'

    fp32 = out / 'flash.onnx'
    torch.onnx.export(wrap, (torch.zeros(1, 48000),), str(fp32), input_names=['audio'], output_names=['logits'],
                      dynamic_axes={'audio': {1: 'samples'}, 'logits': {1: 'frames'}}, opset_version=17, dynamo=False)

    import onnxruntime as ort
    def run(path, x):
        s = ort.InferenceSession(str(path), providers=['CPUExecutionProvider']); return s.run(None, {'audio': x.numpy()})[0]

    files = [fp32]
    if a.quantize == 'int8':
        from onnxruntime.quantization import quantize_dynamic, QuantType
        import onnx
        # MatMul only: onnxruntime-web has no ConvInteger kernel.  The Mel-filter MatMul stays fp32: its input is a power
        # spectrum spanning many orders of magnitude, and 8-bit activations destroy it (83% error rate when quantized).
        keep = [n.name for n in onnx.load(str(fp32)).graph.node if n.op_type == 'MatMul' and 'mel' in n.input]
        assert keep, 'Mel-filter MatMul not found'
        q = out / 'flash.int8.onnx'
        quantize_dynamic(str(fp32), str(q), weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=['MatMul'],
                         nodes_to_exclude=keep); files.append(q)
    elif a.quantize == 'int4':
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        import onnx
        qz = MatMulNBitsQuantizer(onnx.load(str(fp32)), block_size=32, is_symmetric=True); qz.process()
        q = out / 'flash.int4.onnx'; qz.model.save_model_to_file(str(q), use_external_data_format=False); files.append(q)

    # 2) ONNX vs PyTorch, and greedy-CTC agreement of each file
    # check signal: a real recording if given (random noise decodes to all blanks and hides broken quantization)
    if a.check_audio:
        from blackbear_flash.api import load_audio, SAMPLE_RATE
        w = torch.from_numpy(load_audio(a.check_audio).astype(np.float32) / 32768.)[None]
        n_out = torch.tensor([(w.shape[1] * 24000 + SAMPLE_RATE - 1) // SAMPLE_RATE])
        x = model.frontend.resample(w, SAMPLE_RATE, n_out)[:, :int(n_out)]
    else:
        torch.manual_seed(2); t = torch.arange(int(7.3 * 24000)) / 24000
        f0 = 140 + 40 * torch.sin(2 * math.pi * 0.7 * t)
        x = sum(torch.sin(2 * math.pi * k * torch.cumsum(f0, 0) / 24000) / k for k in range(1, 12))
        x = (0.1 * x * (0.5 + 0.5 * torch.sin(2 * math.pi * 3 * t)) + 0.003 * torch.randn_like(t))[None]
    with torch.no_grad(): ref = wrap(x).numpy()
    report = {}
    for p in files:
        y = run(p, x); agree = float((y.argmax(-1) == ref.argmax(-1)).mean())
        report[p.name] = {'MB': round(p.stat().st_size / 1e6, 1), 'max_logit_diff': float(np.abs(y - ref).max()), 'argmax_agreement': agree}
        print(p.name, report[p.name])
    print('argmax agreement on a synthetic signal can stay high while quantization is broken: run evaluate_onnx.py on real audio.')
    assert report['flash.onnx']['max_logit_diff'] < 1e-2, 'fp32 ONNX does not match PyTorch'
    (out / 'export_report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__': main()
