"""Fixed saved-speaker benchmark; no HTTP, audio playback or service restart."""
import argparse
import json
import os
import time
from pathlib import Path

import _env

TEXTS = ('你好呀，今天过得怎么样？', '好呀，我们一起出去走走吧。',
         '今天阳光很好，适合去公园散步。回来的路上，我们还可以顺便去买一些新鲜的水果。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voice', default='test_voice')
    parser.add_argument('--graph', action='store_true', help='require CUDA graph decode')
    parser.add_argument('--trt', action='store_true', help='benchmark a prebuilt FP16 Flow TensorRT engine')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--save', type=Path, help='new directory for listening tests')
    args = parser.parse_args()
    model = _env.require_model(_env.setup_path())
    os.environ.setdefault('COSYVOICE_WETEXT_DIR', os.path.join(_env.BASE, 'models', 'wetext'))
    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import AutoModel
    from cosyvoice.utils.common import set_all_random_seed
    from half import to_half
    if args.save:
        args.save.mkdir(parents=True, exist_ok=False)
    if args.trt:
        import importlib.util
        plan = Path(model) / 'flow.decoder.estimator.fp16.mygpu.plan'
        if not plan.is_file() or not plan.stat().st_size or not importlib.util.find_spec('tensorrt'):
            parser.error('--trt needs TensorRT and a validated FP16 plan for this GPU')
    tts = AutoModel(model_dir=model, fp16=True, load_trt=args.trt)
    to_half(tts)
    if args.graph:
        from cosyvoice.llm.graph_decode import GraphPool
        tts.model.llm.decode_graph = GraphPool()
    assert args.voice in tts.list_available_spks(), 'unknown saved speaker'
    for run in range(-1, args.repeat):
        for i, text in enumerate(TEXTS[:1] if run < 0 else TEXTS):
            for stream in ((False,) if run < 0 else (False, True)):
                set_all_random_seed(2026 + i + run * 10)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                hits = tts.model.llm.decode_graph.hits if args.graph else 0
                start = time.perf_counter()
                chunks, arrivals = [], []
                for out in tts.inference_zero_shot(text, '', '', zero_shot_spk_id=args.voice, stream=stream):
                    if out['tts_speech'].numel():
                        arrivals.append(round(time.perf_counter() - start, 3))
                        chunks.append(out['tts_speech'])
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if args.graph and tts.model.llm.decode_graph.hits == hits:
                    raise RuntimeError('CUDA graph unavailable; refusing to mislabel eager results')
                audio = torch.cat(chunks, dim=-1).float()
                duration = audio.shape[-1] / tts.sample_rate
                assert torch.isfinite(audio).all() and audio.abs().max() > 0.001
                print(json.dumps(dict(run=run, text=i, stream=stream, arrivals=arrivals,
                                      total=round(elapsed, 3), audio=round(duration, 3),
                                      rtf=round(elapsed / duration, 3), peak_mb=round(torch.cuda.max_memory_allocated()/2**20),
                                      rms=round(audio.square().mean().sqrt().item(), 5))), flush=True)
                if args.save and run >= 0:
                    torchaudio.save(str(args.save / f'{run}-{i}-{int(stream)}.wav'), audio, tts.sample_rate)


if __name__ == '__main__':
    main()
