# -*- coding: utf-8 -*-
"""性能基准：fp32 与 fp16 的加载时间、RTF、峰值显存对比。"""
import os
import time

import _env

MODEL = _env.require_model(_env.setup_path())

import torch
import torchaudio
from cosyvoice.cli.cosyvoice import AutoModel

TEXT = "开源语音合成现在终于可以本地跑起来了，欢迎使用 Fun CosyVoice 3。"


def bench(fp16, runs=2):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tts = AutoModel(model_dir=MODEL, fp16=fp16) if fp16 else AutoModel(model_dir=MODEL)
    load_s = time.time() - t0

    times, dur = [], 0.0
    for _ in range(runs):
        t = time.time()
        for i, out in enumerate(tts.inference_zero_shot(
                TEXT, _env.SAMPLE_PROMPT_TEXT, _env.PROMPT_WAV, stream=False)):
            dur = out["tts_speech"].shape[-1] / tts.sample_rate
            name = "bench_%s_%d.wav" % ("fp16" if fp16 else "fp32", i)
            torchaudio.save(os.path.join(_env.OUT, name), out["tts_speech"], tts.sample_rate)
        times.append(time.time() - t)

    print("fp16=%-5s load=%5.1fs  warm=%.2fs for %.2fs audio -> RTF %.3f  peakVRAM %.2f GB"
          % (fp16, load_s, times[-1], dur, times[-1] / dur,
             torch.cuda.max_memory_allocated() / 1024 ** 3))
    del tts
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print(torch.cuda.get_device_name(0))
    bench(False)
    bench(True)
    print("注：实测本机 fp16 峰值显存反而更高（4.2 vs 3.3 GB），速度收益很小，默认用 fp32。")
