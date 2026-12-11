# -*- coding: utf-8 -*-
"""冒烟测试：加载模型 → 零样本克隆一句中文 → 打印 RTF 与峰值显存。"""
import os
import sys
import time

import _env

MODEL = _env.require_model(_env.setup_path())

import torch
import torchaudio
from cosyvoice.cli.cosyvoice import AutoModel

TEXT = "开源语音合成现在终于可以本地跑起来了，欢迎使用 Fun CosyVoice 3。"


def main():
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("gpu", p.name, "%.2f GB" % (p.total_memory / 1024 ** 3))
        if "sm_120" not in torch.cuda.get_arch_list():
            print("warn: 当前 torch 未包含 sm_120 内核，50 系显卡可能失败")

    print("loading model ...")
    t0 = time.time()
    tts = AutoModel(model_dir=MODEL)
    print("loaded in %.1fs, sample_rate %d" % (time.time() - t0, tts.sample_rate))

    t0 = time.time()
    n = 0
    for i, out in enumerate(tts.inference_zero_shot(
            TEXT, _env.SAMPLE_PROMPT_TEXT, _env.PROMPT_WAV, stream=False)):
        path = os.path.join(_env.OUT, "smoke_%d.wav" % i)
        torchaudio.save(path, out["tts_speech"], tts.sample_rate)
        dur = out["tts_speech"].shape[-1] / tts.sample_rate
        el = time.time() - t0
        print("wrote %s  (%.2fs audio, %.2fs wall, rtf %.2f)" % (path, dur, el, el / dur))
        n += 1

    if torch.cuda.is_available():
        print("peak VRAM %.2f GB" % (torch.cuda.max_memory_allocated() / 1024 ** 3))
    if n == 0:
        raise SystemExit("未产生音频")
    print("OK")


if __name__ == "__main__":
    main()
