# -*- coding: utf-8 -*-
"""验证「自然语言控制」：同一句话用不同 instruct 生成，比较时长差异。"""
import os

import _env

MODEL = _env.require_model(_env.setup_path())

import torchaudio
from cosyvoice.cli.cosyvoice import AutoModel

TEXT = "今日天气几好，我哋一齐去饮茶啦。"

CASES = [
    ("yue", "You are a helpful assistant. 请用广东话表达。<|endofprompt|>"),
    ("happy", "You are a helpful assistant. 请非常开心地说一句话。<|endofprompt|>"),
    ("slow", "You are a helpful assistant. 请用尽可能慢地语速说一句话。<|endofprompt|>"),
]


def main():
    tts = AutoModel(model_dir=MODEL)
    for tag, instruct in CASES:
        n = 0
        for i, out in enumerate(tts.inference_instruct2(TEXT, instruct, _env.PROMPT_WAV, stream=False)):
            p = os.path.join(_env.OUT, "instruct_%s_%d.wav" % (tag, i))
            torchaudio.save(p, out["tts_speech"], tts.sample_rate)
            print("wrote %s  %.2fs" % (p, out["tts_speech"].shape[-1] / tts.sample_rate))
            n += 1
        if n == 0:
            raise SystemExit("instruct 未产生音频: " + tag)
    print("INSTRUCT OK")


if __name__ == "__main__":
    main()
