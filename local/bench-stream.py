# -*- coding: utf-8 -*-
"""流式分块节奏基准：打印每块的到达时刻与音频长度，用于判断缓冲是否够用。

判读方法：`lag_s` = 累计已生成音频 - 已耗时。
lag 转负说明播放会断流（该块还没算出来，上一块已经播完）。
"""
import time

import _env

MODEL = _env.require_model(_env.setup_path())

from cosyvoice.cli.cosyvoice import AutoModel

TEXT = ("人工智能正在改变我们的生活方式，从语音助手到自动驾驶，"
        "从智能医疗到个性化教育，这项技术已经渗透到方方面面。"
        "未来十年，我们还会看到更多令人惊叹的突破。")


def main():
    tts = AutoModel(model_dir=MODEL)
    sr = tts.sample_rate
    t0 = time.time()
    played = 0.0
    print("%-6s %-10s %-10s %-10s" % ("chunk", "arrive_s", "audio_s", "lag_s"))
    for i, out in enumerate(tts.inference_zero_shot(
            TEXT, _env.SAMPLE_PROMPT_TEXT, _env.PROMPT_WAV, stream=True)):
        now = time.time() - t0
        dur = out["tts_speech"].shape[-1] / sr
        played += dur
        print("%-6d %-10.2f %-10.2f %-10.2f" % (i, now, dur, played - now))
    print("total audio %.1fs in %.1fs wall" % (played, time.time() - t0))


if __name__ == "__main__":
    main()
