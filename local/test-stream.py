# -*- coding: utf-8 -*-
"""验证流式输出：测量首字节延迟（TTFB）与总时长，并校验 PCM/WAV 负载。

用法：python test-stream.py [--url http://127.0.0.1:50000] [--voice test_voice]
"""
import argparse
import json
import struct
import time

import requests

TEXT = ("人工智能正在改变我们的生活方式，从语音助手到自动驾驶，"
        "从智能医疗到个性化教育，这项技术已经渗透到方方面面。")


def run(base, voice, fmt, stream):
    payload = {"text": TEXT, "spk": voice, "format": fmt, "stream": stream}
    t0 = time.time()
    ttfb = None
    total = 0
    first = b""
    with requests.post(base + "/api/tts", json=payload, stream=True, timeout=300) as r:
        r.raise_for_status()
        hdr = {k: v for k, v in r.headers.items() if k.lower().startswith("x-")}
        for chunk in r.iter_content(chunk_size=8192):
            if ttfb is None:
                ttfb = time.time() - t0
                first = chunk[:64]
            total += len(chunk)
    el = time.time() - t0
    return ttfb, el, total, first, hdr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:50000")
    ap.add_argument("--voice", default="")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    voices = requests.get(base + "/api/voices", timeout=30).json()["voices"]
    voice = args.voice or (voices[0] if voices else "")
    if not voice:
        raise SystemExit("没有已保存音色，请先在 WebUI 保存一个")
    print("voice:", voice, "| text:", len(TEXT), "字\n")

    print("%-22s %10s %10s %10s" % ("模式", "首字节", "总耗时", "字节数"))
    for label, fmt, stream in [
        ("wav 非流式", "wav", False),
        ("wav 流式", "wav", True),
        ("pcm 流式", "pcm", True),
    ]:
        ttfb, el, total, first, hdr = run(base, voice, fmt, stream)
        print("%-22s %8.2fs %8.2fs %10d" % (label, ttfb or -1, el, total))
        if fmt == "wav" and stream:
            ok = first[:4] == b"RIFF"
            print("    头部: %s  RIFF=%s  声明长度=0x%08X"
                  % (first[:12], ok, struct.unpack("<I", first[4:8])[0]))
        if fmt == "pcm":
            secs = total / 2 / 24000
            print("    音频时长 %.2fs（24000Hz/16bit/mono），响应头 %s"
                  % (secs, json.dumps({k: v for k, v in hdr.items() if "Sample" in k or "Format" in k or "Channels" in k}, ensure_ascii=False)))

    print("\n判读：首字节显著小于总耗时 = 流式生效；两者接近 = 仍在缓冲。")


if __name__ == "__main__":
    main()
