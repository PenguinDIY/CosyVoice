# -*- coding: utf-8 -*-
"""批量验证 WebUI 内置 HTTP API（无需重启服务）。

用法：
    python test-api.py [--url http://127.0.0.1:50000] [--voice my_voice]

覆盖 /api/health、/api/voices、/api/tts、/api/tts/upload、/v1/audio/speech
以及 /api/tester 测试台与一个错误用例。结果保存在 <BASE>/outputs/api_*.wav。
"""
import argparse
import json
import os

import requests

import _env

MODEL = _env.require_model(_env.setup_path())


def save(name, content):
    p = os.path.join(_env.OUT, name)
    with open(p, "wb") as f:
        f.write(content)
    return p


def check_wav(content, label):
    if not content.startswith(b"RIFF"):
        raise SystemExit("%s: 返回的不是 WAV（前 4 字节 %r）" % (label, content[:4]))
    print("  %-22s %7d bytes  RIFF OK" % (label, len(content)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:50000")
    ap.add_argument("--voice", default="")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    print("[1] GET /api/health")
    r = requests.get(base + "/api/health", timeout=30)
    r.raise_for_status()
    health = r.json()
    print("  ", json.dumps(health, ensure_ascii=False))

    print("[2] GET /api/voices")
    voices = requests.get(base + "/api/voices", timeout=30).json()["voices"]
    print("  ", voices)

    print("[3] POST /api/tts")
    if not voices:
        print("   skip: 尚无已保存音色")
    else:
        voice = args.voice or voices[0]
        r = requests.post(base + "/api/tts", timeout=180, json={
            "text": "这是通过HTTP接口用已保存音色合成的语音，不需要上传参考音频。",
            "spk": voice, "speed": 1.0,
        })
        r.raise_for_status()
        check_wav(r.content, "api_tts.wav")
        save("api_tts.wav", r.content)

        print("[4] POST /v1/audio/speech")
        r = requests.post(base + "/v1/audio/speech", timeout=180, json={
            "model": "fun-cosyvoice3",
            "input": "这是OpenAI兼容接口的测试语音。",
            "voice": voice,
        })
        r.raise_for_status()
        check_wav(r.content, "api_openai.wav")
        save("api_openai.wav", r.content)

    print("[5] POST /api/tts/upload")
    with open(_env.PROMPT_WAV, "rb") as f:
        r = requests.post(base + "/api/tts/upload", timeout=300,
                          data={"text": "这是临时上传参考音频的接口测试。",
                                "prompt_text": "希望你以后能够做的比我还好呦。",
                                "mode": "zero_shot"},
                          files={"prompt_wav": ("prompt.wav", f, "audio/wav")})
    r.raise_for_status()
    check_wav(r.content, "api_upload.wav")
    save("api_upload.wav", r.content)

    print("[6] 错误处理：不存在的音色")
    r = requests.post(base + "/api/tts", timeout=30, json={"text": "x", "spk": "__nope__"})
    if r.status_code != 404:
        raise SystemExit("期望 404，实际 %d" % r.status_code)
    print("  ", r.status_code, r.json().get("detail"))

    print("[7] GET /api/tester")
    r = requests.get(base + "/api/tester", timeout=30)
    r.raise_for_status()
    if "CosyVoice API 测试台" not in r.text or "/api/tts/upload" not in r.text:
        raise SystemExit("测试台页面内容不完整")
    print("  ", r.status_code, r.headers.get("content-type"), "%d bytes" % len(r.content))
    r = requests.get(base + "/api/tester/sample.wav", timeout=30)
    r.raise_for_status()
    check_wav(r.content, "tester sample.wav")

    print("API OK")


if __name__ == "__main__":
    main()
