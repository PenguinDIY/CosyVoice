# -*- coding: utf-8 -*-
"""验证显存/内存换出：换出 -> TTS 自动回载 -> 手动加载/换出。

用法：
    python local/test-offload.py [--url http://127.0.0.1:50000] [--voice my_voice]

要求服务已启用显存换出管理（`/api/health` 有 `offload` 字段；空闲自动换出默认关闭，不影响本测试）。
脚本不会修改服务配置，测完把模型留在换出状态。
"""
import argparse
import sys
import time

import requests


def health(base):
    response = requests.get(base + "/api/health", timeout=20)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data.get("offload"), dict):
        raise SystemExit("服务未启用显存换出（/api/health 没有 offload 字段）")
    return data


def check_wav(content, label):
    if not content.startswith(b"RIFF"):
        raise SystemExit("%s: 返回的不是 WAV（前 4 字节 %r）" % (label, content[:4]))
    print("  %-22s %7d bytes  RIFF OK" % (label, len(content)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:50000")
    parser.add_argument("--voice", default="")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    print("[1] 初始状态")
    data = health(base)
    off = data["offload"]
    print("  state=%s loaded=%s torch=%.1fMB gaming=%s"
          % (off["state"], off["loaded"], off["torch_vram_allocated_mb"],
             off.get("game_process")))

    print("[2] POST /api/offload")
    response = requests.post(base + "/api/offload", params={"wait": "true", "timeout": 60}, timeout=90)
    if response.status_code == 409:
        raise SystemExit("仍有请求在运行，稍后重试")
    response.raise_for_status()
    off = response.json()["offload"]
    if off["loaded"] or off["state"] != "offloaded":
        raise SystemExit("换出失败: %s" % off)
    print("  state=%s torch=%.1fMB" % (off["state"], off["torch_vram_allocated_mb"]))

    print("[3] 换出状态下 POST /api/tts（应自动加载回显存）")
    voices = requests.get(base + "/api/voices", timeout=20).json().get("voices", [])
    if not voices:
        raise SystemExit("没有已保存音色，先在 WebUI 保存一个")
    voice = args.voice or voices[0]
    started = time.time()
    response = requests.post(base + "/api/tts", timeout=300, json={
        "text": "这是显存换出测试，模型从内存搬回显卡后合成语音。",
        "spk": voice, "speed": 1.0, "format": "wav",
    })
    if response.status_code == 503:
        raise SystemExit("被游戏保护拦截（%s）；请退出全屏游戏，或用 -AvoidGaming 0 重启后重试"
                         % response.json().get("detail"))
    response.raise_for_status()
    check_wav(response.content, "api_tts.wav")
    print("  elapsed=%.1fs" % (time.time() - started))
    off = health(base)["offload"]
    if not off["loaded"] or off["state"] != "loaded":
        raise SystemExit("TTS 后模型没有回到显存: %s" % off)
    if off["active_requests"]:
        raise SystemExit("请求结束后活动计数未归零: %s" % off)

    print("[4] 手动加载 / 换出")
    response = requests.post(base + "/api/load", timeout=90)
    response.raise_for_status()
    if not response.json()["offload"]["loaded"]:
        raise SystemExit("手动加载失败")
    response = requests.post(base + "/api/offload", params={"timeout": 60}, timeout=90)
    response.raise_for_status()
    off = response.json()["offload"]
    if off["loaded"] or off["state"] != "offloaded":
        raise SystemExit("手动换出失败: %s" % off)

    print("OFFLOAD OK")


if __name__ == "__main__":
    sys.exit(main())
