# -*- coding: utf-8 -*-
"""端到端测试 WebUI 的 /generate_audio 接口（绕过浏览器，走 Gradio HTTP API）。

用法：
    python test-webui-http.py [--url http://127.0.0.1:50000]
                              [--text "..."] [--prompt-text "..."]
                              [--mode 3s极速复刻] [--wav 参考音频.wav] [--stream]
"""
import argparse
import json
import os

import requests

import _env


def upload(base, path):
    with open(path, "rb") as f:
        r = requests.post(base + "upload",
                          files={"files": (os.path.basename(path), f, "audio/wav")}, timeout=120)
    r.raise_for_status()
    return r.json()[0]


def call(base, api, data, timeout):
    r = requests.post(base + "call/" + api, json={"data": data}, timeout=60)
    r.raise_for_status()
    eid = r.json()["event_id"]
    events = []
    with requests.get(base + "call/" + api + "/" + eid, stream=True, timeout=timeout) as s:
        for line in s.iter_lines(decode_unicode=True):
            if line and line.startswith("data:"):
                try:
                    events.append(json.loads(line[5:].strip()))
                except Exception:
                    pass
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:50000")
    ap.add_argument("--text", default="这句话是用参考音频的音色念出来的测试，用来确认网页端能正常生成。")
    ap.add_argument("--prompt-text", default=_env.SAMPLE_PROMPT_TEXT)
    ap.add_argument("--mode", default="3s极速复刻")
    ap.add_argument("--wav", default=_env.PROMPT_WAV)
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args()

    base = args.url.rstrip("/") + "/gradio_api/"
    remote = upload(base, args.wav)
    print("uploaded ->", remote)
    fd = {"path": remote, "orig_name": os.path.basename(args.wav),
          "meta": {"_type": "gradio.FileData"}}

    events = call(base, "generate_audio", [
        args.text, args.mode, "", args.prompt_text, fd, None, "",
        0, args.stream, 1.0,
    ], timeout=600)

    n = 0
    for item in events:
        if isinstance(item, list) and item and isinstance(item[0], dict):
            p = item[0].get("path") or item[0].get("url")
            n += 1
            print("chunk %d -> %s" % (n, p))
    if n == 0:
        raise SystemExit("未收到音频，请检查 webui 日志（local/../setup 或控制台）")
    print("OK (%d chunk)" % n)


if __name__ == "__main__":
    main()
