# -*- coding: utf-8 -*-
"""验证音色保存与复用：保存一段复刻音色，再用「预训练音色」模式直接合成。

用法：
    python test-save-spk.py [--name my_voice] [--url http://127.0.0.1:50000]

音色写入 <模型目录>/spk2info.pt，重启服务后依然可用。
"""
import argparse
import json
import os
import time

import requests

import _env


def upload(base, path):
    with open(path, "rb") as f:
        r = requests.post(base + "upload",
                          files={"files": (os.path.basename(path), f, "audio/wav")}, timeout=120)
    r.raise_for_status()
    return r.json()[0]


def call(base, api, data, timeout=300):
    r = requests.post(base + "call/" + api, json={"data": data}, timeout=60)
    r.raise_for_status()
    eid = r.json()["event_id"]
    out = []
    with requests.get(base + "call/" + api + "/" + eid, stream=True, timeout=timeout) as s:
        for line in s.iter_lines(decode_unicode=True):
            if line and line.startswith("data:"):
                try:
                    out.append(json.loads(line[5:].strip()))
                except Exception:
                    pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:50000")
    ap.add_argument("--name", default="my_voice")
    ap.add_argument("--wav", default=_env.PROMPT_WAV)
    ap.add_argument("--prompt-text", default=_env.SAMPLE_PROMPT_TEXT)
    args = ap.parse_args()

    base = args.url.rstrip("/") + "/gradio_api/"
    remote = upload(base, args.wav)
    fd = {"path": remote, "orig_name": os.path.basename(args.wav),
          "meta": {"_type": "gradio.FileData"}}

    res = call(base, "save_speaker", [args.name, args.prompt_text, fd, None], timeout=180)
    print("保存结果:", json.dumps(res[-1], ensure_ascii=False)[:300] if res else "空")

    t0 = time.time()
    res = call(base, "generate_audio", [
        "这是用保存好的音色念出来的句子，不需要再上传参考音频。",
        "预训练音色", args.name, "", None, None, "", 0, False, 1.0,
    ])
    print("复用生成耗时 %.1fs" % (time.time() - t0))
    hit = [x for x in res if isinstance(x, list) and x and isinstance(x[0], dict)]
    if not hit:
        raise SystemExit("复用音色未产生音频")
    print("OK ->", hit[0][0].get("path"))


if __name__ == "__main__":
    main()
