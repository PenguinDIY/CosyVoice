# -*- coding: utf-8 -*-
"""local/ 下所有脚本共享的路径解析。

默认目录布局（可通过环境变量覆盖）::

    <BASE>\
    ├─ CosyVoice\        <- 本仓库
    ├─ models\Fun-CosyVoice3-0.5B\
    └─ outputs\

环境变量：
    COSYVOICE_ROOT   部署根目录（默认取仓库的上一级）
    COSYVOICE_MODEL  模型目录（默认 <BASE>/models/Fun-CosyVoice3-0.5B）
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BASE = os.environ.get("COSYVOICE_ROOT") or os.path.dirname(REPO)
MODEL = os.environ.get("COSYVOICE_MODEL") or os.path.join(BASE, "models", "Fun-CosyVoice3-0.5B")
OUT = os.path.join(BASE, "outputs")
PROMPT_WAV = os.path.join(REPO, "asset", "zero_shot_prompt.wav")

# CosyVoice3 要求 prompt_text 带该前缀，缺失会导致 LLM 线程断言失败（页面无响应）
PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"
SAMPLE_PROMPT_TEXT = PROMPT_PREFIX + "希望你以后能够做的比我还好呦。"


def setup_path():
    """把仓库与 Matcha-TTS 加入 sys.path，并返回 MODEL 路径。"""
    for p in (REPO, os.path.join(REPO, "third_party", "Matcha-TTS")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.makedirs(OUT, exist_ok=True)
    return MODEL


def require_model(path=None):
    path = path or MODEL
    if not os.path.isdir(path):
        raise SystemExit("模型目录不存在: %s\n请先运行 local/download-model.ps1" % path)
    return path
