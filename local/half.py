# -*- coding: utf-8 -*-
"""把推理权重真正转成 fp16（半精度），而不是只开 autocast。

背景：本仓库的 `AutoModel(fp16=True)` 只启用 `torch.cuda.amp.autocast`，
权重仍是 fp32 常驻，显存反而比 fp32 更高（autocast 的 fp16 权重副本 +
kernel workspace 是额外开销）。要真正省显存必须把模块本身转半精度。

实测（RTX 5060 8GB，CosyVoice3-0.5B，同一句 6 秒中文）：

    配置                        峰值显存   RTF
    fp32 权重，不开 autocast     3.33 GB   0.84
    fp32 权重 + autocast         4.20 GB   0.97
    fp16 权重 + autocast         1.71 GB   0.78

注意：转半精度后必须同时保留 autocast（fp16=True），否则前端产出的
fp32 特征与 fp16 权重做 matmul 会报 dtype 不匹配。
"""
import logging

import torch

logger = logging.getLogger(__name__)

# CosyVoice3Model 上承载主干权重的三个子模块
_DEFAULT_MODULES = ("llm", "flow", "hift")


def to_half(model, modules=_DEFAULT_MODULES):
    """把 model 下的指定子模块转为 float16，返回转换成功的模块名列表。

    `model` 可以是 AutoModel 实例，也可以是它的 `.model`（CosyVoice3Model）。
    """
    inner = getattr(model, "model", model)
    done = []
    for name in modules:
        mod = getattr(inner, name, None)
        if mod is None:
            logger.warning("to_half: 跳过不存在的模块 %s", name)
            continue
        try:
            mod.half()
            dtype = next(mod.parameters()).dtype
        except StopIteration:
            continue
        except Exception as exc:                                  # noqa: BLE001
            logger.warning("to_half: %s 转换失败，保持原精度（%s）", name, exc)
            continue
        done.append(name)
        logger.info("to_half: %s -> %s", name, dtype)
    torch.cuda.empty_cache()
    return done


def vram_gb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / 1024 ** 3
