# -*- coding: utf-8 -*-
"""对外 HTTP API：挂在 Gradio WebUI 同一个进程上，共享已加载的模型实例。

这样不需要第二个模型实例（8GB 显存跑两份会 OOM），也没有跨进程序列化开销。

路由：
    GET  /api/health          健康检查 + 模型信息 + 可用音色
    GET  /api/voices          已保存音色列表
    POST /api/tts             JSON，用已保存音色合成（最快路径）
    POST /api/tts/upload      multipart，临时上传参考音频合成（zero_shot / cross_lingual / instruct）
    POST /v1/audio/speech     OpenAI 兼容格式
    GET  /api/docs            Swagger 交互文档

所有合成接口直接返回 audio/wav。
"""
import io
import os
import tempfile

import torch
import torchaudio
from fastapi import File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"


def _ensure_prefix(text, kind="prompt"):
    """CosyVoice3 要求 prompt_text / instruct 带 <|endofprompt|>，缺失会导致 LLM 线程静默退出。"""
    text = (text or "").strip()
    if not text:
        return ""
    if "<|endofprompt|>" in text:
        return text
    if kind == "instruct":
        return "You are a helpful assistant. " + text + "<|endofprompt|>"
    return PROMPT_PREFIX + text


def _speech_to_wav(speech, sample_rate):
    """输出 16-bit PCM WAV：兼容性最好，避免部分播放器/ASR 库不认 float32。"""
    buf = io.BytesIO()
    torchaudio.save(buf, speech, sample_rate, format="wav",
                    encoding="PCM_S", bits_per_sample=16)
    return buf.getvalue()


def _collect(generator, sample_rate):
    """把分块输出拼成一段波形（流式参数也走这里，最终仍返回完整 wav）。"""
    chunks = [out["tts_speech"] for out in generator]
    if not chunks:
        raise HTTPException(status_code=500, detail="模型未产生音频")
    speech = torch.concat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
    return Response(content=_speech_to_wav(speech, sample_rate), media_type="audio/wav")


class TTSRequest(BaseModel):
    text: str
    spk: str = ""
    speed: float = 1.0


class SpeechRequest(BaseModel):
    model: str = "fun-cosyvoice3"
    input: str
    voice: str = "default"
    response_format: str = "wav"
    speed: float = 1.0


def mount_api(app, cosyvoice, model_dir=""):
    sample_rate = cosyvoice.sample_rate

    def voices():
        return cosyvoice.list_available_spks()

    @app.get("/api/health", tags=["meta"])
    def health():
        return {
            "status": "ok",
            "model_dir": model_dir,
            "sample_rate": sample_rate,
            "voices": voices(),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }

    @app.get("/api/voices", tags=["meta"])
    def list_voices():
        return {"voices": voices()}

    @app.post(
        "/api/tts",
        tags=["tts"],
        response_class=Response,
        responses={200: {"content": {"audio/wav": {}}}},
        summary="用已保存音色合成",
    )
    def tts(req: TTSRequest):
        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="text 不能为空")
        spk = (req.spk or "").strip()
        if not spk:
            raise HTTPException(
                status_code=400,
                detail="需要 spk 参数（已保存音色名）。临时用参考音频请改用 POST /api/tts/upload",
            )
        if spk not in voices():
            raise HTTPException(status_code=404, detail="音色不存在: %s（可选: %s）" % (spk, ", ".join(voices()) or "无"))
        gen = cosyvoice.inference_zero_shot(
            text, "", "", zero_shot_spk_id=spk, stream=False, speed=float(req.speed))
        return _collect(gen, sample_rate)

    @app.post(
        "/api/tts/upload",
        tags=["tts"],
        response_class=Response,
        responses={200: {"content": {"audio/wav": {}}}},
        summary="临时上传参考音频合成",
    )
    async def tts_upload(
        text: str = Form(..., description="要合成的文本"),
        prompt_wav: UploadFile = File(..., description="参考音频（>=16kHz，3-30 秒）"),
        prompt_text: str = Form("", description="参考音频的逐字稿，zero_shot 模式必填"),
        instruct: str = Form("", description="风格指令，如「请用四川话表达。」"),
        mode: str = Form("zero_shot", description="zero_shot | cross_lingual | instruct"),
        speed: float = Form(1.0),
    ):
        text = (text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="text 不能为空")

        raw = await prompt_wav.read()
        if not raw:
            raise HTTPException(status_code=400, detail="prompt_wav 为空")
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            tmp.write(raw)
            tmp.close()
            path = tmp.name

            if mode == "cross_lingual":
                gen = cosyvoice.inference_cross_lingual(text, path, stream=False, speed=float(speed))
            elif mode == "instruct":
                instruction = _ensure_prefix(instruct, "instruct")
                if "<|endofprompt|>" not in instruction:
                    raise HTTPException(status_code=400, detail="instruct 模式需要 instruct 文本")
                gen = cosyvoice.inference_instruct2(text, instruction, path, stream=False, speed=float(speed))
            else:
                pt = _ensure_prefix(prompt_text, "prompt")
                if not pt:
                    raise HTTPException(status_code=400, detail="zero_shot 模式需要 prompt_text（参考音频逐字稿）")
                gen = cosyvoice.inference_zero_shot(text, pt, path, stream=False, speed=float(speed))
            return _collect(gen, sample_rate)
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    @app.post(
        "/v1/audio/speech",
        tags=["openai"],
        response_class=Response,
        summary="OpenAI 兼容接口",
    )
    def openai_speech(req: SpeechRequest):
        text = (req.input or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="input 不能为空")
        if req.response_format.lower() not in ("wav",):
            raise HTTPException(status_code=400, detail="当前仅支持 response_format=wav")
        name = (req.voice or "").strip()
        avail = voices()
        if name in ("", "default"):
            if not avail:
                raise HTTPException(status_code=400, detail="尚无已保存音色，请先在 WebUI 保存或改用 /api/tts/upload")
            name = avail[0]
        if name not in avail:
            raise HTTPException(status_code=404, detail="音色不存在: %s（可选: %s）" % (name, ", ".join(avail)))
        gen = cosyvoice.inference_zero_shot(
            text, "", "", zero_shot_spk_id=name, stream=False, speed=float(req.speed))
        return _collect(gen, sample_rate)

    return app
