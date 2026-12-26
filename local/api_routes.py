# -*- coding: utf-8 -*-
"""对外 HTTP API：挂在 Gradio WebUI 同一个进程上，共享已加载的模型实例。

这样不需要第二个模型实例（8GB 显存跑两份会 OOM），也没有跨进程序列化开销。

路由：
    GET  /api/health          健康检查 + 模型信息 + 可用音色
    GET  /api/voices          已保存音色列表
    POST /api/tts             JSON，用已保存音色合成
    POST /api/tts/upload      multipart，临时上传参考音频合成
    POST /v1/audio/speech     OpenAI 兼容格式
    GET  /api/docs            Swagger 交互文档
    GET  /api/tester          浏览器 API 测试台（local/api_tester.html）
    GET  /api/tester/sample.wav  测试台示例参考音频
    POST /api/offload         立即把模型从显存换出到内存（释放显存）
    POST /api/load            把模型重新加载到显存（游戏保护生效时可 force）

输出格式（stream=false / stream=true 都支持）：
    wav  完整 WAV（24kHz/mono/16bit），一次性返回
    pcm  裸 PCM_S16LE 裸流，采样率见响应头 X-Sample-Rate，实时对话首选
    stream=true 时用 HTTP chunked 边生成边推，首块到达即可播放。

并发：单模型实例，所有推理经同一把锁串行化，避免多路请求争抢 GPU。
"""
import io
import os
import struct
import tempfile
import threading

import torch
import torchaudio
from fastapi import File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from offload import ModelBusyError, ModelPausedError, OffloadError

HERE = os.path.dirname(os.path.abspath(__file__))
TESTER_HTML = os.path.join(HERE, "api_tester.html")
SAMPLE_WAV = os.path.join(os.path.dirname(HERE), "asset", "zero_shot_prompt.wav")

PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"

# 单实例模型：同一时刻只允许一个推理，避免显存抖动与互相拖慢
_GPU_LOCK = threading.Lock()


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


def _to_pcm16(speech):
    """float 波形 -> int16 裸字节（小端）。"""
    return (speech.clamp(-1.0, 1.0) * 32767.0).to(torch.int16).contiguous().numpy().tobytes()


def _wav_bytes(speech, sample_rate):
    """完整 WAV，16-bit PCM：兼容性最好，避免部分播放器/ASR 库不认 float32。"""
    buf = io.BytesIO()
    torchaudio.save(buf, speech, sample_rate, format="wav",
                    encoding="PCM_S", bits_per_sample=16)
    return buf.getvalue()


def _streaming_wav_header(sample_rate, channels=1, bits=16):
    """长度未知的 WAV 头：RIFF/data 长度填 0xFFFFFFFF，解码器读到流结束为止。"""
    unknown = 0xFFFFFFFF
    block_align = channels * bits // 8
    byte_rate = sample_rate * block_align
    return (b"RIFF" + struct.pack("<I", unknown) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate,
                                    byte_rate, block_align, bits)
            + b"data" + struct.pack("<I", unknown))


def _audio_headers(sample_rate, fmt):
    return {
        "X-Sample-Rate": str(sample_rate),
        "X-Channels": "1",
        "X-Bit-Depth": "16",
        "X-Audio-Format": "pcm_s16le" if fmt == "pcm" else "wav",
        "Cache-Control": "no-store",
        # 让反向代理（nginx 等）不要缓冲，否则流式失效
        "X-Accel-Buffering": "no",
    }


def _collect(generator, sample_rate, fmt):
    with _GPU_LOCK:
        chunks = [out["tts_speech"] for out in generator]
    if not chunks:
        raise HTTPException(status_code=500, detail="模型未产生音频")
    speech = torch.concat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
    if fmt == "pcm":
        return Response(content=_to_pcm16(speech), media_type="audio/L16",
                        headers=_audio_headers(sample_rate, "pcm"))
    return Response(content=_wav_bytes(speech, sample_rate), media_type="audio/wav",
                    headers=_audio_headers(sample_rate, "wav"))


def _stream(generator, sample_rate, fmt):
    """边生成边推：首块到达即可播放，不必等整句结束。"""

    def body():
        header = b""
        if fmt == "wav":
            header = _streaming_wav_header(sample_rate)
        first = True
        with _GPU_LOCK:
            for out in generator:
                speech = out["tts_speech"]
                data = _to_pcm16(speech)
                if first and header:
                    yield header
                    first = False
                elif first:
                    first = False
                if data:
                    yield data

    media = "audio/L16" if fmt == "pcm" else "audio/wav"
    return StreamingResponse(body(), media_type=media,
                             headers=_audio_headers(sample_rate, fmt))


def _respond(generator, sample_rate, fmt, stream):
    return _stream(generator, sample_rate, fmt) if stream else _collect(generator, sample_rate, fmt)


class TTSRequest(BaseModel):
    text: str
    spk: str = ""
    speed: float = 1.0
    format: str = "wav"      # wav | pcm
    stream: bool = False


class SpeechRequest(BaseModel):
    model: str = "fun-cosyvoice3"
    input: str
    voice: str = "default"
    response_format: str = "wav"   # wav | pcm
    speed: float = 1.0
    stream: bool = False


def mount_api(app, cosyvoice, model_dir="", offloader=None, startup_ms=None, *, runtime=False):
    sample_rate = cosyvoice.sample_rate

    def _infer(fn, *args, **kwargs):
        """调用推理入口；游戏保护/加载失败转成明确的 HTTP 错误。"""
        try:
            return fn(*args, **kwargs)
        except ModelPausedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (ModelBusyError, OffloadError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    app.description = (app.description or "") + (
        "\n\n**浏览器 API 测试台：** [打开 /api/tester](/api/tester)"
        + (" · 参考音频请在独立 Studio 中处理。" if runtime else " · 支持健康检查、音色、上传参考音频、OpenAI 兼容与流式播放。")
    )

    def voices():
        return cosyvoice.list_available_spks()

    def norm_fmt(fmt, default="wav"):
        fmt = (fmt or default).strip().lower()
        if fmt not in ("wav", "pcm"):
            raise HTTPException(status_code=400, detail="format 仅支持 wav 或 pcm")
        return fmt

    @app.get("/api/tester", tags=["meta"], summary="浏览器 API 测试台")
    def tester():
        """打开单页测试台：可交互调用本服务所有 HTTP API，并实时播放流式 PCM。"""
        if not os.path.isfile(TESTER_HTML):
            raise HTTPException(status_code=500, detail="测试台页面不存在: %s" % TESTER_HTML)
        return FileResponse(
            TESTER_HTML,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/tester/sample.wav", include_in_schema=False)
    def tester_sample():
        if not os.path.isfile(SAMPLE_WAV):
            raise HTTPException(status_code=404, detail="示例参考音频不存在: %s" % SAMPLE_WAV)
        return FileResponse(SAMPLE_WAV, media_type="audio/wav",
                            filename="zero_shot_prompt.wav",
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/health", tags=["meta"])
    def health():
        offload = offloader.status() if offloader is not None else None
        loaded = bool(offload["loaded"]) if offload is not None else bool(torch.cuda.is_available())
        return {
            "status": "ok",
            "mode": "runtime" if runtime else "full",
            "model_dir": model_dir,
            "sample_rate": sample_rate,
            "voices": voices(),
            "device": "cuda" if (torch.cuda.is_available() and loaded) else "cpu",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "streaming": True,
            "formats": ["wav", "pcm"],
            "offload": offload,
            "startup_ms": startup_ms if startup_ms is not None else {"total": 0},
            "weight_cache": vars(cosyvoice).get('weight_cache'),
        }

    @app.post("/api/offload", tags=["offload"], summary="立即释放显存（模型搬到内存）")
    def offload_now(wait: bool = True, timeout: float = 30.0):
        if offloader is None:
            raise HTTPException(status_code=501, detail="该实例未启用显存换出管理")
        try:
            changed = offloader.offload(wait=wait, timeout=timeout)
        except ModelBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OffloadError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"ok": True, "changed": bool(changed), "offload": offloader.status()}

    @app.post("/api/load", tags=["offload"], summary="把模型加载回显存")
    def load_now(force: bool = False):
        if offloader is None:
            raise HTTPException(status_code=501, detail="该实例未启用显存换出管理")
        try:
            changed = offloader.load(force=force)
        except ModelPausedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except OffloadError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"ok": True, "changed": bool(changed), "offload": offloader.status()}

    @app.get("/api/voices", tags=["meta"])
    def list_voices():
        return {"voices": voices()}

    @app.post(
        "/api/tts",
        tags=["tts"],
        responses={200: {"content": {"audio/wav": {}, "audio/L16": {}}}},
        summary="用已保存音色合成（支持流式）",
    )
    def tts(req: TTSRequest):
        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="text 不能为空")
        fmt = norm_fmt(req.format)
        spk = (req.spk or "").strip()
        if not spk:
            raise HTTPException(
                status_code=400,
                detail="需要 spk 参数（已保存音色名）。临时用参考音频请改用 POST /api/tts/upload",
            )
        if spk not in voices():
            raise HTTPException(status_code=404, detail="音色不存在: %s（可选: %s）" % (spk, ", ".join(voices()) or "无"))
        gen = _infer(cosyvoice.inference_zero_shot,
                     text, "", "", zero_shot_spk_id=spk, stream=bool(req.stream), speed=float(req.speed))
        return _respond(gen, sample_rate, fmt, bool(req.stream))

    @app.post(
        "/api/tts/upload",
        include_in_schema=not runtime,
        tags=["tts"],
        responses={200: {"content": {"audio/wav": {}, "audio/L16": {}}}},
        summary="临时上传参考音频合成（支持流式）",
    )
    async def tts_upload(
        text: str = Form(..., description="要合成的文本"),
        prompt_wav: UploadFile = File(..., description="参考音频（>=16kHz，3-30 秒）"),
        prompt_text: str = Form("", description="参考音频的逐字稿，zero_shot 模式必填"),
        instruct: str = Form("", description="风格指令，如「请用四川话表达。」"),
        mode: str = Form("zero_shot", description="zero_shot | cross_lingual | instruct"),
        speed: float = Form(1.0),
        format: str = Form("wav", description="wav | pcm"),
        stream: bool = Form(False, description="true 时边生成边推"),
    ):
        if runtime:
            raise HTTPException(409, detail="轻量服务只接收已提取的音色。请打开音色工作室，或使用完整 WebUI 启动方式。")
        text = (text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="text 不能为空")
        fmt = norm_fmt(format)

        raw = await prompt_wav.read()
        if not raw:
            raise HTTPException(status_code=400, detail="prompt_wav 为空")
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.write(raw)
        tmp.close()
        path = tmp.name

        try:
            if mode == "cross_lingual":
                gen = _infer(cosyvoice.inference_cross_lingual, text, path, stream=bool(stream), speed=float(speed))
            elif mode == "instruct":
                instruction = _ensure_prefix(instruct, "instruct")
                if "<|endofprompt|>" not in instruction:
                    raise HTTPException(status_code=400, detail="instruct 模式需要 instruct 文本")
                gen = _infer(cosyvoice.inference_instruct2, text, instruction, path, stream=bool(stream), speed=float(speed))
            else:
                pt = _ensure_prefix(prompt_text, "prompt")
                if not pt:
                    raise HTTPException(status_code=400, detail="zero_shot 模式需要 prompt_text（参考音频逐字稿）")
                gen = _infer(cosyvoice.inference_zero_shot, text, pt, path, stream=bool(stream), speed=float(speed))
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise

        if not stream:
            try:
                return _respond(gen, sample_rate, fmt, False)
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass

        # 流式时不能用 try/finally 立即删除临时文件：模型仍在后台读取
        wrapped = _cleanup_after(gen, path)
        return _respond(wrapped, sample_rate, fmt, True)

    def _cleanup_after(generator, path):
        try:
            for out in generator:
                yield out
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    @app.post(
        "/v1/audio/speech",
        tags=["openai"],
        summary="OpenAI 兼容接口（支持流式）",
    )
    def openai_speech(req: SpeechRequest):
        text = (req.input or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="input 不能为空")
        fmt = norm_fmt(req.response_format)
        name = (req.voice or "").strip()
        avail = voices()
        if name in ("", "default"):
            if not avail:
                raise HTTPException(status_code=400, detail="尚无已保存音色，请先在 WebUI 保存或改用 /api/tts/upload")
            name = avail[0]
        if name not in avail:
            raise HTTPException(status_code=404, detail="音色不存在: %s（可选: %s）" % (name, ", ".join(avail)))
        gen = _infer(cosyvoice.inference_zero_shot,
                     text, "", "", zero_shot_spk_id=name, stream=bool(req.stream), speed=float(req.speed))
        return _respond(gen, sample_rate, fmt, bool(req.stream))

    return app
