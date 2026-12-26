"""Studio transfers tensors, never file paths or Python objects. Runtime owns the voice library."""
import ipaddress
import math
import os
from pathlib import Path
import tempfile
import threading

import torch
from fastapi import File, Form, HTTPException, Request, UploadFile
from safetensors.torch import load

MAX_BYTES = 2 * 1024 * 1024
_TOKEN_KEYS = ('llm_prompt_speech_token', 'flow_prompt_speech_token')
_SEQUENCES = ('prompt_text', *_TOKEN_KEYS, 'prompt_speech_feat')
_EMBEDDINGS = ('llm_embedding', 'flow_embedding')
_FIELDS = {*_SEQUENCES, *(key + '_len' for key in _SEQUENCES), *_EMBEDDINGS}


def decode_features(blob, mode):
    if not blob or len(blob) > MAX_BYTES:
        raise ValueError('参考特征为空或过大')
    try:
        data = load(blob)
    except Exception as exc:
        raise ValueError('无法读取参考特征，请重新提取') from exc
    if set(data) != _FIELDS:
        raise ValueError('参考特征字段不匹配')
    for key in _SEQUENCES:
        value, length = data[key], data[key + '_len']
        if length.shape != (1,) or length.dtype != torch.int32:
            raise ValueError('参考特征长度字段无效')
        n = int(length.item())
        if key == 'prompt_speech_feat':
            if value.shape != (1, n, 80) or not 2 <= n <= 1500:
                raise ValueError('参考声学特征形状无效')
        else:
            limit = 512 if key == 'prompt_text' else 750
            vocab = 151936 if key == 'prompt_text' else 6561
            if value.shape != (1, n) or value.dtype != torch.int32 or not 0 <= n <= limit:
                raise ValueError('参考序列长度无效')
            if torch.any((value < 0) | (value >= vocab)):
                raise ValueError('参考 Token 超出词表')
    if mode != 'cross_lingual' and not (data['prompt_text'] == 151646).any():
        raise ValueError('参考文本缺少结束标记')
    if not torch.equal(data[_TOKEN_KEYS[0]], data[_TOKEN_KEYS[1]]) or (
            data[_TOKEN_KEYS[0]].size(1) * 2 != data['prompt_speech_feat'].size(1)):
        raise ValueError('语音 Token 与声学特征不匹配')
    for key in _EMBEDDINGS:
        if data[key].shape != (1, 192):
            raise ValueError('说话人特征形状无效')
    for key in (*_EMBEDDINGS, 'prompt_speech_feat'):
        if data[key].dtype != torch.float32 or not torch.isfinite(data[key]).all():
            raise ValueError('参考特征含非法数值')
    return data


class VoiceStore:
    def __init__(self, path, publish):
        self.path = Path(path)
        self.publish = publish
        self.lock = threading.Lock()

    def save(self, name, data, overwrite=False):
        name = name.strip()
        if not name or len(name) > 80 or not name.isprintable():
            raise ValueError('音色名称应为 1–80 个可打印字符')
        with self.lock:
            current = torch.load(self.path, map_location='cpu', weights_only=True) if self.path.exists() else {}
            if not isinstance(current, dict):
                raise ValueError('原音色库无效，未写入')
            if name in current and not overwrite:
                raise FileExistsError('同名音色已存在')
            current[name] = data
            self.path.parent.mkdir(exist_ok=True, parents=True)
            # Same filesystem: a failed save leaves both old disk and live voices intact.
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
                staging = Path(tmp.name)
            try:
                torch.save(current, staging)
                os.replace(staging, self.path)
            finally:
                staging.unlink(missing_ok=True)
            self.publish(current)
            return list(current)


def mount_studio_api(app, store, engine, respond):
    def feature_data(request, upload, mode):
        # Uvicorn must run with proxy_headers=False. Reject browser-originated saves.
        try:
            local = request.client and ipaddress.ip_address(request.client.host).is_loopback
        except ValueError:
            local = False
        if not local or 'origin' in request.headers or request.headers.getlist('x-cosyvoice-studio') != ['1']:
            raise HTTPException(403, '仅接受本机工作室的特征请求')
        try:
            return decode_features(upload.file.read(MAX_BYTES + 1), mode)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post('/internal/voices/save', include_in_schema=False)
    def save(request: Request, features: UploadFile = File(...), name: str = Form(...), overwrite: bool = Form(False)):
        data = feature_data(request, features, 'zero_shot')
        try:
            voices = store.save(name, data, overwrite)
        except FileExistsError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {'ok': True, 'voices': voices}

    @app.post('/internal/voices/preview', include_in_schema=False)
    def preview(request: Request, features: UploadFile = File(...), text: str = Form(...),
                mode: str = Form('zero_shot'), speed: float = Form(1.0), stream: bool = Form(False),
                format: str = Form('wav'), seed: int = Form(0)):
        if mode not in ('zero_shot', 'cross_lingual', 'instruct') or format not in ('wav', 'pcm'):
            raise HTTPException(400, '不支持的复刻模式或输出格式')
        if not text.strip() or not 0 <= seed < 2**32 or not math.isfinite(speed) or not 0.5 <= speed <= 2:
            raise HTTPException(400, '请检查合成文本、种子和语速')
        if stream and speed != 1:
            raise HTTPException(400, '非 1× 语速请关闭流式试听')
        data = feature_data(request, features, mode)
        if mode in ('cross_lingual', 'instruct'):
            del data['llm_prompt_speech_token'], data['llm_prompt_speech_token_len']
        if mode == 'cross_lingual':
            del data['prompt_text'], data['prompt_text_len']
            if '<|endofprompt|>' not in text:
                text = 'You are a helpful assistant.<|endofprompt|>' + text
        from offload import OffloadError
        try:
            generator = engine.inference_features(text, data, stream, speed, seed)
        except OffloadError as exc:
            raise HTTPException(503, str(exc)) from exc
        return respond(generator, engine.sample_rate, format, stream)
