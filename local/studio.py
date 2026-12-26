"""本机音色工作室。只提取参考特征；合成和音色库操作全部交给 Runtime。"""
import argparse
import asyncio
from contextlib import asynccontextmanager, contextmanager, suppress
from functools import partial
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import wave

# Windows：必须在 Gradio 之前加载 ORT，并保留 DLL 搜索路径的句柄。
import torch

if os.name == 'nt':
    _torch_dll = os.add_dll_directory(str(Path(torch.__file__).parent / 'lib'))
import onnxruntime  # noqa: F401  isort:skip
import requests
from safetensors.torch import save

if __package__:
    from . import _env
else:
    import _env

HOST = '127.0.0.1'
RUNTIME_URL = 'http://127.0.0.1:50000'
RATE = 24000
END = '<|endofprompt|>'
MODES = [('零样本复刻', 'zero_shot'), ('跨语种复刻', 'cross_lingual'), ('自然语言控制', 'instruct')]


def build_frontend(model_dir):
    """按 Fun-CosyVoice3-0.5B 的配置单独构建前端，不实例化整份 YAML，不读 spk2info。"""
    root = Path(model_dir).resolve()
    tokenizer_dir = root / 'CosyVoice-BlankEN'
    if not tokenizer_dir.is_dir():
        raise ValueError(f'找不到本地 tokenizer：{tokenizer_dir}')
    for directory in (_env.REPO, os.path.join(_env.REPO, 'third_party', 'Matcha-TTS')):
        if directory not in sys.path:
            sys.path.insert(0, directory)
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
    from matcha.utils.audio import mel_spectrogram

    tokenizer = partial(get_qwen_tokenizer, token_path=str(tokenizer_dir),
                        skip_special_tokens=True, version='cosyvoice3')
    mel = partial(mel_spectrogram, n_fft=1920, num_mels=80, sampling_rate=RATE,
                  hop_size=480, win_size=1920, fmin=0, fmax=None, center=False)
    return CosyVoiceFrontEnd(tokenizer, mel, str(root / 'campplus.onnx'),
                             str(root / 'speech_tokenizer_v3.onnx'), allowed_special='all')


def _prompt(mode, prompt_text, instruct):
    if mode == 'cross_lingual':
        return ''
    if mode == 'instruct':
        text = (instruct or '').strip()
        if not text:
            raise ValueError('请填写自然语言指令。')
        return text if END in text else 'You are a helpful assistant. ' + text + END
    if mode != 'zero_shot':
        raise ValueError('未知复刻模式。')
    text = (prompt_text or '').strip()
    if not text:
        raise ValueError('请填写参考音频的逐字稿。')
    return text if END in text else _env.PROMPT_PREFIX + text


def extract_features(frontend, wav_path, prompt_text='', mode='zero_shot', instruct=''):
    """从本地音频提取十个字段，返回可直接传给 RuntimeClient 的 safetensors 字节。"""
    prompt = _prompt(mode, prompt_text, instruct)
    data = frontend.frontend_zero_shot('', prompt, os.fspath(wav_path), RATE, '')
    # 原前端的两组 token、长度及 embedding 共享存储；mel 还可能是转置切片。
    return save({k: v.detach().cpu().contiguous().clone() for k, v in data.items()
                 if k not in ('text', 'text_len')})


class RuntimeClient:
    """仅允许固定的回环地址；不跟随重定向，不继承系统代理。"""

    def __init__(self, runtime_url=RUNTIME_URL):
        match = re.fullmatch(r'http://(127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?/?', runtime_url)
        if not match or not 1 <= int(match[2] or 80) <= 65535:
            raise ValueError('Runtime URL 必须是本机 HTTP 地址，例如 ' + RUNTIME_URL)
        self.url = runtime_url.rstrip('/').replace('localhost', HOST)

    @contextmanager
    def _request(self, method, path, **kwargs):
        with requests.Session() as session:
            session.trust_env = False
            try:
                with session.request(method, self.url + path, allow_redirects=False,
                                     timeout=(5, 300), **kwargs) as response:
                    if response.status_code != 200:
                        try:
                            detail = response.json()['detail']
                        except (KeyError, TypeError, ValueError):
                            detail = response.reason
                        if response.status_code == 409 and path.endswith('/save'):
                            detail = f'{detail} 如需覆盖，请在确认栏再次输入完整音色名称。'
                        raise RuntimeError(f'Runtime {response.status_code}：{detail}')
                    yield response
            except requests.RequestException as exc:
                raise RuntimeError(f'无法连接或读取 Runtime（{self.url}），请检查服务。') from exc

    def voices(self):
        with self._request('GET', '/api/voices') as response:
            return response.json()['voices']

    def _features(self, action, features, data):
        if not isinstance(features, bytes):
            raise TypeError('features 必须为 safetensors 字节。')
        return self._request('POST', '/internal/voices/' + action, data=data,
                             headers={'X-CosyVoice-Studio': '1'}, stream=True,
                             files={'features': ('features.safetensors', features, 'application/octet-stream')})

    def save(self, name, features, overwrite=False):
        if not isinstance(overwrite, bool):
            raise TypeError('overwrite 必须为布尔值。')
        with self._features('save', features, {'name': name, 'overwrite': overwrite}) as response:
            result = response.json()
            if result.get('ok') is not True:
                raise RuntimeError('Runtime 未确认保存成功。')
            return result

    @staticmethod
    def _audio(request, stream):
        """非流式返回单个完整 WAV；流式逐块返回 24 kHz 单声道 S16LE。"""
        with request as response:
            if stream and response.headers.get('X-Sample-Rate', str(RATE)) != str(RATE):
                raise RuntimeError('Runtime 返回的采样率不是 24 kHz。')
            if stream:
                yield from response.iter_content(chunk_size=None)
            else:
                yield response.content

    def preview(self, features, mode, text, speed=1.0, stream=False, seed=0):
        if mode == 'cross_lingual' and END not in text:
            text = _env.PROMPT_PREFIX + text
        data = dict(mode=mode, text=text, speed=speed, stream=stream,
                    format='pcm' if stream else 'wav', seed=int(seed))
        return self._audio(self._features('preview', features, data), stream)

    def tts(self, spk, text, speed=1.0, stream=False):
        data = dict(spk=spk, text=text, speed=speed, stream=stream, format='pcm' if stream else 'wav')
        return self._audio(self._request('POST', '/api/tts', json=data, stream=True), stream)


def _wav_segments(chunks):
    """Gradio 的流式 Audio 要求每块是独立可解码的音频，不能直接传裸 PCM。"""
    def encode(pcm):
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as out:
            out.setparams((1, 2, RATE, 0, 'NONE', ''))
            out.writeframes(pcm)
        return buf.getvalue()

    pending = bytearray()
    for chunk in chunks:
        pending.extend(chunk)
        # TCP 读边界不一定落在采样点上；合并小包，避免每个小包都启动转码器。
        if len(pending) >= RATE // 2:
            size = len(pending) // 2 * 2
            yield encode(pending[:size])
            del pending[:size]
    if len(pending) % 2:
        raise RuntimeError('Runtime 的 PCM 音频不完整。')
    if pending:
        yield encode(pending)


# 仅真实的输入、点击和滚动续期。页面挂着不动时，Gradio 心跳和健康轮询不算操作。
_ACTIVITY_JS = """() => {
    let last = 0;
    const touch = (e) => {
        if (!e.isTrusted || Date.now() - last < 1000) return;
        last = Date.now();
        fetch('/api/activity', {method: 'POST', headers: {'X-Studio-Activity': '1'}}).catch(() => {});
    };
    for (const event of ['pointerdown', 'keydown', 'input', 'wheel'])
        document.addEventListener(event, touch, {capture: true, passive: true});
}"""


def _build_ui(gr, model_dir, client):
    frontend = None

    def features(audio, transcript, mode='zero_shot', instruction=''):
        nonlocal frontend
        # 关闭事件的自动预处理，只接受本次进程经 Gradio 上传/录制的文件，拒绝 URL 和任意路径。
        path = audio.get('path') if isinstance(audio, dict) else None
        if not isinstance(path, str) or path not in demo.upload_file_set:
            raise ValueError('请先上传或录制参考音频。')
        import soundfile as sf
        info = sf.info(path)
        if info.samplerate < 16000 or not 0 < info.duration <= 30:
            raise ValueError('请使用采样率不低于 16 kHz、时长不超过 30 秒的参考音频。')
        _prompt(mode, transcript, instruction)
        if frontend is None:
            frontend = build_frontend(model_dir)
        return extract_features(frontend, path, transcript, mode, instruction)

    def refresh(current=None):
        try:
            names = client.voices()
            selected = current if current in names else next(iter(names), None)
            return gr.update(choices=names, value=selected)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def save_voice(name, confirm, audio, transcript):
        try:
            name = (name or '').strip()
            confirm = (confirm or '').strip()
            if not name:
                raise ValueError('请输入音色名称。')
            if confirm and confirm != name:
                raise ValueError('确认栏与音色名称不一致，未保存。')
            result = client.save(name, features(audio, transcript), overwrite=confirm == name)
            return gr.update(choices=result['voices'], value=name), '', f'已保存并选中：{name}'
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def synthesize(stream, mode, spk, text, speed, seed, audio, transcript, instruction):
        text = (text or '').strip()
        if not text:
            raise ValueError('请输入要合成的文本。')
        speed = 1.0 if stream else float(speed)
        if mode == 'saved':
            if not spk:
                raise ValueError('请先选择已保存音色。')
            return client.tts(spk, text, speed, stream)
        blob = features(audio, transcript, mode, instruction)
        return client.preview(blob, mode, text, speed, stream, seed)

    def full_audio(*inputs):
        try:
            # 5.4 的 Audio(bytes) 会命名成无扩展名的 audio，浏览器无法据此识别 WAV。
            wav = b''.join(synthesize(False, *inputs))
            return gr.processing_utils.save_bytes_to_cache(wav, 'preview.wav', result.GRADIO_CACHE)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def stream_audio(*inputs):
        try:
            yield from _wav_segments(synthesize(True, *inputs))
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title='CosyVoice · 音色工作室', js=_ACTIVITY_JS, analytics_enabled=False) as demo:
        gr.Markdown('# 音色工作室\n使用本人或已获授权的声音。临时试听不会保存音色。')
        with gr.Row():
            with gr.Column():
                gr.Markdown('### 参考声音')
                audio = gr.Audio(sources=['upload', 'microphone'], type='filepath',
                                 label='上传或录音 · 建议 3–30 秒，至少 16 kHz')
                transcript = gr.Textbox(label='参考音频逐字稿 · 零样本和保存必填', lines=2)
                instruction = gr.Textbox(label='自然语言指令 · 仅自然语言控制使用', placeholder='请用广东话表达。')
                with gr.Accordion('保存参考音色', open=False):
                    gr.Markdown('保存使用参考音频和逐字稿，不使用风格指令。')
                    name = gr.Textbox(label='音色名称')
                    confirm = gr.Textbox(label='确认覆盖 · 新增时留空，覆盖时再次输入完整名称')
                    store = gr.Button('保存音色')
                    status = gr.Textbox(label='保存结果', interactive=False)
            with gr.Column():
                gr.Markdown('### 合成试听')
                mode = gr.Radio([('已保存音色', 'saved')] + MODES, value='zero_shot', label='试听模式')
                with gr.Row():
                    spk = gr.Dropdown(choices=[], label='已保存音色 · 仅第一种模式使用', interactive=True, scale=3)
                    reload_button = gr.Button('刷新音色', scale=1)
                text = gr.Textbox(label='合成文本', lines=3, placeholder='输入想让它说的新内容。跨语种时请使用另一种语言。')
                seed = gr.Number(label='临时试听随机种子', value=0, precision=0, minimum=0, maximum=2**31 - 1)
                with gr.Tab('完整音频'):
                    speed = gr.Slider(0.5, 2, value=1, step=0.1, label='语速')
                    generate = gr.Button('合成试听', variant='primary')
                    result = gr.Audio(label='合成结果', autoplay=True, interactive=False)
                with gr.Tab('流式试听 · 固定原速'):
                    play = gr.Button('流式合成试听', variant='primary')
                    live = gr.Audio(label='流式结果', streaming=True, autoplay=True, interactive=False)

        demo.load(refresh, outputs=spk)
        reload_button.click(refresh, [spk], spk, preprocess=False)
        inputs = [mode, spk, text, speed, seed, audio, transcript, instruction]
        serial = dict(preprocess=False, concurrency_id='studio', concurrency_limit=1)
        store.click(save_voice, [name, confirm, audio, transcript], [spk, confirm, status], **serial)
        generate.click(full_audio, inputs, result, **serial)
        play.click(stream_audio, inputs, live, **serial)
    return demo.queue(max_size=8, api_open=False)


class Activity:
    """所有读写都在 ASGI 事件循环上，涵盖上传、入队交接、等待及执行中的任务。"""
    def __init__(self, queue, idle_seconds):
        self.queue = queue
        self.idle_seconds = idle_seconds
        self.active = 0
        self.stopping = False
        self.touch()

    def touch(self):
        self.last = time.monotonic()

    def busy(self):
        return bool(self.active or len(self.queue) or self.queue.get_active_worker_count())

    def expired(self):
        if self.busy():
            self.touch()
            return False
        return self.idle_seconds > 0 and time.monotonic() - self.last >= self.idle_seconds


def create_app(model_dir, runtime_url=RUNTIME_URL, idle_seconds=600, on_shutdown=None, port=50060):
    """在运行中的事件循环创建 Gradio 5 的队列和锁。"""
    if idle_seconds < 0:
        raise ValueError('idle-seconds 不能为负数。')
    client = RuntimeClient(runtime_url)
    os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
    import gradio as gr
    from fastapi import FastAPI, HTTPException, Request, Response

    demo = _build_ui(gr, model_dir, client)
    activity = Activity(demo._queue, idle_seconds)

    def stop():
        activity.stopping = True
        if on_shutdown:
            on_shutdown()

    async def watch_idle():
        while not activity.stopping:
            await asyncio.sleep(min(1, idle_seconds / 2))
            if activity.expired():
                stop()

    @asynccontextmanager
    async def lifespan(app):
        activity.touch()
        task = asyncio.create_task(watch_idle()) if idle_seconds else None
        try:
            yield
        finally:
            if task:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.activity = activity

    @app.middleware('http')
    async def track_ui(request: Request, call_next):
        path = request.url.path
        if request.method == 'GET' and path == '/':
            activity.touch()
        if request.method != 'POST' or not path.startswith('/gradio_api/'):
            return await call_next(request)
        if activity.stopping:
            return Response(status_code=503)
        if 'origin' in request.headers and request.headers['origin'] != f'http://{HOST}:{port}':
            return Response(status_code=403)
        activity.active += 1
        try:
            return await call_next(request)
        finally:
            activity.active -= 1
            activity.touch()

    @app.post('/api/activity')
    async def interact(request: Request):
        if request.headers.get('x-studio-activity') != '1':
            raise HTTPException(403)
        activity.touch()
        return Response(status_code=204)

    @app.get('/api/health')
    async def health():
        return dict(status='ok', mode='studio', runtime_url=client.url,
                    idle_seconds=idle_seconds, busy=activity.busy())

    @app.post('/api/shutdown')
    async def shutdown(request: Request):
        if (not request.client or request.client.host not in (HOST, '::1') or 'origin' in request.headers
                or request.headers.getlist('x-soulmate-control') != ['1']):
            raise HTTPException(403, '仅允许本机控制脚本。')
        if activity.busy():
            raise HTTPException(409, '工作室仍有任务。')
        stop()
        return {'ok': True}

    # 显式指定根路径，否则 Gradio 5.4 从 /call/* 推算出的音频和播放列表 URL 会带多余前缀。
    return gr.mount_gradio_app(app, demo, path='/', root_path=f'http://{HOST}:{port}',
                               server_name=HOST, server_port=port, ssr_mode=False,
                               max_file_size='32mb', show_error=False)


async def serve(args):
    import uvicorn

    def shutdown():
        server.should_exit = True

    app = create_app(args.model_dir, args.runtime_url, args.idle_seconds, shutdown, args.port)
    # 不信任 X-Forwarded-For；空闲退出时不要让浏览器的 Gradio 心跳长连接阻止关停。
    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=args.port, proxy_headers=False,
                                           timeout_graceful_shutdown=2))
    await server.serve()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', default=_env.MODEL)
    parser.add_argument('--port', type=int, default=50060)
    parser.add_argument('--runtime-url', default=RUNTIME_URL)
    parser.add_argument('--idle-seconds', type=int, default=600, help='0 禁用空闲退出')
    args = parser.parse_args()
    # 每个工作室独立缓存，退出时清理录音、上传和试听，不与其他 Gradio 进程共享。
    with tempfile.TemporaryDirectory(prefix='cosyvoice-studio-') as cache:
        os.environ['GRADIO_TEMP_DIR'] = cache
        asyncio.run(serve(args))
