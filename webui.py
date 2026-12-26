# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Liu Yue)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import time

_startup_begin = _stage_begin = time.perf_counter()
startup_ms = {}


def _mark_startup(stage):
    global _stage_begin
    now = time.perf_counter()
    startup_ms[stage] = round((now - _stage_begin) * 1000, 2)
    _stage_begin = now


import os
import sys
import argparse
import asyncio
import importlib
from contextlib import AsyncExitStack, asynccontextmanager
import numpy as np
import torch
import torchaudio
import random
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# onnxruntime-gpu 需要能找到 torch 自带的 CUDA/cuDNN DLL；
# 在 Windows 上把 torch/lib 加入 DLL 搜索路径，否则 import 会报“DLL 初始化例程失败”。
if os.name == 'nt':
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
    if os.path.isdir(_torch_lib):
        try:
            os.add_dll_directory(_torch_lib)
        except (AttributeError, OSError):
            pass

# 必须先于 gradio 导入 onnxruntime：gradio 会加载与 ORT 冲突的 DLL，
# 之后 import onnxruntime 会稳定失败（ImportError: DLL init routine failed）。
# 顺序固定为 torch -> onnxruntime -> gradio。
import onnxruntime  # noqa: E402  isort:skip
_mark_startup('torch_ort')

sys.path.append('{}/third_party/Matcha-TTS'.format(ROOT_DIR))
sys.path.append('{}/local'.format(ROOT_DIR))
from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.file_utils import logging
from cosyvoice.utils.common import set_all_random_seed
from offload import ModelPausedError, OffloadError, install_offload

# 显存换出管理器（AutoModel 创建后安装）
offloader = None

inference_mode_list = ['预训练音色', '3s极速复刻', '跨语种复刻', '自然语言控制']
instruct_dict = {'预训练音色': '1. 选择音色（复刻后点「保存当前音色」就会出现在列表里）\n2. 点击生成音频按钮',
                 '3s极速复刻': '1. 选择prompt音频文件，或录入prompt音频，注意不超过30s，若同时提供，优先选择prompt音频文件\n2. 输入prompt文本\n3. 点击生成音频按钮',
                 '跨语种复刻': '1. 选择prompt音频文件，或录入prompt音频，注意不超过30s，若同时提供，优先选择prompt音频文件\n2. 点击生成音频按钮',
                 '自然语言控制': '1. 选择/录制prompt音频（决定音色）\n2. 输入instruct文本，如「请用广东话表达。」\n3. 点击生成音频按钮'}
stream_mode_list = [('否', False), ('是', True)]
max_val = 0.8


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


def generate_seed():
    seed = random.randint(1, 100000000)
    return {
        "__type__": "update",
        "value": seed
    }


def change_instruction(mode_checkbox_group):
    return instruct_dict[mode_checkbox_group]


def is_saved_zero_shot(spk_id):
    """True if spk_id 指向一段已保存的复刻音色（存在 spk2info 里）。"""
    if not spk_id:
        return False
    info = getattr(getattr(cosyvoice, 'frontend', None), 'spk2info', {}).get(spk_id)
    return isinstance(info, dict) and 'llm_prompt_speech_token' in info


def save_speaker(spk_name, prompt_text, prompt_wav_upload, prompt_wav_record):
    """把当前参考音频 + 逐字稿存成一个可复用音色。"""
    name = (spk_name or '').strip()
    if not name:
        return gr.update(), '**请先输入音色名称**'
    prompt_wav = prompt_wav_upload if prompt_wav_upload is not None else prompt_wav_record
    if prompt_wav is None:
        return gr.update(), '**请先上传或录制参考音频**'
    text = (prompt_text or '').strip()
    if text == '':
        return gr.update(), '**请先填写参考音频的逐字稿**'
    if '<|endofprompt|>' not in text:
        text = 'You are a helpful assistant.<|endofprompt|>' + text
    overwrite = name in cosyvoice.frontend.spk2info
    try:
        cosyvoice.add_zero_shot_spk(text, prompt_wav, name)
    except (ModelPausedError, OffloadError) as exc:
        return gr.update(), '**保存失败：%s**' % exc
    cosyvoice.save_spkinfo()
    verb = '已更新音色' if overwrite else '已保存音色'
    return (gr.update(choices=cosyvoice.list_available_spks(), value=name),
            '**%s %s**，可在「预训练音色」中直接选用，无需再传参考音频。' % (verb, name))


def refresh_spk_choices():
    """页面每次加载/点刷新时重新读 spk2info，避免下拉列表停留在启动时的快照。"""
    spks = cosyvoice.list_available_spks()
    if len(spks) == 0:
        spks = ['']
    return gr.update(choices=spks, value=spks[0])


def _offload_status_text():
    if offloader is None:
        return '**显存换出未启用**'
    return offloader.status_text()


def offload_to_ram():
    if offloader is None:
        return '**显存换出未启用**'
    try:
        offloader.offload(wait=True, timeout=30.0)
        gr.Info('已换出到内存，显存已释放')
    except OffloadError as exc:
        gr.Warning(str(exc))
    return _offload_status_text()


def load_to_gpu():
    if offloader is None:
        return '**显存换出未启用**'
    try:
        changed = offloader.load()
        gr.Info('模型已加载到显存' if changed else '模型已在显存中')
    except OffloadError as exc:
        gr.Warning(str(exc))
    return _offload_status_text()


def refresh_offload_status():
    return _offload_status_text()


def generate_audio(tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                   seed, stream, speed):
    if offloader is not None:
        try:
            offloader.prepare()
        except OffloadError as exc:
            gr.Warning(str(exc))
            yield (cosyvoice.sample_rate, default_data)
            return
    if prompt_wav_upload is not None:
        prompt_wav = prompt_wav_upload
    elif prompt_wav_record is not None:
        prompt_wav = prompt_wav_record
    else:
        prompt_wav = None
    # instruct2 模式: instruct文本描述"怎么说", prompt音频决定"谁在说"
    # (Fun-CosyVoice3 没有预置 SFT 音色, 必须提供 prompt 音频)
    if mode_checkbox_group in ['自然语言控制']:
        if instruct_text == '':
            gr.Warning('您正在使用自然语言控制模式, 请输入instruct文本')
            yield (cosyvoice.sample_rate, default_data)
        if prompt_wav is None:
            gr.Warning('自然语言控制需要prompt音频来指定音色，请上传或录制')
            yield (cosyvoice.sample_rate, default_data)
        if '<|endofprompt|>' not in instruct_text:
            instruct_text = 'You are a helpful assistant. ' + instruct_text + '<|endofprompt|>'
        if prompt_text != '':
            gr.Info('自然语言控制模式只使用prompt音频的音色，prompt文本不参与')
    # if cross_lingual mode, please make sure that model is iic/CosyVoice-300M and tts_text prompt_text are different language
    if mode_checkbox_group in ['跨语种复刻']:
        if instruct_text != '':
            gr.Info('您正在使用跨语种复刻模式, instruct文本会被忽略')
        if prompt_wav is None:
            gr.Warning('您正在使用跨语种复刻模式, 请提供prompt音频')
            yield (cosyvoice.sample_rate, default_data)
        gr.Info('您正在使用跨语种复刻模式, 请确保合成文本和prompt文本为不同语言')
    # if in zero_shot cross_lingual, please make sure that prompt_text and prompt_wav meets requirements
    if mode_checkbox_group in ['3s极速复刻', '跨语种复刻']:
        if prompt_wav is None:
            gr.Warning('prompt音频为空，您是否忘记输入prompt音频？')
            yield (cosyvoice.sample_rate, default_data)
        if torchaudio.info(prompt_wav).sample_rate < prompt_sr:
            gr.Warning('prompt音频采样率{}低于{}'.format(torchaudio.info(prompt_wav).sample_rate, prompt_sr))
            yield (cosyvoice.sample_rate, default_data)
    # sft mode only use sft_dropdown
    if mode_checkbox_group in ['预训练音色']:
        if instruct_text != '' or prompt_wav is not None or prompt_text != '':
            gr.Info('您正在使用预训练音色模式，prompt文本/prompt音频/instruct文本会被忽略！')
        if sft_dropdown == '':
            gr.Warning('没有可用的预训练音色！')
            yield (cosyvoice.sample_rate, default_data)
    # zero_shot mode only use prompt_wav prompt text
    if mode_checkbox_group in ['3s极速复刻']:
        if prompt_text == '':
            gr.Warning('prompt文本为空，您是否忘记输入prompt文本？')
            yield (cosyvoice.sample_rate, default_data)
        if '<|endofprompt|>' not in prompt_text:
            prompt_text = 'You are a helpful assistant.<|endofprompt|>' + prompt_text
            gr.Info('已自动为prompt文本补上 CosyVoice3 所需前缀')
        if instruct_text != '':
            gr.Info('您正在使用3s极速复刻模式，预训练音色/instruct文本会被忽略！')

    if mode_checkbox_group == '预训练音色':
        logging.info('get saved-speaker inference request')
        set_all_random_seed(seed)
        if is_saved_zero_shot(sft_dropdown):
            # 复刻后保存的音色，走 zero-shot 分支（无需再提供参考音频）
            for i in cosyvoice.inference_zero_shot(tts_text, '', '', zero_shot_spk_id=sft_dropdown, stream=stream, speed=speed):
                yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
        else:
            for i in cosyvoice.inference_sft(tts_text, sft_dropdown, stream=stream, speed=speed):
                yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    elif mode_checkbox_group == '3s极速复刻':
        logging.info('get zero_shot inference request')
        set_all_random_seed(seed)
        for i in cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_wav, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    elif mode_checkbox_group == '跨语种复刻':
        logging.info('get cross_lingual inference request')
        set_all_random_seed(seed)
        for i in cosyvoice.inference_cross_lingual(tts_text, prompt_wav, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    else:
        logging.info('get instruct inference request')
        set_all_random_seed(seed)
        for i in cosyvoice.inference_instruct2(tts_text, instruct_text, prompt_wav, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())


async def _build_ui():
    global gr
    # 将耗时导入移出事件循环；Blocks 和队列锁必须在有事件循环的线程中创建。
    gr = await asyncio.to_thread(importlib.import_module, 'gradio')
    from fastapi import FastAPI

    with gr.Blocks() as demo:
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 代码库 [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) \
                            预训练模型 [CosyVoice-300M](https://www.modelscope.cn/models/iic/CosyVoice-300M) \
                            [CosyVoice-300M-Instruct](https://www.modelscope.cn/models/iic/CosyVoice-300M-Instruct) \
                            [CosyVoice-300M-SFT](https://www.modelscope.cn/models/iic/CosyVoice-300M-SFT)")
            with gr.Column(scale=0, min_width=168):
                gr.Button("API 测试台 →", link="/api/tester", variant="primary", size="sm")
        gr.Markdown("#### 请输入需要合成的文本，选择推理模式，并按照提示步骤进行操作")
        with gr.Row():
            offload_button = gr.Button("释放显存（游戏前）", size="sm")
            load_button = gr.Button("加载到显存", size="sm")
            refresh_offload_button = gr.Button("刷新显存状态", size="sm")
        offload_status = gr.Markdown(value=_offload_status_text())

        tts_text = gr.Textbox(label="输入合成文本（你想让它念的新内容）", lines=1, value="我是通义实验室语音团队全新推出的生成式语音大模型，提供舒适自然的语音合成能力。")
        with gr.Row():
            mode_checkbox_group = gr.Radio(choices=inference_mode_list, label='选择推理模式', value=inference_mode_list[0])
            instruction_text = gr.Text(label="操作步骤", value=instruct_dict[inference_mode_list[0]], scale=0.5)
            sft_dropdown = gr.Dropdown(choices=sft_spk, label='选择音色（预训练 / 已保存）', value=sft_spk[0], scale=0.25, allow_custom_value=True)
            stream = gr.Radio(choices=stream_mode_list, label='是否流式推理', value=stream_mode_list[0][1])
            speed = gr.Number(value=1, label="速度调节(仅支持非流式推理)", minimum=0.5, maximum=2.0, step=0.1)
            with gr.Column(scale=0.25):
                seed_button = gr.Button(value="\U0001F3B2")
                seed = gr.Number(value=0, label="随机推理种子")

        with gr.Row():
            prompt_wav_upload = gr.Audio(sources='upload', type='filepath', label='选择prompt音频文件，注意采样率不低于16khz')
            prompt_wav_record = gr.Audio(sources='microphone', type='filepath', label='录制prompt音频文件')
        prompt_text = gr.Textbox(label="输入prompt文本（参考音频里说的原话，需逐字一致）", lines=1, placeholder="请输入参考音频的逐字稿，需与prompt音频内容完全一致...", value='')
        instruct_text = gr.Textbox(label="输入instruct文本（仅“自然语言控制”模式使用，如：请用四川话表达。）", lines=1, placeholder="请输入instruct文本.", value='')

        with gr.Row():
            spk_name = gr.Textbox(label="音色名称（复刻后保存，可长期复用）", placeholder="例如：my_voice", scale=3)
            save_button = gr.Button("保存当前音色", scale=1)
            refresh_button = gr.Button("刷新音色列表", scale=1)
        save_status = gr.Markdown()

        generate_button = gr.Button("生成音频")

        audio_output = gr.Audio(label="合成音频", autoplay=True, streaming=True)

        seed_button.click(generate_seed, inputs=[], outputs=seed)
        save_button.click(save_speaker,
                          inputs=[spk_name, prompt_text, prompt_wav_upload, prompt_wav_record],
                          outputs=[sft_dropdown, save_status])
        refresh_button.click(refresh_spk_choices, inputs=[], outputs=[sft_dropdown])
        demo.load(refresh_spk_choices, inputs=[], outputs=[sft_dropdown])
        offload_button.click(offload_to_ram, inputs=[], outputs=[offload_status])
        load_button.click(load_to_gpu, inputs=[], outputs=[offload_status])
        refresh_offload_button.click(refresh_offload_status, inputs=[], outputs=[offload_status])
        demo.load(refresh_offload_status, inputs=[], outputs=[offload_status])
        generate_button.click(generate_audio,
                              inputs=[tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                                      seed, stream, speed],
                              outputs=[audio_output])
        mode_checkbox_group.change(fn=change_instruction, inputs=[mode_checkbox_group], outputs=[instruction_text])
    demo.queue(max_size=4, default_concurrency_limit=2)
    ui = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    return gr.mount_gradio_app(ui, demo, path="/")


def create_app(cosyvoice, model_dir, offloader):
    from fastapi import FastAPI, HTTPException
    from api_routes import mount_api

    ui = None
    ui_lock = asyncio.Lock()
    contexts = AsyncExitStack()

    @asynccontextmanager
    async def lifespan(app):
        async with contexts:
            yield

    async def lazy_ui(scope, receive, send):
        nonlocal ui
        if ui is None:
            # API 测试台的图标、错误地址等请求不能意外触发 Gradio 导入。
            path = scope['path']
            if path not in ('/', '/config', '/config/') and not path.startswith('/gradio_api/'):
                if scope['type'] == 'websocket':
                    await send({'type': 'websocket.close'})
                    return
                raise HTTPException(status_code=404)
            async with ui_lock:
                if ui is None:
                    candidate = await _build_ui()
                    # 父应用已经启动，必须单独进入 Gradio 的 lifespan 才会启动事件队列。
                    await contexts.enter_async_context(candidate.router.lifespan_context(candidate))
                    ui = candidate
        await ui(scope, receive, send)

    # 先注册 API，最后用 ASGI 兜底，保留 Gradio 的静态资源、上传、SSE 和 WebSocket。
    app = FastAPI(
        lifespan=lifespan,
        title="Fun-CosyVoice3",
        description="Fun-CosyVoice3 TTS HTTP API（与 WebUI 同进程，共享同一模型实例）",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    mount_api(app, cosyvoice, model_dir=model_dir, offloader=offloader, startup_ms=startup_ms)
    app.mount('/', lazy_ui)
    return app


def main():
    import uvicorn
    app = create_app(cosyvoice, args.model_dir, offloader)
    _mark_startup('api')
    startup_ms['total'] = round((_stage_begin - _startup_begin) * 1000, 2)
    logging.info('startup_ms: %s', startup_ms)
    logging.info('API docs: http://127.0.0.1:{}/api/docs'.format(args.port))
    uvicorn.run(app, host='0.0.0.0', port=args.port)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',
                        type=int,
                        default=8000)
    parser.add_argument('--model_dir',
                        type=str,
                        default='pretrained_models/CosyVoice2-0.5B',
                        help='local path or modelscope repo id')
    parser.add_argument('--dtype',
                        type=str,
                        default='fp16',
                        choices=['fp16', 'fp32'],
                        help='fp16 = 权重转半精度（省显存，需配合 autocast）；fp32 = 原始精度')
    parser.add_argument('--offload-idle',
                        type=float,
                        default=None,
                        help='空闲多少秒后把模型换出到内存；0 关闭空闲换出，默认 0（或环境变量 COSYVOICE_OFFLOAD_IDLE）')
    parser.add_argument('--avoid-gaming',
                        type=int,
                        default=None,
                        choices=[0, 1],
                        help='检测到全屏游戏时换出并暂停加载，默认 1（或环境变量 COSYVOICE_AVOID_GAMING=0/1）')
    args = parser.parse_args()
    if args.offload_idle is None:
        args.offload_idle = _env_float('COSYVOICE_OFFLOAD_IDLE', 0.0)
    if args.avoid_gaming is None:
        args.avoid_gaming = _env_int('COSYVOICE_AVOID_GAMING', 1)
    _mark_startup('imports')
    # fp16 必须同时开启 autocast，否则 fp32 特征与 fp16 权重 matmul 会 dtype 不匹配
    cosyvoice = AutoModel(model_dir=args.model_dir, fp16=(args.dtype == 'fp16'))
    _mark_startup('model')
    if args.dtype == 'fp16' and torch.cuda.is_available() and not getattr(cosyvoice, 'weight_cache', None):
        try:
            from half import to_half
            done = to_half(cosyvoice)
            logging.info('半精度权重已启用: %s（峰值显存约减半）', done)
        except Exception as exc:                                  # noqa: BLE001
            logging.warning('半精度转换失败，回退 fp32 权重: %s', exc)

    if args.dtype == 'fp16' and _env_int('COSYVOICE_CUDA_GRAPH', 1):
        from cosyvoice.llm.graph_decode import GraphPool
        cosyvoice.model.llm.decode_graph = GraphPool()

    _mark_startup('precision_graph')
    offloader = install_offload(cosyvoice, idle_seconds=args.offload_idle,
                                avoid_gaming=bool(args.avoid_gaming))
    logging.info('显存换出已启用: %s，游戏保护=%s',
                 ('空闲 %.0fs 后释放' % args.offload_idle) if args.offload_idle > 0 else '空闲自动换出已关闭',
                 '开' if args.avoid_gaming else '关')

    _mark_startup('offload')
    sft_spk = cosyvoice.list_available_spks()
    if sft_spk and _env_int('COSYVOICE_WARMUP', 1) and not offloader.is_paused():
        try:
            # Warm the real decoder, Flow and vocoder, not a full greeting.
            for _ in cosyvoice.inference_zero_shot('好。', '', '', zero_shot_spk_id=sft_spk[0]):
                pass
        except Exception:
            logging.exception('语音预热失败，继续启动服务')
    _mark_startup('warmup')
    if len(sft_spk) == 0:
        sft_spk = ['']
    prompt_sr = 16000
    default_data = np.zeros(cosyvoice.sample_rate)
    main()
