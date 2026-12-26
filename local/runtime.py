"""Local synthesis service for Fun-CosyVoice3. No Gradio or reference audio extraction."""
import time

_STARTED = time.perf_counter()
import argparse
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

if __package__:
    from . import _env
    sys.path.insert(0, _env.HERE)
else:
    import _env

_env.setup_path()
os.environ.setdefault('COSYVOICE_WETEXT_DIR', os.path.join(_env.BASE, 'models', 'wetext'))
import torch

_TORCH = time.perf_counter()
from cosyvoice.cli.cosyvoice import CosyVoice3
from cosyvoice.utils.common import set_all_random_seed
from offload import install_offload


class Runtime(CosyVoice3):
    def inference_features(self, text, features, stream, speed, seed):
        # Called under the same GPU lock and admission policy as saved voices.
        # Do not insert previews into spk2info, even for the span of a request.
        set_all_random_seed(seed)
        for sentence in self.frontend.text_normalize(text, split=True):
            tokens, length = self.frontend._extract_text_token(sentence)
            yield from self.model.tts(text=tokens, text_len=length, **features, stream=stream, speed=speed)


def create_app(engine, offloader, voice_path, timings):
    from fastapi import FastAPI
    from fastapi.responses import RedirectResponse
    from api_routes import mount_api, _respond
    from voice_store import VoiceStore, mount_studio_api

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            offloader.stop()

    app = FastAPI(title='CosyVoice Runtime', docs_url='/api/docs', redoc_url=None,
                  openapi_url='/api/openapi.json', lifespan=lifespan)
    mount_api(app, engine, engine.model_dir, offloader, timings, runtime=True)
    mount_studio_api(app, VoiceStore(voice_path, offloader.replace_voices), engine, _respond)

    @app.get('/', include_in_schema=False)
    def home():
        return RedirectResponse('/api/tester')

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', '--model_dir', default=_env.MODEL)
    parser.add_argument('--voice-file', help='Optional private voice library, defaults to model_dir/spk2info.pt')
    parser.add_argument('--port', type=int, default=50000)
    parser.add_argument('--dtype', choices=('fp16', 'fp32'), default='fp16')
    parser.add_argument('--avoid-gaming', type=int, choices=(0, 1), default=int(os.getenv('COSYVOICE_AVOID_GAMING', '1')))
    parser.add_argument('--offload-idle', type=float, default=float(os.getenv('COSYVOICE_OFFLOAD_IDLE', '0')))
    args = parser.parse_args()
    root = Path(_env.require_model(args.model_dir)).resolve()
    if not (root / 'cosyvoice3.yaml').is_file():
        parser.error('Runtime requires Fun-CosyVoice3. Use start-webui.ps1 for earlier models.')
    path = Path(args.voice_file).resolve() if args.voice_file else root / 'spk2info.pt'
    if args.voice_file and path.name != 'spk2info.pt':
        parser.error('Voice file must be named spk2info.pt')
    fp16 = args.dtype == 'fp16' and torch.cuda.is_available()
    times = {'torch': round((_TORCH - _STARTED) * 1000, 2)}
    last = _TORCH

    def mark(name):
        nonlocal last
        now = time.perf_counter()
        times[name] = round((now - last) * 1000, 2)
        last = now

    mark('imports')
    engine = Runtime(str(root), fp16=fp16, runtime_only=True, voice_path=str(path))
    if engine.sample_rate != 24000:
        parser.error('This Runtime expects a 24 kHz CosyVoice3 model')
    if fp16 and not engine.weight_cache:
        from half import to_half
        to_half(engine)
    if fp16 and os.getenv('COSYVOICE_CUDA_GRAPH', '1') != '0':
        from cosyvoice.llm.graph_decode import GraphPool
        engine.model.llm.decode_graph = GraphPool()
    mark('model')
    manager = install_offload(engine, idle_seconds=args.offload_idle, avoid_gaming=bool(args.avoid_gaming))
    names = engine.list_available_spks()
    if names and os.getenv('COSYVOICE_WARMUP', '1') != '0' and not manager.is_paused():
        try:
            for _ in engine.inference_zero_shot('好。', '', '', zero_shot_spk_id=names[0]):
                pass
        except Exception:
            logging.exception('Warm-up failed; check the selected voice')
    mark('warmup')
    import uvicorn
    app = create_app(engine, manager, path, times)
    mark('api')
    times['total'] = round((last - _STARTED) * 1000, 2)
    logging.info('CosyVoice Runtime startup_ms: %s', times)
    uvicorn.run(app, host='127.0.0.1', port=args.port, proxy_headers=False)


if __name__ == '__main__':
    main()
