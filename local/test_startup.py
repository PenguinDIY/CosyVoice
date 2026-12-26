"""阶段一轻量测试：不监听端口、不读模型、不用 GPU。"""
import asyncio
import os
from pathlib import Path
import runpy
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import torch
import onnxruntime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'local'))
import offload
from cosyvoice.cli.frontend import CosyVoiceFrontEnd


class StartupTests(unittest.IsolatedAsyncioTestCase):
    async def test_cli_api_and_first_ui_visit(self):
        model = Mock(sample_rate=24000)
        model.list_available_spks.return_value = ['saved']
        model.inference_zero_shot.side_effect = lambda *a, **kw: [{'tts_speech': torch.zeros(1, 8)}]
        factory = Mock(return_value=model)
        manager = Mock()
        manager.status.return_value = {'loaded': False}
        manager.status_text.return_value = 'CPU'
        argv = ['webui.py', '--port', '50001', '--model_dir', 'dummy', '--dtype', 'fp32',
                '--offload-idle', '12', '--avoid-gaming', '0']
        with patch.dict(os.environ, GRADIO_ANALYTICS_ENABLED='False', COSYVOICE_WARMUP='0'), \
                patch.object(torch.cuda, 'is_available', return_value=False), \
                patch.object(offload, 'install_offload', return_value=manager) as install, \
                patch('uvicorn.run') as serve, patch.object(sys, 'argv', argv):
            with patch.dict(sys.modules, {'cosyvoice.cli.cosyvoice': SimpleNamespace(AutoModel=factory)}):
                runpy.run_path(str(ROOT / 'webui.py'), run_name='__main__')
            app = serve.call_args.args[0]
            self.assertEqual(serve.call_args.kwargs['port'], 50001)
            factory.assert_called_once_with(model_dir='dummy', fp16=False)
            install.assert_called_once_with(model, idle_seconds=12, avoid_gaming=False)
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                for path in ['/api/voices', '/api/tester', '/api/docs', '/api/openapi.json']:
                    self.assertEqual((await client.get(path)).status_code, 200)
                for path in ['/favicon.ico', '/api/missing']:
                    self.assertEqual((await client.get(path)).status_code, 404)
                for path, payload in [('/api/tts', {'text': '测试', 'spk': 'saved', 'format': 'pcm'}),
                                      ('/v1/audio/speech', {'input': '测试', 'response_format': 'pcm'})]:
                    response = await client.post(path, json=payload)
                    self.assertEqual(response.content, bytes(16))
                    self.assertEqual(model.inference_zero_shot.call_args.kwargs['zero_shot_spk_id'], 'saved')
                health = (await client.get('/api/health')).json()
                self.assertEqual(health['offload'], {'loaded': False})
                times = health['startup_ms']
                self.assertTrue({'total', 'model', 'api'} <= times.keys())
                self.assertTrue(all(ms >= 0 for ms in times.values()))
                self.assertAlmostEqual(2 * times['total'], sum(times.values()), delta=0.1)
                self.assertNotIn('gradio', sys.modules)

                # 同时访问首页和原生 API 只能创建一份 UI；真实队列需能执行非推理回调。
                page, config, info = await asyncio.gather(
                    client.get('/'), client.get('/config'), client.get('/gradio_api/info'))
                self.assertEqual(page.status_code, 200)
                self.assertTrue(config.json()['components'])
                self.assertIn('/generate_audio', info.json()['named_endpoints'])
                manager.status_text.assert_called_once()
                call = '/gradio_api/call/change_instruction'
                event = (await client.post(call, json={'data': ['预训练音色']})).json()['event_id']
                result = await asyncio.wait_for(client.get(f'{call}/{event}'), timeout=5)
                self.assertIn('event: complete', result.text)
                self.assertEqual((await client.get('/api/health')).json(), health)


class SessionTests(unittest.TestCase):
    def setUp(self):
        with patch.object(torch.cuda, 'is_available', return_value=False), \
                patch.object(onnxruntime, 'InferenceSession') as create, \
                patch.dict(sys.modules, {'wetext': None, 'ttsfrd': None}):
            self.frontend = CosyVoiceFrontEnd(Mock, None, 'camp.onnx', 'custom.onnx')
            create.assert_not_called()
        self.frontend._extract_text_token = Mock(return_value=('text', 1))
        self.frontend.spk2info = {'saved': {'llm_prompt_speech_token': 'saved tokens'}}

    @patch.object(onnxruntime, 'InferenceSession')
    def test_saved_voice_and_concurrent_first_use(self, create):
        fe = self.frontend
        self.assertIsNone(fe.campplus_session)
        self.assertIsNone(fe.speech_tokenizer_session)
        data = fe.frontend_zero_shot('测试', '', '', 24000, 'saved')
        self.assertEqual(data['llm_prompt_speech_token'], 'saved tokens')
        create.assert_not_called()
        with ThreadPoolExecutor(4) as pool:
            sessions = list(pool.map(lambda _: fe._get_speech_tokenizer_session(), range(8)))
        self.assertTrue(all(session is sessions[0] for session in sessions))
        self.assertEqual(create.call_count, 1)
        self.assertEqual(create.call_args.args, ('custom.onnx',))
        self.assertEqual(create.call_args.kwargs['providers'], ['CPUExecutionProvider'])
        self.assertIsNone(fe.campplus_session)

    @patch.object(onnxruntime, 'InferenceSession')
    def test_offload_and_lazy_cuda_restore(self, create):
        fe = self.frontend
        fe.device = torch.device('cuda')  # 仅设备标签；所有显卡操作和 ONNX 实例均为替身。
        model = SimpleNamespace(frontend=fe, model=SimpleNamespace(device=fe.device))
        with patch.object(offload.threading.Thread, 'start'), \
                patch.object(offload, '_process_vram_mb'), patch.object(torch, 'cuda'):
            manager = offload.OffloadManager(model, avoid_gaming=False)
            manager.offload()
            manager.load()
            fe.frontend_zero_shot('测试', '', '', 24000, 'saved')
            create.assert_not_called()
            campplus = fe._get_campplus_session()
            self.assertEqual(create.call_args.kwargs['providers'], ['CPUExecutionProvider'])
            fe._get_speech_tokenizer_session()
            self.assertEqual(create.call_args.kwargs['providers'], ['CUDAExecutionProvider'])
            manager.offload()
            self.assertIsNone(fe.speech_tokenizer_session)
            manager.load()
            self.assertIs(fe._get_campplus_session(), campplus)
            self.assertEqual(create.call_count, 2)
            fe._get_speech_tokenizer_session()
            self.assertEqual(create.call_count, 3)
            self.assertEqual(create.call_args.args, ('custom.onnx',))
            self.assertEqual(create.call_args.kwargs['providers'], ['CUDAExecutionProvider'])


if __name__ == '__main__':
    unittest.main()
