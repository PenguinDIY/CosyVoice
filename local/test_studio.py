"""CPU 测试：内存中的 ASGI、替身 Runtime；不监听端口，不读写音色库。"""
import asyncio
from email.parser import BytesParser
from email.policy import default
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch
import wave

import httpx
import requests

if __package__:
    from . import studio
else:
    import studio

from safetensors.torch import load
import torch


class FeatureTests(unittest.TestCase):
    def test_prompts_and_shared_tensors(self):
        fe = Mock()
        emb = torch.randn(1, 192)
        tokens = torch.tensor([[1, 2]], dtype=torch.int32)
        length = torch.tensor([2], dtype=torch.int32)
        source = dict(prompt_text=tokens, prompt_text_len=length,
                      llm_prompt_speech_token=tokens, llm_prompt_speech_token_len=length,
                      flow_prompt_speech_token=tokens, flow_prompt_speech_token_len=length,
                      llm_embedding=emb, flow_embedding=emb,
                      prompt_speech_feat=torch.randn(1, 80, 4).transpose(1, 2),
                      prompt_speech_feat_len=length * 2)
        fe.frontend_zero_shot.return_value = dict(source, text=tokens, text_len=length)
        for mode, text, instruction, prompt in [
                ('zero_shot', ' 原话 ', '', 'You are a helpful assistant.<|endofprompt|>原话'),
                ('zero_shot', 'A<|endofprompt|>B', '', 'A<|endofprompt|>B'),
                ('cross_lingual', '忽略', '无关', ''),
                ('instruct', '忽略', '请轻声说。', 'You are a helpful assistant. 请轻声说。<|endofprompt|>'),
                ('instruct', '', 'A<|endofprompt|>', 'A<|endofprompt|>')]:
            blob = studio.extract_features(fe, 'sample.wav', text, mode, instruction)
            fe.frontend_zero_shot.assert_called_with('', prompt, 'sample.wav', 24000, '')
            result = load(blob)
            self.assertEqual(result.keys(), source.keys())
            for key, tensor in source.items():
                self.assertTrue(result[key].is_contiguous())
                torch.testing.assert_close(result[key], tensor)
        for mode in ['zero_shot', 'instruct', 'unknown']:
            with self.assertRaises(ValueError):
                studio.extract_features(fe, 'unused.wav', mode=mode)

    @unittest.skipUnless(os.getenv('STUDIO_TEST_FRONTEND') == '1', '可选：使用本地 ONNX 和示例音频')
    def test_original_frontend_on_cpu(self):
        before = set(sys.modules)
        with patch.object(torch.cuda, 'is_available', return_value=False), \
                patch.dict(sys.modules, {'wetext': None, 'ttsfrd': None}):
            fe = studio.build_frontend(studio._env.MODEL)
            self.assertFalse(fe.spk2info)
            self.assertEqual(fe.device.type, 'cpu')
            self.assertIsNone(fe.speech_tokenizer_session)
            blob = studio.extract_features(fe, studio._env.PROMPT_WAV, studio._env.SAMPLE_PROMPT_TEXT)
            data = load(blob)
            self.assertEqual(len(data), 10)
            self.assertEqual(data['llm_embedding'].shape, (1, 192))
            n = data['llm_prompt_speech_token'].shape[1]
            self.assertGreater(n, 0)
            self.assertEqual(data['prompt_speech_feat'].shape, (1, n * 2, 80))
            self.assertFalse(any(m.startswith(('webui', 'cosyvoice.cli.cosyvoice', 'cosyvoice.llm',
                                               'cosyvoice.cli.model')) for m in set(sys.modules) - before))


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.client = studio.RuntimeClient('http://localhost:50000/')
        self.requests = []
        self.response = b'{"ok":true,"voices":["saved"]}'
        self.code = 200

        def send(session, request, **kwargs):
            self.assertFalse(session.trust_env)
            self.assertFalse(kwargs['allow_redirects'])
            self.requests.append(request)
            response = requests.Response()
            response.status_code = self.code
            response.raw = io.BytesIO(self.response)
            return response

        mock = patch.object(requests.Session, 'send', send)
        mock.start()
        self.addCleanup(mock.stop)

    def test_local_only_and_errors(self):
        for url in ['https://127.0.0.1', 'http://localhost:0', 'http://localhost:99999',
                    'http://127.0.0.1.evil', 'http://localhost@external', 'http://[::]',
                    'http://0.0.0.0', 'http://127.0.0.1/path', 'http://127.0.0.1?param=1']:
            with self.assertRaises(ValueError, msg=url):
                studio.RuntimeClient(url)
        with self.assertRaises(TypeError):
            self.client.save('foo', 'C:/audio.wav')
        with self.assertRaises(TypeError):
            self.client.save('foo', b'data', overwrite='false')
        self.code = 307
        with self.assertRaisesRegex(RuntimeError, '307'):
            self.client.voices()
        self.code, self.response = 409, b'{"detail":"duplicate"}'
        with self.assertRaisesRegex(RuntimeError, '409.*duplicate.*确认'):
            self.client.save('foo', b'data')
        self.assertEqual(len(self.requests), 2)

    def form(self, path):
        request = self.requests[-1]
        self.assertEqual(request.url, studio.RUNTIME_URL + '/internal/voices/' + path)
        self.assertEqual(request.headers['X-CosyVoice-Studio'], '1')
        self.assertNotIn('Origin', request.headers)
        header = f"Content-Type: {request.headers['Content-Type']}\r\n\r\n".encode()
        parts = BytesParser(policy=default).parsebytes(header + request.body)
        return {part.get_param('name', header='content-disposition'): part.get_payload(decode=True)
                for part in parts.iter_parts()}

    def test_multipart_and_audio(self):
        blob = b'\x00\xff\x01example'
        self.assertEqual(self.client.voices(), ['saved'])
        self.assertEqual(self.requests[-1].url, studio.RUNTIME_URL + '/api/voices')
        self.assertTrue(self.client.save('声', blob)['ok'])
        self.assertEqual(self.form('save'), {'name': '声'.encode(), 'features': blob, 'overwrite': b'False'})
        self.response = b'RIFFwav'
        self.assertEqual(list(self.client.tts('saved', 'hello', 1.2)), [self.response])
        self.assertEqual(self.requests[-1].url, studio.RUNTIME_URL + '/api/tts')
        self.assertEqual(json.loads(self.requests[-1].body),
                         dict(text='hello', spk='saved', speed=1.2, format='wav', stream=False))
        self.response = bytes(200)
        pcm = self.client.preview(blob, 'cross_lingual', 'hello', stream=True, seed=23)
        self.assertEqual(b''.join(pcm), self.response)
        self.assertEqual(self.form('preview'), dict(features=blob, mode=b'cross_lingual',
                         text=b'You are a helpful assistant.<|endofprompt|>hello', speed=b'1.0',
                         stream=b'True', format=b'pcm', seed=b'23'))

    def test_stream_chunk_boundaries(self):
        chunks = [b'x', bytes(12000), b'y', b'z' * 10]
        segments = studio._wav_segments(iter(chunks))
        result = bytearray()
        for segment in segments:
            with wave.open(io.BytesIO(segment)) as wav:
                self.assertEqual(wav.getparams()[:3], (1, 2, 24000))
                result.extend(wav.readframes(wav.getnframes()))
        self.assertEqual(result, b''.join(chunks))
        with self.assertRaises(RuntimeError):
            list(studio._wav_segments([b'x']))


class ActivityTests(unittest.TestCase):
    def test_pending_work_and_idle(self):
        queue = MagicMock()
        queue.get_active_worker_count.return_value = 0
        activity = studio.Activity(queue, 3)
        with patch.object(studio.time, 'monotonic', return_value=activity.last + 30):
            self.assertTrue(activity.expired())
            queue.__len__.return_value = 1
            self.assertTrue(activity.busy())
            self.assertFalse(activity.expired())
            queue.__len__.return_value = 0
            self.assertFalse(activity.expired())
            activity.last -= 30
            activity.idle_seconds = 0
            self.assertFalse(activity.expired())


class StudioTests(unittest.IsolatedAsyncioTestCase):
    async def test_idle_watchdog_and_cli_binding(self):
        stopped = asyncio.Event()
        app = studio.create_app('dummy', idle_seconds=0.1, on_shutdown=stopped.set)
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(stopped.wait(), timeout=2)
        args = Mock(port=50061, idle_seconds=0, runtime_url=studio.RUNTIME_URL, model_dir='dummy')
        with patch('uvicorn.Server') as server, patch('uvicorn.Config') as config, \
                patch.object(studio, 'create_app') as create:
            async def fake_serve():
                create.call_args.args[3]()
            server.return_value.serve = fake_serve
            await studio.serve(args)
            self.assertIs(server.return_value.should_exit, True)
            self.assertEqual(config.call_args.kwargs['host'], '127.0.0.1')
            self.assertEqual(config.call_args.kwargs['port'], 50061)
            self.assertIs(config.call_args.kwargs['proxy_headers'], False)

    async def test_page_queue_controls_and_audio(self):
        stop = Mock()
        control = {'X-SoulMate-Control': '1'}
        started, release = threading.Event(), threading.Event()

        def blocked_refresh():
            started.set()
            release.wait(timeout=10)
            return ['saved']

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GRADIO_TEMP_DIR=tmp), \
                patch.object(studio, 'build_frontend') as build, \
                patch.object(studio, 'extract_features', return_value=b'blob'), \
                patch.object(studio.RuntimeClient, 'voices', side_effect=blocked_refresh), \
                patch.object(studio.RuntimeClient, 'save', return_value={'voices': ['saved']}) as save, \
                patch.object(studio.RuntimeClient, 'tts') as tts, \
                patch.object(studio.RuntimeClient, 'preview') as preview:
            app = studio.create_app('dummy', idle_seconds=600, on_shutdown=stop)
            activity = app.state.activity
            base = 'http://127.0.0.1:50060'
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url=base) as client:
                last = activity.last
                self.assertEqual((await client.get('/api/health')).json(), dict(
                    status='ok', mode='studio', runtime_url=studio.RUNTIME_URL, idle_seconds=600, busy=False))
                config = (await client.get('/config')).json()
                self.assertEqual(activity.last, last)
                self.assertIn('/api/activity', config['js'])
                self.assertEqual((await client.get('/')).status_code, 200)
                self.assertGreater(activity.last, last)
                last = activity.last
                self.assertEqual((await client.post('/api/activity', headers={'X-Studio-Activity': '1'})).status_code, 204)
                self.assertGreater(activity.last, last)
                for headers in [{}, {**control, 'Origin': ''}, {**control, 'Origin': base}]:
                    self.assertEqual((await client.post('/api/shutdown', headers=headers)).status_code, 403)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=('192.0.2.1', 99)),
                                             base_url=base) as remote:
                    self.assertEqual((await remote.post('/api/shutdown', headers=control)).status_code, 403)
                path = '/gradio_api/call/refresh'
                try:
                    event = (await client.post(path, json={'data': []})).json()['event_id']
                    self.assertTrue(await asyncio.to_thread(started.wait, 5))
                    self.assertTrue((await client.get('/api/health')).json()['busy'])
                    self.assertEqual((await client.post('/api/shutdown', headers=control)).status_code, 409)
                    stop.assert_not_called()
                finally:
                    release.set()
                result = await asyncio.wait_for(client.get(f'{path}/{event}'), timeout=5)
                self.assertIn('event: complete', result.text)
                self.assertIn('saved', result.text)
                demo = app.routes[-1].app.get_blocks()
                functions = {fn.api_name: fn.fn for fn in demo.fns.values()}
                audio = next(c for c in config['components'] if c['type'] == 'audio')
                self.assertEqual(set(audio['props']['sources']), {'upload', 'microphone'})
                wav = next(studio._wav_segments([bytes(48000)]))
                tts.return_value = iter([wav])
                path = '/gradio_api/call/full_audio'
                data = ['saved', 'saved', 'hello', 1.2, 0, None, '', '']
                event = (await client.post(path, json={'data': data})).json()['event_id']
                result = await asyncio.wait_for(client.get(f'{path}/{event}'), timeout=5)
                self.assertIn('event: complete', result.text)
                url = json.loads(result.text.split('data: ')[1])[0]['url']
                self.assertTrue(url.startswith(base + '/gradio_api/file='), url)
                self.assertTrue(url.endswith('.wav'))
                self.assertEqual((await client.get(url)).content, wav)
                tts.assert_called_with('saved', 'hello', 1.2, False)
                store = functions['save_voice']
                import gradio as gr
                for path in ['C:/arbitrary.wav', 'https://example.invalid/test.wav']:
                    with self.assertRaises(gr.Error):
                        store('saved', '', {'path': path}, '原话')
                build.assert_not_called()
                upload = await client.post('/gradio_api/upload', files={'files': ('sample.wav', wav)})
                reference = {'path': upload.json()[0]}
                self.assertTrue(Path(reference['path']).is_relative_to(tmp))
                with self.assertRaises(gr.Error):
                    store('saved', 'wrong', reference, '原话')
                save.assert_not_called()
                for confirm in ['', 'saved']:
                    self.assertEqual(store('saved', confirm, reference, '原话')[1], '')
                    save.assert_called_with('saved', b'blob', overwrite=bool(confirm))
                preview.return_value = iter([bytes(48000)])
                live = functions['stream_audio']('instruct', '', 'hello', 1.2, 5, reference, '', '轻声')
                self.assertEqual(list(live), [wav])
                preview.assert_called_with(b'blob', 'instruct', 'hello', 1.0, True, 5)
                build.assert_called_once()
                self.assertEqual((await client.post('/api/shutdown', headers=control)).status_code, 200)
                stop.assert_called_once()


if __name__ == '__main__':
    unittest.main()
