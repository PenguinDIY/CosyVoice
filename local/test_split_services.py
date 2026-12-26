"""Optional live smoke test: two loopback processes, private voice file, no speaker playback."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager

import httpx
import _env


@contextmanager
def service(script, directory, *args):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    env = dict(os.environ, GRADIO_TEMP_DIR=str(directory / 'uploads'), HF_HUB_OFFLINE='1',
               COSYVOICE_WETEXT_DIR=str(Path(_env.BASE) / 'models/wetext'), PYTHONUTF8='1')
    env['PATH'] = str(Path(_env.BASE) / 'tools/ffmpeg/bin') + os.pathsep + env['PATH']
    cmd = [sys.executable, str(Path(_env.HERE) / script), '--port', str(port), *args]
    with httpx.Client(base_url=base, timeout=150, trust_env=False) as http:
        started = time.perf_counter()
        proc = subprocess.Popen(cmd, env=env, cwd=_env.REPO)
        try:
            while proc.poll() is None and time.perf_counter() - started < 120:
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=.05):
                        pass
                    h = http.get('/api/health').raise_for_status().json()
                except (httpx.TransportError, OSError):
                    h = {}
                if h.get('status') == 'ok':
                    print(script, 'ready', round(time.perf_counter() - started, 3), h.get('startup_ms'), flush=True)
                    yield http, proc
                    return
                time.sleep(.1)
            raise RuntimeError(f'{script} did not become ready, exit={proc.poll()}')
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)


def call(studio, name, data):
    path = '/gradio_api/call/' + name
    event = studio.post(path, json={'data': data}).raise_for_status().json()['event_id']
    result = studio.get(path + '/' + event).raise_for_status().text
    if 'event: complete' not in result:
        raise AssertionError(result[:500])
    return json.loads(result.split('event: complete')[-1].split('data: ')[1].splitlines()[0])


@unittest.skipUnless(os.getenv('COSYVOICE_SPLIT_SMOKE') == '1', 'requires real model and GPU')
class SplitSmoke(unittest.TestCase):
    def test_clone_then_close_and_reload(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            voices = directory / 'spk2info.pt'
            original = Path(_env.MODEL) / voices.name
            if original.exists():
                shutil.copyfile(original, voices)
            args = ('--voice-file', str(voices), '--avoid-gaming', '0')
            name = 'smoke-' + directory.name
            with service('runtime.py', directory, *args) as (runtime, _):
                self.assertEqual(runtime.get('/api/health').json()['mode'], 'runtime')
                before = runtime.get('/api/voices').json()['voices']
                with service('studio.py', directory, '--runtime-url', str(runtime.base_url)) as (studio, proc):
                    self.assertEqual(studio.get('/api/health').json()['mode'], 'studio')
                    upload = studio.post('/gradio_api/upload', files={'files': ('ref.wav', Path(_env.PROMPT_WAV).read_bytes())})
                    ref = {'path': upload.raise_for_status().json()[0], 'meta': {'_type': 'gradio.FileData'}}
                    transcript = _env.SAMPLE_PROMPT_TEXT
                    saved = call(studio, 'save_voice', [name, '', ref, transcript])
                    self.assertIn(name, saved[-1])
                    self.assertEqual(runtime.get('/api/voices').json()['voices'], before + [name])
                    print('saved and published', flush=True)
                    for mode in ['saved', 'zero_shot', 'cross_lingual', 'instruct']:
                        text = 'Hello, how are you?' if mode == 'cross_lingual' else '今天过得好吗？'
                        out = call(studio, 'full_audio', [mode, name, text, 1, 2026, ref, transcript, '请轻声说话。'])[0]
                        audio = studio.get(out['url']).raise_for_status().content
                        self.assertTrue(audio.startswith(b'RIFF') and len(audio) > 4000)
                        print(mode, len(audio), flush=True)
                    self.assertEqual(runtime.get('/api/voices').json()['voices'], before + [name])
                    studio.post('/api/shutdown', headers={'X-SoulMate-Control': '1'}).raise_for_status()
                    self.assertEqual(proc.wait(timeout=10), 0)
                for action in ('offload', 'load'):
                    runtime.post('/api/' + action).raise_for_status()
                pcm = runtime.post('/api/tts', json={'spk': name, 'text': '再见。', 'stream': True, 'format': 'pcm'})
                self.assertGreater(len(pcm.raise_for_status().content), 4000)
                print('studio closed; PCM after offload/reload OK', flush=True)
            with service('runtime.py', directory, *args) as (runtime, _):
                self.assertIn(name, runtime.get('/api/voices').json()['voices'])
                response = runtime.post('/v1/audio/speech', json={'voice': name, 'input': '您好。'})
                self.assertTrue(response.raise_for_status().content.startswith(b'RIFF'))


if __name__ == '__main__':
    unittest.main()
