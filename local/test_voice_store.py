"""CPU-only tests for the split service's private interface and voice store."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import torch
from fastapi import FastAPI
from safetensors.torch import save
from voice_store import VoiceStore, decode_features, mount_studio_api


def fixture():
    data = {'prompt_text': torch.tensor([[151646]], dtype=torch.int32),
            'prompt_speech_feat': torch.zeros(1, 4, 80)}
    for prefix in ('flow', 'llm'):
        data[prefix + '_prompt_speech_token'] = torch.ones(1, 2, dtype=torch.int32)
        data[prefix + '_embedding'] = torch.zeros(1, 192)
    for key, value in list(data.items()):
        if not key.endswith('embedding'):
            data[key + '_len'] = torch.tensor([value.shape[1]], dtype=torch.int32)
    return data


class StorageTests(unittest.IsolatedAsyncioTestCase):
    def test_validate(self):
        data = fixture()
        self.assertEqual(decode_features(save(data), 'zero_shot').keys(), data.keys())
        for blob in (b'not tensors', save({}), save(dict(data, prompt_text=torch.tensor([[-1]], dtype=torch.int32))),
                     save(dict(data, flow_embedding=torch.full((1, 192), float('nan'))))):
            with self.assertRaises(ValueError):
                decode_features(blob, 'zero_shot')

    def test_failed_save_keeps_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'spk2info.pt'
            publish = Mock()
            store = VoiceStore(path, publish)
            store.save('a', fixture())
            before = path.read_bytes()
            with patch('voice_store.os.replace', side_effect=OSError('disk full')), self.assertRaises(OSError):
                store.save('b', fixture())
            self.assertEqual(path.read_bytes(), before)
            publish.assert_called_once()
            self.assertEqual(list(path.parent.iterdir()), [path])

    async def test_control_guard_and_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            app = FastAPI()
            store = VoiceStore(Path(temp) / 'spk2info.pt', Mock())
            mount_studio_api(app, store, Mock(), Mock())
            headers = {'X-CosyVoice-Studio': '1'}
            async def post(client, headers, overwrite=False):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(client, 1)),
                                             base_url='http://localhost') as session:
                    return await session.post('/internal/voices/save', headers=headers,
                                              files={'features': ('features', save(fixture()))},
                                              data={'name': 'a', 'overwrite': overwrite})
            for client, h in [('127.0.0.1', {}), ('192.0.2.1', headers), ('127.0.0.1', dict(headers, Origin='null'))]:
                self.assertEqual((await post(client, h)).status_code, 403)
            self.assertFalse(store.path.exists())
            self.assertEqual((await post('127.0.0.1', headers)).json()['voices'], ['a'])
            self.assertEqual((await post('127.0.0.1', headers)).status_code, 409)
            self.assertEqual((await post('127.0.0.1', headers, True)).status_code, 200)
            self.assertEqual(store.publish.call_count, 2)


if __name__ == '__main__':
    unittest.main()
