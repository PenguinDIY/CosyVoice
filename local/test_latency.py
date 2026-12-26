"""CPU unit checks for local inference. Run: python local/test_latency.py"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import _env

_env.setup_path()
from cosyvoice.cli.model import CosyVoice3Model
from cosyvoice.utils.common import nucleus_sampling, ras_sampling


class LatencyTests(unittest.TestCase):
    def setUp(self):
        with patch('torch.cuda.is_available', return_value=False):
            self.model = CosyVoice3Model(None, SimpleNamespace(pre_lookahead_len=3), None)
        self.calls = []

        def render(token, token_offset, finalize, speed, **kwargs):
            self.calls.append((token.size(1), token_offset, finalize, speed))
            return torch.ones(1, 5)
        self.model.token2wav = render

    def test_hop_resets_and_prompt_alignment(self):
        for _ in range(3):
            self.calls.clear()
            list(self.model.tts(source_speech_token=torch.arange(101)[None], stream=True,
                                flow_prompt_speech_token=torch.arange(15)[None]))
            self.assertEqual(self.calls, [(38, 0, False, 1), (88, 35, False, 1), (101, 85, True, 1)])
            self.assertEqual(self.model.token_hop_len, 25)

    def test_full_speed_and_cancel(self):
        list(self.model.tts(source_speech_token=torch.arange(17)[None], speed=1.2))
        self.assertEqual(self.calls, [(17, 0, True, 1.2)])
        it = self.model.tts(source_speech_token=torch.arange(99)[None], stream=True)
        next(it)
        it.close()
        self.assertFalse(self.model.hift_cache_dict)

    def test_worker_failure_propagates_and_cleans(self):
        def fail(*args):
            raise RuntimeError('decode failed')
        self.model.llm_job = fail
        for stream in (True, False):
            with self.assertRaisesRegex(RuntimeError, 'decode failed'):
                list(self.model.tts(stream=stream))
            self.assertFalse(self.model.tts_speech_token_dict)
            self.assertFalse(self.model.llm_end_dict)

    def test_sampling_crossing_and_repetition(self):
        scores = torch.tensor([0.1, 0.6, 0.3]).log()
        with patch.object(torch.Tensor, 'multinomial', return_value=torch.tensor([1])) as sample:
            self.assertEqual(nucleus_sampling(scores, top_p=0.8), 2)
            self.assertTrue(sample.called)
        self.assertEqual(nucleus_sampling(scores, top_k=1), 1)
        self.assertNotEqual(ras_sampling(scores, [1], 25, top_k=1), 1)


if __name__ == '__main__':
    unittest.main()
