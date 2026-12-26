"""Graph fallback and optional on-device KV isolation checks."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import _env

_env.setup_path()
from cosyvoice.llm.graph_decode import GraphPool


class GraphTests(unittest.TestCase):
    def test_fallback_and_release(self):
        pool = GraphPool(64)
        model = SimpleNamespace(training=False, config=SimpleNamespace(_attn_implementation='sdpa'))
        x = SimpleNamespace(shape=(1, 32), is_cuda=True, dtype=torch.float16, size=lambda i: 1)
        with pool.lease(model, x, None, 33) as graph:
            self.assertIsNone(graph)
        with patch('cosyvoice.llm.graph_decode.DecodeGraph', side_effect=RuntimeError('unsupported')):
            with self.assertLogs(level='ERROR'), pool.lease(model, x, None, 32) as graph:
                self.assertIsNone(graph)
            self.assertTrue(pool.failed)
        pool.clear()
        with patch('cosyvoice.llm.graph_decode.DecodeGraph') as make:
            with pool.lease(model, x, None, 32) as graph:
                self.assertIs(graph, make.return_value)
                with pool.lease(model, x, None, 32) as second:
                    self.assertIsNone(second)
            pool.clear()
            self.assertIsNone(pool.runner)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    @torch.inference_mode()
    def test_replay_matches_dynamic_with_varying_prefixes(self):
        from transformers import Qwen2Config, Qwen2Model
        config = Qwen2Config(vocab_size=100, hidden_size=64, intermediate_size=128,
                             num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                             attn_implementation='sdpa')
        pool = GraphPool(128)
        with torch.cuda.stream(torch.cuda.Stream()):
            model = Qwen2Model(config).eval().half().cuda()
            for length in (33, 8, 33):
                x = torch.randn(1, length, 64, device='cuda', dtype=torch.float16)
                cache = model(inputs_embeds=x, use_cache=True).past_key_values
                with pool.lease(model, x, cache, 4) as graph:
                    self.assertIsNotNone(graph)
                    for _ in range(4):
                        step = torch.randn_like(x[:, :1])
                        ref = model(inputs_embeds=step, past_key_values=cache, use_cache=True)
                        cache = ref.past_key_values
                        torch.testing.assert_close(graph.decode(step), ref.last_hidden_state, atol=.005, rtol=.005)
                if length == 8:
                    pool.clear()


if __name__ == '__main__':
    unittest.main()
