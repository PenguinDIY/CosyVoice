"""Tiny CPU fixtures for cache invalidation and strict inference loading."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import _env

_env.setup_path()
from cosyvoice.cli.weight_cache import cached_state, load_inference_weights


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'CosyVoice-BlankEN').mkdir()
        (self.root / 'CosyVoice-BlankEN/config.json').write_text('{}')
        (self.root / 'cosyvoice3.yaml').write_text('test')
        self.weight = torch.randn(2, 2)
        torch.save({'generator.weight': self.weight}, self.root / 'hift.pt')

    def test_hit_rebuild_and_invalidation(self):
        def check(expected, rebuild=False):
            state, action = cached_state(self.root, 'hift', rebuild)
            self.assertEqual(action, expected)
            self.assertTrue(torch.equal(state['weight'], self.weight.half()))
        check('built')
        check('hit')
        check('built', True)
        (self.root / 'cosyvoice3.yaml').write_text('new config')
        check('built')
        (self.root / '.cosyvoice-fp16/hift.safetensors').write_bytes(b'incomplete')
        check('built')
        self.weight = torch.ones(17)
        torch.save({'generator.weight': self.weight}, self.root / 'hift.pt')
        check('built')

    def test_tied_parameter_preserved(self):
        keys = ('llm.model.model.embed_tokens.weight', 'llm.model.lm_head.weight')
        torch.save(dict.fromkeys(keys, self.weight), self.root / 'llm.pt')
        for _ in range(2):
            state, _ = cached_state(self.root, 'llm')
            self.assertTrue(state[keys[0]].is_set_to(state[keys[1]]))

    def test_partial_or_invalid_checkpoint_rejected(self):
        for state in ({}, {'weight': self.weight}, {'weight': torch.ones(3).half()}):
            with patch('cosyvoice.cli.weight_cache.cached_state', return_value=(state, 'hit')):
                with self.assertRaises(ValueError):
                    load_inference_weights(self.root, {'llm': torch.nn.Linear(2, 2, bias=False)})


if __name__ == '__main__':
    unittest.main()
