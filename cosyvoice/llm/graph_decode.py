"""Batch-one Qwen2 decode graph. The caller owns the exclusive lease until EOS."""
import logging
import threading
from contextlib import contextmanager

import torch


class DecodeGraph:
    def __init__(self, model, example, capacity):
        from transformers import StaticCache
        self.model = model
        self.cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=capacity,
                                 device=example.device, dtype=example.dtype)
        self.x = torch.zeros_like(example[:, :1].contiguous())
        self.position = torch.zeros(1, device=example.device, dtype=torch.long)
        self.columns = torch.arange(capacity, device=example.device)
        self.mask = example.new_zeros(1, 1, 1, capacity)
        self.graph = torch.cuda.CUDAGraph()
        # CosyVoice uses a side stream for the LLM. Capture only fixed-size
        # decode, never variable prefill, sampling, or the acoustic model.
        stream = torch.cuda.current_stream(example.device)
        if stream == torch.cuda.default_stream(example.device):
            raise RuntimeError('graph capture requires a non-default stream')
        with torch.autocast('cuda', enabled=False):
            # Dynamic prefill has already initialized the backbone kernels.
            for _ in range(2):
                self._step()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self._step()

    def _step(self):
        self.mask.zero_().masked_fill_(self.columns > self.position, torch.finfo(self.x.dtype).min)
        return self.model(inputs_embeds=self.x, past_key_values=self.cache, use_cache=True,
                          attention_mask=self.mask, cache_position=self.position,
                          return_dict=True).last_hidden_state

    def seed(self, cache, length):
        # Dynamic prefill preserves the original attention path. Never reuse
        # another speaker's prefix, even for equal-length requests.
        self.cache.reset()
        if len(cache.key_cache) != len(self.cache.key_cache) or len(cache.value_cache) != len(self.cache.value_cache):
            raise ValueError('incomplete prefill KV cache')
        for i, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache)):
            self.cache.key_cache[i][:, :, :length].copy_(key)
            self.cache.value_cache[i][:, :, :length].copy_(value)
        self.position.fill_(length)

    def decode(self, x):
        self.x.copy_(x)
        self.graph.replay()
        self.position.add_(1)
        return self.output


class GraphPool:
    """One bounded KV allocation per model. Contended or long requests use eager."""
    def __init__(self, capacity=2048):
        self.capacity = capacity
        self.lock = threading.Lock()
        self.hits = 0
        self.runner = None
        self.failed = False

    def clear(self):
        with self.lock:
            self.runner = None
            self.failed = False

    @contextmanager
    def lease(self, model, x, cache, max_tokens):
        length = x.shape[1]
        if (self.failed or not x.is_cuda or x.dtype != torch.float16 or x.size(0) != 1
                or length + max_tokens > self.capacity or model.training
                or model.config._attn_implementation != 'sdpa' or not self.lock.acquire(False)):
            yield None
            return
        try:
            try:
                if self.runner is None:
                    self.runner = DecodeGraph(model, x, self.capacity)
                    logging.info('tts_decode CUDA graph ready capacity=%d', self.capacity)
                self.runner.seed(cache, length)
                self.hits += 1
            except Exception:
                self.failed = True
                self.runner = None
                logging.exception('tts_decode graph initialization failed; using eager')
            yield self.runner
        finally:
            self.lock.release()
