"""Local, disposable FP16 inference weights for CosyVoice3 (never replace the originals)."""
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile

import torch

_NAMES = ('llm', 'flow', 'hift')
_VERSION = 1
_HEAD = 'llm.model.lm_head.weight'
_EMBED = 'llm.model.model.embed_tokens.weight'


def _signature(root, name):
    source = (root / (name + '.pt')).stat()
    digest = hashlib.sha256()
    for path in (root / 'cosyvoice3.yaml', root / 'CosyVoice-BlankEN' / 'config.json'):
        digest.update(path.read_bytes())
    return json.dumps([_VERSION, str(root.resolve()), source.st_size, source.st_mtime_ns, digest.hexdigest()])


def _read(path, signature):
    from safetensors import safe_open
    with safe_open(str(path), framework='pt', device='cpu') as file:
        meta = file.metadata() or {}
        if meta.get('signature') != signature:
            raise ValueError('weight cache is stale')
        tensors = {key: file.get_tensor(key) for key in file.keys()}
        if meta.get('tied') == '1':
            tensors[_HEAD] = tensors[_EMBED]
        return tensors


def _convert(root, name):
    path = root / (name + '.pt')
    weights = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if name == 'hift':
        weights = {key.removeprefix('generator.'): value for key, value in weights.items()}
    tied = name == 'llm' and _HEAD in weights and _EMBED in weights and weights[_HEAD].is_set_to(weights[_EMBED])
    if tied:
        del weights[_HEAD]
    return {key: (value.half() if value.is_floating_point() else value).contiguous()
            for key, value in weights.items()}, tied


def cached_state(root, name, rebuild=False):
    from safetensors.torch import save_file
    root = Path(root)
    signature = _signature(root, name)
    cache = root / '.cosyvoice-fp16'
    target = cache / (name + '.safetensors')
    if target.is_file() and not rebuild:
        try:
            return _read(target, signature), 'hit'
        except Exception as exc:
            logging.warning('Rebuilding %s: %s', target, exc)
    cache.mkdir(exist_ok=True)
    state, tied = _convert(root, name)
    if _signature(root, name) != signature:
        raise RuntimeError('original weights changed during conversion')
    # Publish atomically, even if two services prepare the same model concurrently.
    with tempfile.NamedTemporaryFile(dir=cache, suffix='.tmp', delete=False) as temp:
        staging = Path(temp.name)
    try:
        save_file(state, str(staging), metadata={'signature': signature, 'tied': '1' if tied else '0'})
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    if tied:
        state[_HEAD] = state[_EMBED]
    return state, 'built'


def load_inference_weights(root, configs, rebuild=False):
    """Only materialize CUDA weights after all three CPU state dicts validate."""
    status = {}
    for name in _NAMES:
        module = configs[name]
        weights, status[name] = cached_state(root, name, rebuild)
        expected = module.state_dict()
        if weights.keys() != expected.keys():
            raise ValueError(f'{name}: incomplete inference checkpoint')
        for key, ref in expected.items():
            dtype = torch.float16 if ref.is_floating_point() else ref.dtype
            if weights[key].shape != ref.shape or weights[key].dtype != dtype:
                raise ValueError(f'{name}: incompatible weight {key}')
        if name == 'llm' and module.llm.model.config.tie_word_embeddings:
            if not weights[_HEAD].is_set_to(weights[_EMBED]) and not torch.equal(weights[_HEAD], weights[_EMBED]):
                raise ValueError('unexpected untied Qwen embeddings')
        module.load_state_dict(weights, strict=True, assign=True)
        if name == 'llm':
            module.llm.model.tie_weights()
        if any(t.is_meta for t in (*module.parameters(), *module.buffers())):
            raise ValueError(f'{name}: uninitialized inference tensor')
        module.half().eval()
        del weights, expected
    return status
