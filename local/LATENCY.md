# Local CosyVoice3 latency

Run `python local/test_latency.py` and `python local/bench_latency.py --voice test_voice --repeat 3` in the CosyVoice environment. `--save NEW_DIR` writes WAVs for offline comparison, never plays them. Use the same GPU load, speaker and seeds. The negative run is warm-up; compare the first nonempty arrival, total, audio duration, RTF and peak allocated MiB separately. These are direct model calls, not HTTP or playback. A changed streaming split can change the waveform even with the same seed.

The WebUI warms one saved speaker on startup (disable with `COSYVOICE_WARMUP=0`). The model logs `tts_timing`: decode worker elapsed, acoustic rendering including CPU transfer, first audio and wall seconds. These overlap; wall time includes consumer delays. Each request starts with the trained hop and prompt alignment. CUDA allocator blocks stay cached between calls and are released on offload.

## 服务启动

`/api/health` 的 `startup_ms` 按毫秒记录 PyTorch/ONNX 导入、其余依赖、模型加载、精度和图配置、显存管理、实际预热、API 初始化及总计。模型和默认预热完成后才开始监听。已保存音色不需要初始化 CampPlus 和 Speech Tokenizer 的 ONNX 会话；首次使用参考音频时创建，换出后按需恢复。独立 Gradio 首页首次访问才加载，API 文档和测试台不会触发。使用 `python local/test_startup.py` 验证。

## Decode acceleration

The FP16 WebUI enables single-token Qwen2 CUDA Graph replay by default (`COSYVOICE_CUDA_GRAPH=0` disables it). Prefill stays dynamic. One exclusive 2048-position KV buffer is reset and reseeded on each request. Oversized prompt + maximum generation length, contention, unsupported precision/backend and capture failures use eager decoding. Offload invalidates the captured graph. `python local/test_graph.py` checks isolation and fallback; add `--graph` to the benchmark to require graph use. `--trt` separately requires TensorRT and a validated local FP16 Flow plan for this GPU. It is not enabled in the server; compare quality and timing before considering it.

RTX 5060, torch 2.8.0+cu128, transformers 4.51.3, saved speaker `test_voice`, one warm pass (three prompts):

| revision | first PCM seconds | full WAV seconds | long audio seconds |
|---|---|---|---|
| original | 2.462 / 2.395 / 3.174 | 2.489 / 2.480 / 6.580 | 8.28 |
| request-local hops and sampling | 1.852 / 2.088 / 1.916 | 2.098 / 2.056 / 5.723 | 8.28 |
| + graph | 0.853 / 0.837 / 0.891 | 1.004 / 0.993 / 2.153 | 8.28 |

All six decoded float WAV arrays matched between the last two rows for these seeds. This is not a listening test or a guarantee across configurations. TensorRT was not installed; no TensorRT numbers are claimed.
