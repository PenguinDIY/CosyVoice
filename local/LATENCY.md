# Local CosyVoice3 latency

Run `python local/test_latency.py` and `python local/bench_latency.py --voice test_voice --repeat 3` in the CosyVoice environment. `--save NEW_DIR` writes WAVs for offline comparison, never plays them. Use the same GPU load, speaker and seeds. The negative run is warm-up; compare the first nonempty arrival, total, audio duration, RTF and peak allocated MiB separately. These are direct model calls, not HTTP or playback. A changed streaming split can change the waveform even with the same seed.

The WebUI warms one saved speaker on startup (disable with `COSYVOICE_WARMUP=0`). The model logs `tts_timing`: decode worker elapsed, acoustic rendering including CPU transfer, first audio and wall seconds. These overlap; wall time includes consumer delays. Each request starts with the trained hop and prompt alignment. CUDA allocator blocks stay cached between calls and are released on offload.
