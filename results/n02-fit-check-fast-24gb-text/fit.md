## Fit check: NVIDIA RTX 6000 Ada Generation (49140 MiB), recipe `fast-24gb-text`

- In use on the card before the start: 3142 MiB
- Peak while loading: **22.68 GiB** above that
- Peak while serving the test requests: **23.24 GiB** above that
- Highest reading on the card: 26.30 GiB of 47.99 GiB (free at the peak: 21.68 GiB)
- Result: **started and served every test request**
- Image / repo commit: qwen4-fast:dev / eea1275
- Driver / OS: 615.71.09 / Debian GNU/Linux 13 (trixie)
- Model loading took 19.81 GiB memory and 31.685582 seconds
- GPU KV cache size: 56,472 tokens, Maximum concurrency for 32,768 tokens per request: 1.72x

```
STEP two streams: 1024 tokens in 3.1s (327 tok/s together)
STEP long prompt: 27373 prompt tokens of 32768, 2.4s, line found | 7341-KAPPA-2096
```

Anything else using the GPU (a desktop, a browser, another container): (fill in)
