## Fit check: NVIDIA RTX 6000 Ada Generation (49140 MiB), recipe `fast-24gb`

- In use on the card before the start: 3142 MiB
- Peak while loading: **22.71 GiB** above that
- Peak while serving the test requests: **23.21 GiB** above that
- Highest reading on the card: 26.28 GiB of 47.99 GiB (free at the peak: 21.71 GiB)
- Result: **started and served every test request**
- Image / repo commit: qwen4-fast:dev / eea1275
- Driver / OS: 615.71.09 / Debian GNU/Linux 13 (trixie)
- Model loading took 20.33 GiB memory and 32.033113 seconds
- GPU KV cache size: 18,484 tokens, Maximum concurrency for 16,384 tokens per request: 1.13x

```
STEP image 448x448: 236 prompt tokens, 0.4s | This image consists of **4 colored rectangles** arranged in a **2x2 grid**. - To
STEP image 2048x1536: 3112 prompt tokens, 0.9s | The image contains a grid of colored rectangles arranged in **3 rows** and **4 c
STEP image 2048x1536: 3112 prompt tokens, 0.8s | The image contains a grid of colored rectangles arranged in **4 rows** and **5 c
STEP two streams: 1024 tokens in 2.0s (515 tok/s together)
STEP long prompt: 13828 prompt tokens of 16384, 1.2s, line found | 7341-KAPPA-2096
```

Anything else using the GPU (a desktop, a browser, another container): (fill in)
