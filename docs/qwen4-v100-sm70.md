# Qwen4-35B-A3B on Tesla V100 (sm_70)

The `qwen4-sm70` branch carries the engine and converter changes that make
**Qwen4-35B-A3B** run on the Volta (sm_70) port of the engine. The tree they were
verified in is the one that produced the numbers below on a Tesla V100-SXM2-16GB
(CUDA 12.9, driver 580.178.04).

## Build

```bash
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=OFF
ninja -C build70 basalt basalt-bench
```

## What changed (high level)

- Geometry is read from the pack's GGUF metadata instead of the Flash-Next defaults
  (hidden 2048, 16 heads, head_dim 256, 41 blocks, 256 experts, expert width 512, hc_lowrank 256).
- The converter splits llama.cpp's merged matmuls (`hc_*_down_inject`, `attn_qkv_gate`,
  `ssm_beta_alpha`) into the engine's separate tensors.
- Per-layer embedding (PLE) constants and the MTP drafter geometry follow the model.
- MTP router uses the generic top-k for 256 experts / 8 picks, and the MTP expert blob
  offsets use the model's expert width.

## Measured (V100-SXM2-16GB, engine timings, `basalt-bench`)

| test | spec 0 | spec 2 (MTP) |
| --- | ---: | ---: |
| tg conv | 78 | 107-110 (accept 75-77%) |
| tg struct | 81 | 122-123 (accept 100%) |
| tg prose | 82 | 106-111 (accept 70-77%) |
| pp 4096 | 2652 | 2745 |

Model pack: `Qwen4-35B-A3B-UD-IQ4_XS.basalt` (30.94 GiB), published at
<https://huggingface.co/ildargiv/Qwen4-35B-A3B-Basalt-v100-sm70>.

## Known limits

- 16K prompt prefill needs `--prefill 4096` on the 16GB card; a 32K prompt does not fit 16GB.
- The MTP drafter is one nextn layer: one drafted token per round.
- The same build runs on the 32GB V100 with a larger expert cache; only the config differs.

Flight logs: <https://github.com/ildargiv/ai-flight-log-v100-16gb> and
<https://github.com/ildargiv/ai-flight-log-v100>.
