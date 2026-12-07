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

### The batched prompt path (every prompt longer than 64 tokens)

`short_read` (64 tokens) decides between the decode windows and the batched prefill. The
batched path was still compiled for the older 24-head / 48-value-head model (n_embd 2560),
so any prompt over 64 tokens degenerated into `!!!!`. The pieces fixed:

- **QSA staging**: `split_q` / `gate_attn` took 24 heads and `24*512` strides; they now take
  `n_head` and the model's own `head_dim`, and the prefill layout sizes `Qf` / `q` / `attn`
  from the same values (`n_head * head_dim`), not the old `12288` / `6144`.
- **GDN prompt kernels**: `HV` 48 -> 32 value heads, conv channels `C` 10240 -> 8192
  (2 * 16 * 128 + 32 * 128).
- **Fused native experts**: `Dm` rows are `n_embd` (2048) wide (was 2560), down `K` is
  `n_ff` (640) and gate/up rows are `2*n_ff` (1280).
- **`moe_combine`**: it walked 10 picks while the router gives `K=8` for this pack; it now
  takes `k` explicitly. Before, it read past `w` / `slot` and indexed `Dm` with garbage - the
  illegal memory access that `CUDA_LAUNCH_BLOCKING=1` named.

Result: a 32K prompt reads at 2536 tok/s and the 32K wall is gone (see below). Prompt lengths
103 -> 4281 tokens all answer correctly, and a needle buried in 65K..520K tokens is found.

### Image and video input

- The vision projector is packed into the file as the `vision/mmproj` section
  (`append_section` on the finished pack - no reconversion). The CUDA encoder reads BF16
  weights, so use `mmproj-BF16.gguf`; the F16 projector is rejected with
  `tensor mm.2.weight has an unexpected type or size`.
- Serve with `--vision dynamic`: the encoder borrows expert-cache slots per image, no standing
  VRAM. It works on the 16 GB card at the full 327680-token context.
- Video goes through FFmpeg (sample at 2 fps, `--video-max-tokens` bounds the frame budget).
  Verified with a 4 s red->blue clip: the model reported the colour change with its timings.

## Measured (V100-SXM2-16GB, engine timings, `basalt-bench`)

| test | spec 0 | spec 2 (MTP) |
| --- | ---: | ---: |
| tg conv | 78 | 107-110 (accept 75-77%) |
| tg struct | 81 | 122-123 (accept 100%) |
| tg prose | 82 | 106-111 (accept 70-77%) |
| pp 4096 | 2652 | 2745 |

With the updated MTP layer (official checkpoint, Dec 7) a longer window pays off - n=4 on the same card:

| draft window | conv | struct | prose | accept % (c/s/p) |
| --- | ---: | ---: | ---: | --- |
| spec 4 | 118 ± 4 | 175 ± 0 | 106 ± 3 | 70.9 / 99.6 / 61.7 |
| spec 5 | 112 ± 4 | 179 ± 6 | 102 ± 3 | 67.3 / 99.1 / 60.2 |

At 65K the needle prompt accepts 24 of 24 drafts (was 20 of 23) and decodes at 78.5 tok/s (was 72.1).

Long context (needle, n=1 per size, int8 KV, 16 GB card):

| context | prefill tok/s | decode tok/s (spec 0) | decode tok/s (MTP) |
| --- | ---: | ---: | ---: |
| 65K | 2408 | 53.6 | 72.1 |
| 128K | 2157 | 50.0 | 59.4 |
| 260K | 1719 | 42.7 | - |
| 320K | 1346 | 40.7 | - |
| 520K | 995 | 35.2 | - |

Model packs: `Qwen4-35B-A3B-UD-IQ4_XS.basalt` (30.94 GiB) and
`Qwen4-35B-A3B-UD-IQ4_XS-MTP.basalt` (30.69 GiB), published at
<https://huggingface.co/ildargiv/Qwen4-35B-A3B-Basalt-v100-sm70>.

## Known limits

- The MTP drafter is one nextn layer: one drafted token per round.
- Beyond 32K the KV cache comes out of the expert cache, so decode slows down with context
  (35 tok/s at 520K vs 75 at 32K).
- The same build runs on the 32GB V100 with a larger expert cache; only the config differs
  (not yet measured - the host was offline).
- Power, clocks and temperature are not measured: NVML is unavailable on the host.

Flight logs: <https://github.com/ildargiv/ai-flight-log-v100-16gb> and
<https://github.com/ildargiv/ai-flight-log-v100>.
