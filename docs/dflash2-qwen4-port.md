# DFlash 2 for the qwen4exp path: port notes

The Qwen4-35B-A3B block drafter as Basalt tensors. Stage 1 — the weights — is done and verified. The
engine side (a loader for qwen4exp, the hidden-state taps, the drafter object) is not.

## Which file is the drafter

Two sources were available and they are not the same file:

| | official `RadixArk/Qwen4-35B-A3B-Dflash2` | NInfer `.ninfer` dflash2 section |
|---|---|---|
| tensors | **81** | 91 |
| parameters | 395,158,784 | 400,401,664 |
| payload | 790,317,568 B BF16 | 800,803,328 B BF16 |
| `context_key` / `context_value` | absent | 10 tensors, 2 per layer, [256, 2048] |
| projections vs the official file | — | differ on all of them: max 1.4e-2, mean 4e-4 |

The NInfer variant is the same drafter after a quantised round-trip (the difference is rounding, an
order of magnitude below the weight scale), plus ten context K/V projections the official model does
not have. The official BF16 file is the source of truth; the extract is kept only as a cross-check.

## The drafter as the pack stores it

| | |
|---|---|
| tensors | 81 in, **85 out** (`fc.weight` becomes five `dflash.fc.{j}.weight`) |
| layers | 5, hidden 2048, FF 6144, **causal** GQA, 16 query / 2 KV heads x 128 |
| attention | sliding window 2048, per-head q/k RMS norms |
| convs | `attn_conv` / `ffn_conv`, base kernels [2, 2, 2048], projections [512, 2048] |
| target taps | `fc.weight` [2048, 10240] = 5 x 2048, layers [19, 23, 27, 31, 35] |
| selector | rank 256, top-16, codebooks [248320, 256] |
| verification | block of 8: one anchor + 7 proposals |
| rope | theta 1e7, partial factor 1.0 |

## Name mapping

Global:

| official | pack |
|---|---|
| `fc.weight` [2048, 10240] | `dflash.fc.{0..4}.weight` [2048, 2048], columns `j*2048 .. (j+1)*2048` |
| `hidden_norm.weight` | `dflash.hidden_norm.weight` |
| `norm.weight` | `dflash.norm.weight` |
| `candidate_selector.hidden_projection.weight` | `dflash.selector.hidden.weight` |
| `candidate_selector.predecessor_codebook` | `dflash.selector.pred` |
| `candidate_selector.successor_codebook` | `dflash.selector.succ` |

Per layer `l` (`dflash.blk.{l}.` prefix on the right): `input_layernorm` -> `attn_norm`, `post_attention_layernorm`
-> `post_attention_norm`, `self_attn.q_proj|k_proj|v_proj|o_proj` -> `attn_q|attn_k|attn_v|attn_output`,
`self_attn.q_norm|k_norm` -> `attn_q_norm|attn_k_norm`, `mlp.gate_proj|up_proj|down_proj` ->
`ffn_gate|ffn_up|ffn_down`, `attention_conv.base_kernel|kernel_projection` -> `attn_conv.base|attn_conv`,
`mlp_conv.base_kernel|kernel_projection` -> `ffn_conv.base|ffn_conv`.

These are exactly the names `tools/convert/checkpoint_qwen35.py` writes and `src/models/qwen35/adapter.cpp`
reads, so the pack format is not new — only the model it belongs to is.

## Stage 1 as delivered

`tools/convert/dflash2_pack.py --safetensors model.safetensors` reads the official file and writes one
safetensors container named in the pack's convention; `--check` asserts every source tensor is consumed;
`--extract DIR` does the same for the NInfer extract.

```
81 source tensors -> 85 pack tensors, 790317568 bytes
wrote dflash2-official.safetensors (790326560 bytes)
1:1 tensors byte-identical to the official file: 80/80
five fc slices rebuilt into fc.weight: identical
```

Nothing is quantised at this stage: BF16 in, BF16 out.

## What remains

* **A loader for qwen4exp.** The qwen35 adapter is a dense-engine path (`qwen35.dflash.*` metadata,
  `dflash.fc.0.weight` as the block-drafter marker); qwen4exp does not use that engine. The section
  format and `dfly_attach.py`'s `append_section` + meta offsets are reusable, the reading code is not.
* **The hidden-state tap** at layers [19, 23, 27, 31, 35] inside the qwen4exp forward/graph, and the
  5 x 2048 `fc` projection over the concatenation of those taps.
* **The drafter object**, modelled on `MtpDrafter`, with a causal block mask of 8 over the draft tokens
  and the sliding window of 2048 over the context.
* **Budget:** 790 MB BF16, or about 260 MB if the projections go Q8 the way the Qwen3.5 pack does
  (the 254 MB of selector codebooks stay BF16 either way), next to the 307 MB MTP drafter.
* **Coexistence:** the engine picks one drafter per pack today; DFlash 2 and MTP would have to be
  chosen between, not stacked.
