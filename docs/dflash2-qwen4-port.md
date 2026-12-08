# DFlash 2 for the qwen4exp path: port notes

The Qwen4-35B-A3B block drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, the `dflash2` section of
`neroued/Qwen4-35B-A3B-NInfer`) as Basalt tensors. Stage 1 — the weights — is done and verified; the engine side is not.

## What the drafter is

| | |
|---|---|
| tensors | 91 BF16, 800 803 328 bytes (764 MiB) |
| shared, not stored | token embedding and LM head, 1 018 112 000 bytes (read from the target pack) |
| layers | 5, hidden 2048, FF 6144 |
| attention | 16 heads x 128, 2 KV heads x 128, per-head q/k RMS norms |
| context | `context_key` / `context_value`, 2 x 128 over the target's hidden states |
| target taps | `feature_projection` [2048, 10240] = 5 x 2048, layers [19, 23, 27, 31, 35] |
| selector | rank 256, top-16, 2 x [248320, 256] codebooks, 254 MB of BF16 |
| mask | `is_causal: true`, `sliding_window: 2048`, block size 8, conv kernel 2 |
| rope | theta 1e7, partial factor 1.0 |

## Name mapping

Global (`dflash2/` prefix dropped on the left):

| extract | pack |
|---|---|
| `feature_projection` [2048, 10240] | `dflash.fc.{0..4}.weight` [2048, 2048], columns `j*2048 .. (j+1)*2048` |
| `context_norm` | `dflash.hidden_norm.weight` |
| `final_norm` | `dflash.norm.weight` |
| `candidate_selector/hidden_projection` | `dflash.selector.hidden.weight` |
| `candidate_selector/predecessor_codebook` | `dflash.selector.pred` |
| `candidate_selector/successor_codebook` | `dflash.selector.succ` |

Per layer `l` (`dflash.blk.{l}.` prefix on the right):

| extract | pack |
|---|---|
| `input_norm` | `attn_norm.weight` |
| `post_attention_norm` | `post_attention_norm.weight` |
| `attention/query` | `attn_q.weight` |
| `attention/key` | `attn_k.weight` |
| `attention/value` | `attn_v.weight` |
| `attention/output` | `attn_output.weight` |
| `attention/query_norm` | `attn_q_norm.weight` |
| `attention/key_norm` | `attn_k_norm.weight` |
| `attention/context_key` | `attn_ck.weight` |
| `attention/context_value` | `attn_cv.weight` |
| `attention_conv/base_kernel` [2, 2, 2048] | `attn_conv.base` (4 x 2048 floats) |
| `attention_conv/kernel_projection` | `attn_conv.weight` |
| `mlp/gate` | `ffn_gate.weight` |
| `mlp/up` | `ffn_up.weight` |
| `mlp/down` | `ffn_down.weight` |
| `mlp_conv/base_kernel` | `ffn_conv.base` |
| `mlp_conv/kernel_projection` | `ffn_conv.weight` |

91 source tensors become 95 pack tensors: the fc split makes five out of one, nothing is dropped — the emitted bytes
equal the extract's bytes exactly.

## Where this drafter differs from the Qwen3.5 one the engine already runs

1. **`is_causal: true`.** `tools/convert/checkpoint_qwen35.py` refuses anything but `is_causal: false`
   (`only the non-causal sliding-window drafter is converted`), and the qwen35 forward builds the block mask that way.
   The qwen4 drafter masks the block causally, so the block mask has to come from the metadata rather than be assumed.
2. **Context K/V.** `attn_ck` / `attn_cv` project the target's tapped hidden states into 2 x 128 and are appended to
   the block's own K/V. The Qwen3.5 drafter has no such tensors; the attention path needs a second key/value source
   with its own positions, and `hidden_norm` (here `context_norm`) is applied to the context, not to the block input.
3. **`fc` stacking.** Five target layers in one matrix, exactly as the Qwen3.5 converter slices `fc.weight`, so the
   split is proven rather than assumed.

## Stage 1 as delivered

`tools/convert/dflash2_pack.py` reads the extract + manifest and writes one safetensors container named in the pack's
convention; `--check` builds in memory and asserts every source tensor is consumed with its manifest shape.

```
tensors: 95 of 91 source tensors, 800803328 bytes
wrote dflash2.basalt-drafter.safetensors (800813384 bytes)
1:1 tensors bit-identical: 90/90
fc slices rebuilt into feature_projection: identical
verify: OK
```

The 90 non-fc tensors hash equal to their extract files; the five fc slices, put back side by side, hash equal to the
source `feature_projection`. Nothing is quantised at this stage: BF16 in, BF16 out.

## What remains

* A loader for qwen4exp: `dflash.*` names + `meta.dflash2`, appended as a section to the existing 34 GB pack
  (`dfly_attach.py` is the template: `append_section`, offsets in meta, `--roll-back`).
* The drafter object itself, after `MtpDrafter`, with the causal block mask and the context K/V path.
* The hidden-state tap at layers [19, 23, 27, 31, 35] inside the qwen4exp forward, and the 5 x 2048 projection.
* Budget: 764 MB BF16 (about 300 MB if the projections go Q8 like the Qwen3.5 pack, 254 MB of which is the selector
  either way) next to the 307 MB MTP drafter, on a card where the expert tier already competes for every MiB.
* Coexistence with MTP: the engine picks one drafter per pack today.
