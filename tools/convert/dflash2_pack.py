#!/usr/bin/env python3
"""DFlash 2 (Qwen4-35B-A3B) drafter: pack the extracted NInfer tensors into one Basalt-named safetensors file.

The extract in /home/linux1/dfly_extract/dflash2/ holds 91 BF16 tensors, one raw little-endian file each, described by
dflash2-manifest.json. This script renames them into the drafter naming the engine reads (`dflash.*`, the same shape as
tools/convert/checkpoint_qwen35.py writes) and writes a single safetensors container, byte for byte, without any
conversion: the BF16 payload of every tensor is copied as is, so the sha256 of each output tensor equals the sha256 of
its source.

Two differences from the Qwen3.5 DFlash 2 drafter, both visible in the names:

  * `feature_projection` is one [2048, 10240] matrix here (the five target layers side by side), while Basalt stores
    `dflash.fc.{j}.weight` per target layer: it is cut along the columns, j * 2048 .. (j + 1) * 2048, exactly as
    checkpoint_qwen35.py slices fc.weight.
  * the drafter carries `attention/context_key` and `attention/context_value` ([256, 2048] each): cross-attention K/V
    over the target model's hidden states. They become `dflash.blk.{l}.attn_ck.weight` / `attn_cv.weight`, names the
    Qwen3.5 path has no counterpart for and the qwen4exp loader must gain.

    python3 dflash2_pack.py --extract DIR --out FILE [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

# the five target layers of this drafter, in the order feature_projection stacks them
TARGET_LAYERS = [19, 23, 27, 31, 35]

GLOBAL_MAP = {
    "context_norm": "dflash.hidden_norm.weight",
    "final_norm": "dflash.norm.weight",
    "candidate_selector/hidden_projection": "dflash.selector.hidden.weight",
    "candidate_selector/predecessor_codebook": "dflash.selector.pred",
    "candidate_selector/successor_codebook": "dflash.selector.succ",
}

LAYER_MAP = {
    "input_norm": "attn_norm.weight",
    "post_attention_norm": "post_attention_norm.weight",
    "attention/query": "attn_q.weight",
    "attention/key": "attn_k.weight",
    "attention/value": "attn_v.weight",
    "attention/output": "attn_output.weight",
    "attention/query_norm": "attn_q_norm.weight",
    "attention/key_norm": "attn_k_norm.weight",
    "attention/context_key": "attn_ck.weight",
    "attention/context_value": "attn_cv.weight",
    "attention_conv/base_kernel": "attn_conv.base",
    "attention_conv/kernel_projection": "attn_conv.weight",
    "mlp/gate": "ffn_gate.weight",
    "mlp/up": "ffn_up.weight",
    "mlp/down": "ffn_down.weight",
    "mlp_conv/base_kernel": "ffn_conv.base",
    "mlp_conv/kernel_projection": "ffn_conv.weight",
}


def die(msg: str):
    raise SystemExit(f"dflash2_pack: {msg}")


def load(extract: pathlib.Path):
    man = json.loads((extract / "dflash2-manifest.json").read_text())
    by_binding = {t["binding"].replace("dflash2/", ""): t for t in man["tensors"]}
    return man, by_binding


def raw(extract: pathlib.Path, t: dict) -> np.ndarray:
    """A tensor's payload as a uint16 array of the manifest's shape (BF16, little-endian)."""
    p = extract / t["file"]
    n = int(np.prod(t["shape"]))
    if p.stat().st_size != n * 2:
        die(f"{p}: {p.stat().st_size} bytes for shape {t['shape']}")
    return np.fromfile(p, dtype="<u2", count=n).reshape(t["shape"])


def build(extract: pathlib.Path):
    """(name, array) pairs for the whole drafter, in a stable order."""
    man, by = load(extract)
    out: list[tuple[str, np.ndarray]] = []

    fp = by.get("feature_projection")
    if fp is None:
        die("the extract has no feature_projection")
    if len(fp["shape"]) != 2:
        die(f"feature_projection is {fp['shape']}")
    rows, width = fp["shape"]
    if width != rows * len(TARGET_LAYERS):
        die(f"feature_projection is {fp['shape']}: {width} is not {len(TARGET_LAYERS)} x {rows}")
    m = raw(extract, fp)
    for j in range(len(TARGET_LAYERS)):
        out.append((f"dflash.fc.{j}.weight", np.ascontiguousarray(m[:, j * rows:(j + 1) * rows])))

    for src, dst in GLOBAL_MAP.items():
        t = by.get(src)
        if t is None:
            die(f"the extract has no {src}")
        out.append((dst, np.ascontiguousarray(raw(extract, t))))

    layers = {int(k.split("/")[1]) for k in by if k.startswith("layers/")}
    if layers != set(range(len(layers))):
        die(f"the layers are not 0..N: {sorted(layers)}")
    for l in range(len(layers)):
        seen = set()
        for src, dst in LAYER_MAP.items():
            t = by.get(f"layers/{l}/{src}")
            if t is None:
                die(f"layer {l} has no {src}")
            out.append((f"dflash.blk.{l}.{dst}", np.ascontiguousarray(raw(extract, t))))
            seen.add(src)
        extra = {k[len(f"layers/{l}/"):] for k in by if k.startswith(f"layers/{l}/")} - seen
        if extra:
            die(f"layer {l} has tensors with no counterpart: {sorted(extra)}")
    used = {t for t in by if t in GLOBAL_MAP or t == "feature_projection" or t.startswith("layers/")}
    if unused := sorted(set(by) - used):
        die(f"the extract has tensors with no counterpart: {unused}")
    return man, out


def write_safetensors(path: pathlib.Path, tensors, meta: dict) -> dict:
    """BF16 payloads copied as they are; offsets and shapes go into the header, the sha256 of each into the report."""
    header, off, report = {}, 0, {}
    for name, a in tensors:
        b = a.astype("<u2", copy=False).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        report[name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "shape": list(a.shape)}
        off += len(b)
    js = json.dumps({"__metadata__": meta, **header}, separators=(",", ":")).encode("utf-8")
    js += b" " * ((8 - (len(js) + 8) % 8) % 8)
    total = 8 + len(js) + off
    tmp = pathlib.Path(str(path) + ".partial")
    with tmp.open("wb") as f:
        f.write(len(js).to_bytes(8, "little"))
        f.write(js)
        for _, a in tensors:
            f.write(a.astype("<u2", copy=False).tobytes())
    tmp.replace(path)
    if path.stat().st_size != total:
        die(f"{path}: {path.stat().st_size} bytes, the header promised {total}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", default="/home/linux1/dfly_extract/dflash2")
    ap.add_argument("--out", default="/home/linux1/dfly_extract/dflash2.basalt-drafter.safetensors")
    ap.add_argument("--check", action="store_true", help="build in memory, compare against the manifest, write nothing")
    a = ap.parse_args()
    extract = pathlib.Path(a.extract)
    man, tensors = build(extract)
    nbytes = sum(a_.nbytes for _, a_ in tensors)
    print(f"tensors: {len(tensors)} of {len(man['tensors'])} source tensors, {nbytes} bytes")
    if a.check:
        print("check: every source tensor is consumed, every shape matches the manifest; nothing written")
        return 0
    meta = {
        "arch": "dflash2-qwen4",
        "source": "neroued/Qwen4-35B-A3B-NInfer (dflash2 section) via extract_dflash2.py",
        "target_layers": TARGET_LAYERS,
        "is_causal": True,
        "sliding_window": 2048,
        "block_size": 8,
        "selector_rank": 256,
        "selector_top_k": 16,
        "context_key_value": True,
        "tensors": len(tensors),
    }
    report = write_safetensors(pathlib.Path(a.out), tensors, meta)
    print(f"wrote {a.out} ({pathlib.Path(a.out).stat().st_size} bytes)")
    side = pathlib.Path(a.out + ".sha256.json")
    side.write_text(json.dumps(report, indent=1))
    print(f"wrote {side}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
