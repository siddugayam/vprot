#!/usr/bin/env python3
"""Pack Biohub / EvolutionaryScale ESM-C checkpoints (.pth or HuggingFace safetensors)
into 256-byte-aligned flat FP32 CUDW v1 weight slabs for native C++/CUDA `vprot-esmc`.

Supports:
  - esmc_300m (d_model=960,  n_layers=30, n_heads=15, head_dim=64, ffn=2560, vocab=64)
  - esmc_600m (d_model=1152, n_layers=36, n_heads=18, head_dim=64, ffn=3072, vocab=64)
  - esmc_6b   (d_model=2560, n_layers=80, n_heads=40, head_dim=64, ffn=6912, vocab=64)

Usage:
  python3 scripts/pack_esmc.py \
      --ckpt tmp/plm_downloads/esmc_300m/esmc_300m_2024_12_v0.pth \
      --out weights/plm/esmc_300m.cudw
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Dict

import numpy as np


def write_cudw(tensors: Dict[str, np.ndarray], out_path: Path) -> None:
    """Write a dict of contiguous float32/int32 numpy arrays to CUDW v1 format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dtype_map = {
        np.dtype(np.float32): 0,
        np.dtype(np.int32): 3,
        np.dtype(np.int64): 4,
    }

    names = sorted(tensors.keys())
    offsets = []
    cur = 0
    arrs = []
    for name in names:
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype in (np.float16, np.float64):
            arr = arr.astype(np.float32)
        if arr.dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype {arr.dtype} for tensor {name}")
        cur = (cur + 255) & ~255  # 256-byte align each tensor in GPU slab
        offsets.append(cur)
        cur += arr.nbytes
        arrs.append(arr)

    header = bytearray()
    header += b"CUDW"
    header += struct.pack("<III", 1, len(names), 0)
    for name, arr, off in zip(names, arrs, offsets):
        nb = name.encode("utf-8")
        header += struct.pack("<I", len(nb))
        header += nb
        header += struct.pack("<I", arr.ndim)
        for s in arr.shape:
            header += struct.pack("<q", int(s))
        header += struct.pack("<IQQ", dtype_map[arr.dtype], off, arr.nbytes)

    data_offset = (len(header) + 8 + 255) & ~255
    header += struct.pack("<Q", data_offset)
    header += b"\x00" * (data_offset - len(header))

    with open(out_path, "wb") as f:
        f.write(header)
        pos = 0
        for arr, off in zip(arrs, offsets):
            if off > pos:
                f.write(b"\x00" * (off - pos))
            f.write(arr.tobytes())
            pos = off + arr.nbytes

    print(f"[pack_esmc] Wrote {len(names)} tensors ({cur / 1e6:.2f} MB slab) -> {out_path}")


def _load_safetensors_file(path: Path) -> Dict[str, np.ndarray]:
    """Minimal pure-Python safetensors reader supporting F32, F16, BF16."""
    tensors: Dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        base_off = 8 + hlen
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(base_off + start)
            raw = f.read(end - start)
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype} for {k}")
            tensors[k] = np.ascontiguousarray(arr)
    return tensors


def _load_raw_state_dict(ckpt_path: Path) -> Dict[str, np.ndarray]:
    if ckpt_path.is_dir():
        idx = ckpt_path / "model.safetensors.index.json"
        single = ckpt_path / "model.safetensors"
        if idx.is_file():
            meta = json.loads(idx.read_text(encoding="utf-8"))
            out: Dict[str, np.ndarray] = {}
            for shard in sorted(set(meta["weight_map"].values())):
                out.update(_load_safetensors_file(ckpt_path / shard))
            return out
        if single.is_file():
            return _load_safetensors_file(single)
        pths = sorted(ckpt_path.glob("*.pth")) + sorted(ckpt_path.glob("*.pt"))
        if pths:
            ckpt_path = pths[0]
        else:
            raise FileNotFoundError(f"No .safetensors or .pth found in {ckpt_path}")

    if ckpt_path.suffix == ".safetensors":
        return _load_safetensors_file(ckpt_path)

    import torch

    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    out = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        if k.endswith("_extra_state"):
            continue
        t = v.detach().cpu()
        if t.is_floating_point():
            out[k] = np.ascontiguousarray(t.to(torch.float32).numpy())
        elif t.dtype in (torch.int32, torch.int64):
            out[k] = np.ascontiguousarray(t.to(torch.int32).numpy())
    return out


def normalize_esmc_keys(raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Normalize either legacy Biohub `.pth` or published HF safetensors keys to canonical layout."""
    out: Dict[str, np.ndarray] = {}
    for k, v in raw.items():
        if k.endswith("_extra_state"):
            continue
        nk = k
        if nk.startswith("esmc."):
            nk = nk[len("esmc."):]
        if nk.startswith("lm_head."):
            nk = "sequence_head." + nk[len("lm_head."):]
        out[nk] = np.ascontiguousarray(v.astype(np.float32) if np.issubdtype(v.dtype, np.floating) else v)

    # Support published HF layout where q_proj/k_proj/v_proj or gate_proj/up_proj are split
    layer_indices = set()
    for k in out:
        m = re.match(r"transformer\.blocks\.(\d+)\.", k)
        if m:
            layer_indices.add(int(m.group(1)))

    for i in sorted(layer_indices):
        p = f"transformer.blocks.{i}."
        if (p + "attn.layernorm_qkv.1.weight") not in out and (p + "attn.q_proj.weight") in out:
            q = out.pop(p + "attn.q_proj.weight")
            k_w = out.pop(p + "attn.k_proj.weight")
            v_w = out.pop(p + "attn.v_proj.weight")
            out[p + "attn.layernorm_qkv.1.weight"] = np.ascontiguousarray(np.concatenate([q, k_w, v_w], axis=0))
        if (p + "attn.layernorm_qkv.0.weight") not in out and (p + "attn.layernorm_qkv.layer_norm_weight") in out:
            out[p + "attn.layernorm_qkv.0.weight"] = out.pop(p + "attn.layernorm_qkv.layer_norm_weight")
            out[p + "attn.layernorm_qkv.0.bias"] = out.pop(p + "attn.layernorm_qkv.layer_norm_bias")
        if (p + "attn.layernorm_qkv.1.weight") not in out and (p + "attn.layernorm_qkv.weight") in out:
            out[p + "attn.layernorm_qkv.1.weight"] = out.pop(p + "attn.layernorm_qkv.weight")
        if (p + "ffn.0.weight") not in out and (p + "ffn.layer_norm_weight") in out:
            out[p + "ffn.0.weight"] = out.pop(p + "ffn.layer_norm_weight")
            out[p + "ffn.0.bias"] = out.pop(p + "ffn.layer_norm_bias")
        if (p + "ffn.1.weight") not in out and (p + "ffn.fc1_weight") in out:
            out[p + "ffn.1.weight"] = out.pop(p + "ffn.fc1_weight")
        if (p + "ffn.3.weight") not in out and (p + "ffn.fc2_weight") in out:
            out[p + "ffn.3.weight"] = out.pop(p + "ffn.fc2_weight")
        if (p + "ffn.1.weight") not in out and (p + "ffn.gate_proj.weight") in out:
            g = out.pop(p + "ffn.gate_proj.weight")
            u = out.pop(p + "ffn.up_proj.weight")
            out[p + "ffn.1.weight"] = np.ascontiguousarray(np.concatenate([g, u], axis=0))
        if (p + "ffn.3.weight") not in out and (p + "ffn.down_proj.weight") in out:
            out[p + "ffn.3.weight"] = out.pop(p + "ffn.down_proj.weight")
    return out


def pack_esmc(ckpt_path: Path, out_path: Path, head_dim: int = 64, scale_residue: bool = True) -> None:
    raw = _load_raw_state_dict(ckpt_path)
    tensors = normalize_esmc_keys(raw)

    embed_w = tensors["embed.weight"]
    vocab_size, hidden_size = embed_w.shape
    num_layers = 0
    while f"transformer.blocks.{num_layers}.attn.out_proj.weight" in tensors:
        num_layers += 1
    if num_layers == 0:
        raise RuntimeError("Could not detect any ESM-C transformer blocks in checkpoint")
    if hidden_size % head_dim != 0:
        raise ValueError(f"hidden_size={hidden_size} not divisible by head_dim={head_dim}")
    num_heads = hidden_size // head_dim
    ffn_dim = int(tensors["transformer.blocks.0.ffn.3.weight"].shape[1])

    # Validate required tensors
    required_global = [
        "embed.weight",
        "transformer.norm.weight",
        "sequence_head.0.weight",
        "sequence_head.0.bias",
        "sequence_head.2.weight",
        "sequence_head.2.bias",
        "sequence_head.3.weight",
        "sequence_head.3.bias",
    ]
    for rk in required_global:
        if rk not in tensors:
            raise KeyError(f"Missing required ESM-C tensor: {rk}")
    for i in range(num_layers):
        p = f"transformer.blocks.{i}."
        for sub in (
            "attn.layernorm_qkv.0.weight",
            "attn.layernorm_qkv.0.bias",
            "attn.layernorm_qkv.1.weight",
            "attn.q_ln.weight",
            "attn.k_ln.weight",
            "attn.out_proj.weight",
            "ffn.0.weight",
            "ffn.0.bias",
            "ffn.1.weight",
            "ffn.3.weight",
        ):
            if (p + sub) not in tensors:
                raise KeyError(f"Missing required ESM-C layer tensor: {p + sub}")

    # Self-describing metadata tensor
    tensors["plm_config"] = np.array(
        [
            int(hidden_size),
            int(num_layers),
            int(num_heads),
            int(head_dim),
            int(ffn_dim),
            int(vocab_size),
            1 if scale_residue else 0,
            10000,
        ],
        dtype=np.int32,
    )

    print(
        f"[pack_esmc] Detected ESM-C config: hidden_size={hidden_size}, num_layers={num_layers}, "
        f"num_heads={num_heads}, head_dim={head_dim}, ffn_dim={ffn_dim}, vocab_size={vocab_size}, "
        f"scale_residue={scale_residue}"
    )
    write_cudw(tensors, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Pack ESM-C checkpoint (.pth / safetensors) into CUDW format.")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to .pth, .safetensors, or HF model directory")
    p.add_argument("--out", type=Path, required=True, help="Output .cudw file path")
    p.add_argument("--head-dim", type=int, default=64, help="Attention head dimension (default: 64)")
    p.add_argument("--no-scale-residue", action="store_true", help="Disable sqrt(n_layers/36) residual scaling")
    args = p.parse_args()
    pack_esmc(args.ckpt, args.out, head_dim=args.head_dim, scale_residue=not args.no_scale_residue)


if __name__ == "__main__":
    main()
