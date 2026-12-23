#!/usr/bin/env python3
"""Pack ProGen2 HuggingFace checkpoints (safetensors or PyTorch .bin) into 256-byte-aligned
flat FP32 CUDW v1 weight slabs for native C++/CUDA `vprot-progen2`.

Supports all 5 open ProGen2 sizes:
  - progen2-small  (E=1024, L=12, H=16, D=64,  rot=32, I=4096,  V=32)
  - progen2-medium (E=1536, L=27, H=16, D=96,  rot=48, I=6144,  V=32)
  - progen2-base   (E=1536, L=27, H=16, D=96,  rot=48, I=6144,  V=32)
  - progen2-large  (E=2560, L=32, H=32, D=80,  rot=64, I=10240, V=51200)
  - progen2-xlarge (E=4096, L=32, H=16, D=256, rot=64, I=16384, V=32)

CRITICAL: De-interleaves ProGen2's mp_num=8 packed QKV projection weights
(`[8, 3, E//8, E]` in (Q, V, K) order!) into canonical `[Q; K; V]` (`[3*E, E]`) rows
so native CUDA kernels get contiguous Q, K, V slices with zero runtime permutation cost.

Usage:
  python3 scripts/pack_progen2.py \
      --model-dir tmp/plm_downloads/progen2_small \
      --out weights/plm/progen2_small.cudw
"""
from __future__ import annotations

import argparse
import json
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

    print(f"[pack_progen2] Wrote {len(names)} tensors ({cur / 1e6:.2f} MB slab) -> {out_path}")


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


def _load_weights_from_dir(model_dir: Path) -> Dict[str, np.ndarray]:
    idx = model_dir / "model.safetensors.index.json"
    single = model_dir / "model.safetensors"
    if idx.is_file():
        meta = json.loads(idx.read_text(encoding="utf-8"))
        out: Dict[str, np.ndarray] = {}
        for shard in sorted(set(meta["weight_map"].values())):
            out.update(_load_safetensors_file(model_dir / shard))
        return out
    if single.is_file():
        return _load_safetensors_file(single)

    import torch

    pt_idx = model_dir / "pytorch_model.bin.index.json"
    pt_single = model_dir / "pytorch_model.bin"
    if pt_idx.is_file():
        meta = json.loads(pt_idx.read_text(encoding="utf-8"))
        out = {}
        for shard in sorted(set(meta["weight_map"].values())):
            sd = torch.load(str(model_dir / shard), map_location="cpu", weights_only=True)
            for k, v in sd.items():
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    out[k] = np.ascontiguousarray(v.detach().cpu().to(torch.float32).numpy())
        return out
    if pt_single.is_file():
        sd = torch.load(str(pt_single), map_location="cpu", weights_only=True)
        return {
            k: np.ascontiguousarray(v.detach().cpu().to(torch.float32).numpy())
            for k, v in sd.items()
            if isinstance(v, torch.Tensor) and v.is_floating_point()
        }
    raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found in {model_dir}")


def _deinterleave_progen2_qkv(w_qkv: np.ndarray, embed_dim: int, mp_num: int = 8) -> np.ndarray:
    """Convert ProGen2 mp_num=8 QKV weight [3*E, E] (Q, V, K interleaved per shard)
    into canonical [Q; K; V] layout of shape [3*E, E].

    Matches modeling_progen.py:
        qkv_split = qkv.reshape(..., mp_num, -1)
        query, value, key = torch.split(qkv_split, embed_dim // mp_num, dim=-1)
    """
    if w_qkv.shape != (3 * embed_dim, embed_dim):
        raise ValueError(f"Unexpected qkv_proj.weight shape {w_qkv.shape}, expected {(3 * embed_dim, embed_dim)}")
    if embed_dim % mp_num != 0:
        raise ValueError(f"embed_dim={embed_dim} not divisible by mp_num={mp_num}")
    shard_dim = embed_dim // mp_num
    w4 = w_qkv.reshape(mp_num, 3, shard_dim, embed_dim)
    w_q = w4[:, 0, :, :].reshape(embed_dim, embed_dim)
    w_v = w4[:, 1, :, :].reshape(embed_dim, embed_dim)
    w_k = w4[:, 2, :, :].reshape(embed_dim, embed_dim)
    return np.ascontiguousarray(np.concatenate([w_q, w_k, w_v], axis=0))


def pack_progen2(model_dir: Path, out_path: Path) -> None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    embed_dim = int(cfg.get("embed_dim", cfg.get("n_embd")))
    n_layer = int(cfg["n_layer"])
    n_head = int(cfg["n_head"])
    head_dim = embed_dim // n_head
    if head_dim * n_head != embed_dim:
        raise ValueError(f"embed_dim={embed_dim} not divisible by n_head={n_head}")
    inner_dim = int(cfg["n_inner"]) if cfg.get("n_inner") is not None else 4 * embed_dim
    rotary_dim = int(cfg["rotary_dim"]) if cfg.get("rotary_dim") is not None else head_dim
    n_positions = int(cfg.get("n_positions", 1024))

    raw = _load_weights_from_dir(model_dir)
    tensors: Dict[str, np.ndarray] = {}

    # Copy required tensors and de-interleave QKV weights
    wte = raw["transformer.wte.weight"]
    vocab_size = int(wte.shape[0])
    lm_w = raw["lm_head.weight"]
    lm_b = raw["lm_head.bias"]
    if lm_w.shape != (vocab_size, embed_dim):
        raise ValueError(f"lm_head.weight shape {lm_w.shape} != ({vocab_size}, {embed_dim})")

    tensors["transformer.wte.weight"] = np.ascontiguousarray(wte.astype(np.float32))
    tensors["transformer.ln_f.weight"] = np.ascontiguousarray(raw["transformer.ln_f.weight"].astype(np.float32))
    tensors["transformer.ln_f.bias"] = np.ascontiguousarray(raw["transformer.ln_f.bias"].astype(np.float32))
    tensors["lm_head.weight"] = np.ascontiguousarray(lm_w.astype(np.float32))
    tensors["lm_head.bias"] = np.ascontiguousarray(lm_b.astype(np.float32))

    for i in range(n_layer):
        p = f"transformer.h.{i}."
        tensors[p + "ln_1.weight"] = np.ascontiguousarray(raw[p + "ln_1.weight"].astype(np.float32))
        tensors[p + "ln_1.bias"] = np.ascontiguousarray(raw[p + "ln_1.bias"].astype(np.float32))
        tensors[p + "attn.qkv_proj.weight"] = _deinterleave_progen2_qkv(
            raw[p + "attn.qkv_proj.weight"].astype(np.float32), embed_dim, mp_num=8
        )
        tensors[p + "attn.out_proj.weight"] = np.ascontiguousarray(raw[p + "attn.out_proj.weight"].astype(np.float32))
        tensors[p + "mlp.fc_in.weight"] = np.ascontiguousarray(raw[p + "mlp.fc_in.weight"].astype(np.float32))
        tensors[p + "mlp.fc_in.bias"] = np.ascontiguousarray(raw[p + "mlp.fc_in.bias"].astype(np.float32))
        tensors[p + "mlp.fc_out.weight"] = np.ascontiguousarray(raw[p + "mlp.fc_out.weight"].astype(np.float32))
        tensors[p + "mlp.fc_out.bias"] = np.ascontiguousarray(raw[p + "mlp.fc_out.bias"].astype(np.float32))

    # Self-describing metadata tensor
    tensors["plm_config"] = np.array(
        [
            embed_dim,
            n_layer,
            n_head,
            head_dim,
            inner_dim,
            rotary_dim,
            vocab_size,
            n_positions,
        ],
        dtype=np.int32,
    )

    print(
        f"[pack_progen2] Detected ProGen2 config: embed_dim={embed_dim}, n_layer={n_layer}, "
        f"n_head={n_head}, head_dim={head_dim}, inner_dim={inner_dim}, rotary_dim={rotary_dim}, "
        f"vocab_size={vocab_size}, n_positions={n_positions}"
    )
    write_cudw(tensors, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Pack ProGen2 HuggingFace checkpoint into CUDW format.")
    p.add_argument("--model-dir", type=Path, required=True, help="Directory with config.json and model.safetensors/.bin")
    p.add_argument("--out", type=Path, required=True, help="Output .cudw file path")
    args = p.parse_args()
    pack_progen2(args.model_dir, args.out)


if __name__ == "__main__":
    main()
