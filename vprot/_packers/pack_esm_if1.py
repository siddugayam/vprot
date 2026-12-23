#!/usr/bin/env python3
"""Pack upstream ESM-IF1 checkpoint (esm_if1_gvp4_t16_142M_UR50.pt) into CUDW v1 binary slab."""
from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Dict

import numpy as np
import torch


def write_cudw(tensors: Dict[str, np.ndarray], out_path: Path) -> None:
    """Write a dict of contiguous float32/int32/int64 numpy arrays to CUDW v1 format."""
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
        if arr.dtype == np.float64:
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

    print(f"Wrote {len(names)} tensors ({cur / 1e6:.2f} MB slab) -> {out_path}")


def _canonicalize_esm_if1_key(s: str) -> str:
    """Apply exact key renaming from facebookresearch/esm/esm/pretrained.py."""
    s = s.replace("W_v", "embed_graph.embed_node")
    s = s.replace("W_e", "embed_graph.embed_edge")
    s = s.replace("embed_scores.0", "embed_confidence")
    s = s.replace("embed_score.", "embed_graph.embed_confidence.")
    s = s.replace("seq_logits_projection.", "")
    s = s.replace("embed_ingraham_features", "embed_dihedrals")
    s = s.replace("embed_gvp_in_local_frame.0", "embed_gvp_output")
    s = s.replace("embed_features_in_local_frame.0", "embed_gvp_input_features")
    return s


def pack_esm_if1(ckpt_path: Path, out_path: Path) -> None:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    args = ckpt["args"]
    raw_sd = ckpt["model"]

    tensors: Dict[str, np.ndarray] = {}
    for k, v in raw_sd.items():
        if "version" in k or "_float_tensor" in k:
            continue
        if not isinstance(v, torch.Tensor):
            continue
        ck = _canonicalize_esm_if1_key(k)
        t = v.detach().cpu()
        if t.is_floating_point():
            tensors[ck] = np.ascontiguousarray(t.to(torch.float32).numpy())
        elif t.dtype in (torch.int32, torch.int64):
            tensors[ck] = np.ascontiguousarray(t.numpy())

    vocab_size = int(tensors["encoder.embed_tokens.weight"].shape[0])
    embed_dim = int(tensors["encoder.embed_tokens.weight"].shape[1])
    ffn_dim = int(tensors["encoder.layers.0.fc1.weight"].shape[0])
    meta_cfg = np.array(
        [
            int(getattr(args, "encoder_layers", 8)),
            int(getattr(args, "decoder_layers", 8)),
            embed_dim,
            ffn_dim,
            int(getattr(args, "encoder_attention_heads", 8)),
            vocab_size,
            int(getattr(args, "gvp_num_encoder_layers", 4)),
            int(getattr(args, "gvp_node_hidden_dim_scalar", 1024)),
            int(getattr(args, "gvp_node_hidden_dim_vector", 256)),
            int(getattr(args, "gvp_edge_hidden_dim_scalar", 32)),
            int(getattr(args, "gvp_edge_hidden_dim_vector", 1)),
            int(getattr(args, "gvp_top_k_neighbors", 30)),
        ],
        dtype=np.int32,
    )
    tensors["meta.config"] = meta_cfg
    write_cudw(tensors, out_path)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Pack ESM-IF1 .pt checkpoint into CUDW v1 format.")
    p.add_argument(
        "--ckpt",
        type=Path,
        default=repo_root / "tmp" / "invfold_ckpt" / "esm_if1_gvp4_t16_142M_UR50.pt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=repo_root / "weights" / "invfold" / "esm_if1.cudw",
    )
    args = p.parse_args()
    pack_esm_if1(args.ckpt, args.out)


if __name__ == "__main__":
    main()
