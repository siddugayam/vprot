#!/usr/bin/env python3
"""Pack upstream Genie 3 V1 Lightning checkpoint (step=600000.ckpt) into CUDW v1 binary slab.

Usage:
    .venv-oracle/bin/python scripts/pack_genie3.py \
        --ckpt tmp/genie3_ckpt/step=600000.ckpt \
        --out weights/genie3/genie3_v1.cudw
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import urllib.request
from pathlib import Path
from typing import Dict

import numpy as np
import torch


GENIE3_V1_URL = (
    "https://huggingface.co/yeqinglin/genie3/resolve/"
    "9ae31ebb8c56eebdc05ab282a8fd3f6a6d2a03a2/pretrained/v1/checkpoints/step%3D600000.ckpt"
)
GENIE3_V1_SHA256 = "57039afcd4e5a66e58c52ba1ece256bc311a4294a31c37fca7301dd3a4c4479e"


def write_cudw(tensors: Dict[str, np.ndarray], out_path: Path) -> None:
    """Write contiguous float32/int32/int64 arrays to CUDW v1 format (256-byte aligned)."""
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
        cur = (cur + 255) & ~255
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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_key(k: str) -> str | None:
    k = k.replace("_orig_mod.", "")
    if k.startswith("model."):
        return k[len("model.") :]
    return None


def pack_genie3(ckpt_path: Path, out_path: Path, verify_sha: bool = True) -> None:
    if verify_sha:
        digest = _sha256(ckpt_path)
        if digest != GENIE3_V1_SHA256:
            print(f"[warn] SHA-256 mismatch: got {digest}, expected {GENIE3_V1_SHA256}")
        else:
            print(f"[ok] Verified SHA-256: {digest}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    tensors: Dict[str, np.ndarray] = {}
    total_params = 0
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        ck = _clean_key(k)
        if ck is None:
            continue
        t = v.detach().cpu()
        if t.is_floating_point():
            arr = np.ascontiguousarray(t.to(torch.float32).numpy())
        elif t.dtype in (torch.int32, torch.int64):
            arr = np.ascontiguousarray(t.numpy())
        else:
            raise ValueError(f"Unsupported tensor dtype {t.dtype} for {k}")
        if arr.ndim == 0:
            arr = arr.reshape(1)
        tensors[ck] = arr
        total_params += arr.size

    required = [
        "single_feature_net.linear.weight",
        "pair_feature_net.linear_zi.weight",
        "pair_feature_net.linear_zj.weight",
        "pair_feature_net.relpos_embedder.linear_relpos.weight",
        "pair_feature_net.linear_template.weight",
        "pair_feature_net.linear_cond_template.weight",
        "sequence_net.net.0.weight",
        "sequence_net.net.2.weight",
        "sequence_net.net.4.weight",
    ]
    for rk in required:
        if rk not in tensors:
            raise KeyError(f"Missing required Genie 3 V1 tensor: {rk}")

    c_s, c_s_input = tensors["single_feature_net.linear.weight"].shape
    c_z = int(tensors["pair_feature_net.linear_zi.weight"].shape[0])
    c_seq_hidden = int(tensors["sequence_net.net.0.weight"].shape[0])

    n_pair_layers = 0
    while f"pair_transform_net.net.{n_pair_layers}.tri_mul_out.linear_a_p.weight" in tensors:
        n_pair_layers += 1

    n_struct_layers = 0
    while f"structure_net.net.{n_struct_layers}.ipa.head_weights" in tensors:
        n_struct_layers += 1

    n_head_ipa = int(tensors["structure_net.net.0.ipa.head_weights"].shape[0])
    c_hidden_ipa = int(tensors["structure_net.net.0.ipa.linear_q.weight"].shape[0]) // n_head_ipa
    n_qk_point = int(tensors["structure_net.net.0.ipa.linear_q_points.weight"].shape[0]) // (n_head_ipa * 3)
    n_qkv_point = int(tensors["structure_net.net.0.ipa.linear_kv_points.weight"].shape[0]) // (n_head_ipa * 3)
    n_v_point = n_qkv_point - n_qk_point
    n_global_token = 10
    n_timestep = 1000

    tensors["meta.config"] = np.array(
        [
            c_s,
            c_z,
            n_pair_layers,
            n_struct_layers,
            n_global_token,
            n_head_ipa,
            c_hidden_ipa,
            n_qk_point,
            n_v_point,
            n_timestep,
            c_s_input,
            c_seq_hidden,
        ],
        dtype=np.int32,
    )

    print(
        f"Genie 3 V1 config: c_s={c_s}, c_z={c_z}, c_s_input={c_s_input}, "
        f"pair_layers={n_pair_layers}, struct_layers={n_struct_layers}, "
        f"n_global={n_global_token}, heads={n_head_ipa}, c_hid={c_hidden_ipa}, "
        f"qk_pts={n_qk_point}, v_pts={n_v_point}, seq_hid={c_seq_hidden}, "
        f"params={total_params:,}"
    )
    write_cudw(tensors, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Pack Genie 3 V1 checkpoint into CUDW v1 format.")
    p.add_argument(
        "--ckpt",
        type=Path,
        default=Path("tmp/genie3_ckpt/step=600000.ckpt"),
        help="Path to upstream Genie 3 step=600000.ckpt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("weights/genie3/genie3_v1.cudw"),
        help="Output .cudw path",
    )
    p.add_argument("--download", action="store_true", help="Download checkpoint if missing")
    p.add_argument("--no-verify-sha", action="store_true", help="Skip SHA-256 verification")
    args = p.parse_args()

    if not args.ckpt.exists():
        if not args.download:
            raise FileNotFoundError(
                f"Checkpoint not found at {args.ckpt}. Pass --download or provide --ckpt."
            )
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {GENIE3_V1_URL} -> {args.ckpt} ...")
        urllib.request.urlretrieve(GENIE3_V1_URL, str(args.ckpt))

    pack_genie3(args.ckpt, args.out, verify_sha=not args.no_verify_sha)


if __name__ == "__main__":
    main()
