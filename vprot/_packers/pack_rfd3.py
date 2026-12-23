#!/usr/bin/env python3
"""Pack RosettaCommons RFdiffusion3 (rfd3_latest.ckpt) EMA shadow weights into vProt CUDW v1 format.

Usage:
    python3 scripts/pack_rfd3.py \
        --ckpt tmp/rfd3_ckpt/rfd3_latest.ckpt \
        --out weights/rfd3/rfd3_latest.cudw
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch


CUDW_MAGIC = b"CUDW"
CUDW_VERSION = 1
DTYPE_F32 = 0


def align16(n: int) -> int:
    return (n + 15) & ~15


def pack_cudw(state_dict: dict[str, torch.Tensor], out_path: Path) -> tuple[int, int]:
    entries: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    offset = 0

    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        arr = np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy())
        raw = arr.tobytes()
        offset = align16(offset)
        entries.append((name, tuple(int(s) for s in arr.shape), offset, len(raw), raw))
        offset += len(raw)

    slab_bytes = align16(offset)

    header = bytearray()
    header += CUDW_MAGIC
    header += struct.pack("<III", CUDW_VERSION, len(entries), 0)
    for name, shape, off, nbytes, _ in entries:
        nb = name.encode("utf-8")
        header += struct.pack("<I", len(nb))
        header += nb
        header += struct.pack("<I", len(shape))
        if shape:
            header += struct.pack(f"<{len(shape)}q", *shape)
        header += struct.pack("<IQQ", DTYPE_F32, off, nbytes)

    data_offset = align16(len(header) + 8)
    header += struct.pack("<Q", data_offset)
    if len(header) < data_offset:
        header += b"\x00" * (data_offset - len(header))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        cur = 0
        for _, _, off, nbytes, raw in entries:
            if off > cur:
                f.write(b"\x00" * (off - cur))
                cur = off
            f.write(raw)
            cur += nbytes
        if slab_bytes > cur:
            f.write(b"\x00" * (slab_bytes - cur))
    os.replace(tmp_path, out_path)
    return len(entries), data_offset + slab_bytes


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack RFdiffusion3 checkpoint (EMA shadow) to CUDW v1 format.")
    ap.add_argument("--ckpt", required=True, help="Path to rfd3_latest.ckpt")
    ap.add_argument("--out", required=True, help="Output .cudw path")
    ap.add_argument("--use-non-ema", action="store_true", help="Pack model.* instead of EMA shadow.* weights")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    prefix = "model." if args.use_non_ema else "shadow."
    if not any(k.startswith(prefix) for k in sd.keys()):
        # Fallback if checkpoint already stripped prefix
        prefix = ""

    filtered: dict[str, torch.Tensor] = {}
    use_rmsnorm = True
    for k, v in sd.items():
        if prefix and not k.startswith(prefix):
            continue
        clean = k[len(prefix):] if prefix else k
        if clean == "use_rmsnorm":
            use_rmsnorm = bool(v.item())
            continue
        if not isinstance(v, torch.Tensor):
            continue
        filtered[clean] = v

    if not use_rmsnorm:
        raise RuntimeError("Checkpoint has use_rmsnorm=False; vprot-rfd3 expects RMSNorm checkpoints")

    if len(filtered) != 807:
        raise RuntimeError(f"Expected 807 inference tensors under '{prefix}', found {len(filtered)}")

    out_path = Path(args.out)
    n_tensors, total_bytes = pack_cudw(filtered, out_path)
    total_params = sum(int(t.numel()) for t in filtered.values())

    # Write companion metadata JSON
    sha = hashlib.sha256()
    with open(out_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)

    meta = {
        "model": "vprot-rfd3",
        "source_ckpt": os.path.basename(args.ckpt),
        "weights_branch": "model" if args.use_non_ema else "shadow_ema",
        "format": "CUDW_v1",
        "dtype": "float32",
        "use_rmsnorm": use_rmsnorm,
        "num_tensors": n_tensors,
        "total_params": total_params,
        "file_bytes": total_bytes,
        "sha256": sha.hexdigest(),
        "arch": {
            "c_s": 384,
            "c_z": 128,
            "c_token": 768,
            "c_atom": 128,
            "c_atompair": 16,
            "c_t_embed": 256,
            "sigma_data": 16.0,
            "n_recycle": 2,
            "n_encoder_blocks": 3,
            "n_transformer_blocks": 18,
            "n_decoder_blocks": 3,
            "n_token_init_pairformer": 2,
            "n_diff_token_pairformer": 2,
            "n_attn_keys": 128,
            "n_attn_seq_neighbours": 2,
            "use_local_token_attention": True,
            "n_local_tokens": 32,
            "n_token_keys": 128,
            "upcast_n_split": 3,
            "r_max": 32,
            "s_max": 2,
        },
    }
    meta_path = out_path.with_name(out_path.stem + "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(
        f"Packed {n_tensors} tensors ({total_params:,} params) -> {out_path} "
        f"({total_bytes / (1024 * 1024):.2f} MiB, sha256={meta['sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
