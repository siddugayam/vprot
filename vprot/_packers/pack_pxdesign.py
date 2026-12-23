#!/usr/bin/env python3
"""Pack ByteDance PXDesign (pxdesign_v0.1.0.pt) into a vProt CUDW v1 weight slab.

Usage:
    python3 scripts/pack_pxdesign.py \
        --ckpt tmp/pxdesign_ckpt/pxdesign_v0.1.0.pt \
        --out weights/pxdesign/pxdesign_v0.1.0.cudw
"""

from __future__ import annotations

import argparse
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

    for raw_name in sorted(state_dict.keys()):
        tensor = state_dict[raw_name]
        name = raw_name[7:] if raw_name.startswith("module.") else raw_name
        arr = np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy())
        raw = arr.tobytes()
        offset = align16(offset)
        entries.append((name, tuple(int(s) for s in arr.shape), offset, len(raw), raw))
        offset += len(raw)

    slab_bytes = align16(offset)

    # Build header to determine exact data_offset (16-byte aligned).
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
    ap = argparse.ArgumentParser(description="Pack PXDesign checkpoint to CUDW v1 format.")
    ap.add_argument("--ckpt", required=True, help="Path to pxdesign_v0.1.0.pt")
    ap.add_argument("--out", required=True, help="Output .cudw path")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    # Keep only inference weights (design_condition_embedder + diffusion_module).
    filtered = {}
    for k, v in sd.items():
        clean = k[7:] if k.startswith("module.") else k
        if clean.startswith("design_condition_embedder.") or clean.startswith("diffusion_module."):
            filtered[clean] = v

    if len(filtered) != 732:
        raise RuntimeError(f"Expected 732 inference tensors in pxdesign_v0.1.0, found {len(filtered)}")

    out_path = Path(args.out)
    n_tensors, total_bytes = pack_cudw(filtered, out_path)
    total_params = sum(int(t.numel()) for t in filtered.values())
    print(
        f"Packed {n_tensors} tensors ({total_params:,} params) -> {out_path} "
        f"({total_bytes / (1024 * 1024):.2f} MiB)"
    )


if __name__ == "__main__":
    main()
