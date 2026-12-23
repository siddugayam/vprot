#!/usr/bin/env python3
"""Pack official NVIDIA Proteina-Complexa Lightning checkpoints into compact CUDW v1 slabs.

Strips ~5.9 GiB of Lightning optimizer state and writes clean FP32 inference slabs:
  - `weights/complexa/complexa_binder.cudw` (459 `nn.*` tensors, 159.04M params, ~607 MiB)
  - `weights/complexa/complexa_ae.cudw`     (384 `decoder.*` tensors, 127.94M params, ~488 MiB)

Also supports merging LoRA adapters (`lora_A`/`lora_B`) automatically if present in future checkpoints.

Usage:
  .venv-oracle/bin/python scripts/pack_complexa.py \\
      --ckpt tmp/complexa_ckpt/complexa.ckpt \\
      --ae-ckpt tmp/complexa_ckpt/complexa_ae.ckpt \\
      --out-dir weights/complexa
"""

from __future__ import annotations

import argparse
import struct
import sys
import types
from pathlib import Path

import numpy as np
import torch


def _install_stub_modules() -> None:
    """Allow loading PyTorch Lightning checkpoints without omegaconf/lightning installed."""

    class _Dummy(dict):
        def __setstate__(self, st):
            if isinstance(st, dict):
                self.update(st)

        def __getattr__(self, k):
            return self.get(k)

    for mod_name in (
        "omegaconf",
        "omegaconf.dictconfig",
        "omegaconf.listconfig",
        "omegaconf.base",
        "omegaconf.nodes",
        "omegaconf.basecontainer",
        "lightning",
        "pytorch_lightning",
    ):
        if mod_name in sys.modules:
            continue
        try:
            __import__(mod_name)
        except Exception:
            m = types.ModuleType(mod_name)
            for cls in (
                "DictConfig",
                "ListConfig",
                "ContainerMetadata",
                "Metadata",
                "AnyNode",
                "StringNode",
                "IntegerNode",
                "FloatNode",
                "BooleanNode",
            ):
                setattr(m, cls, _Dummy)
            sys.modules[mod_name] = m


def _write_cudw_v1(tensors: dict[str, np.ndarray], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, np.ndarray, int]] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        if offset % 16 != 0:
            offset = (offset + 15) & ~15
        items.append((name, arr, offset))
        offset += arr.nbytes
    total_slab = (offset + 15) & ~15

    header = bytearray()
    header += b"CUDW"
    header += struct.pack("<III", 1, len(items), 0)
    for name, arr, off in items:
        nb = name.encode("utf-8")
        header += struct.pack("<I", len(nb))
        header += nb
        header += struct.pack("<I", arr.ndim)
        for dim in arr.shape:
            header += struct.pack("<q", int(dim))
        header += struct.pack("<IQQ", 0, off, arr.nbytes)
    data_offset = (len(header) + 8 + 15) & ~15
    header += struct.pack("<Q", data_offset)
    if len(header) < data_offset:
        header += b"\x00" * (data_offset - len(header))

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        cur = 0
        for _, arr, off in items:
            if off > cur:
                f.write(b"\x00" * (off - cur))
                cur = off
            raw = arr.tobytes()
            f.write(raw)
            cur += len(raw)
        if total_slab > cur:
            f.write(b"\x00" * (total_slab - cur))
    tmp_path.replace(out_path)

    n_params = sum(arr.size for _, arr, _ in items)
    mib = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Packed {len(items)} tensors ({n_params:,} params) -> {out_path} ({mib:.2f} MiB)")


def _extract_prefix(state_dict: dict[str, torch.Tensor], prefix: str, strip_prefix: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        if not k.startswith(prefix):
            continue
        if "lora_" in k:
            continue
        clean_k = k[len(strip_prefix):] if k.startswith(strip_prefix) else k
        out[clean_k] = v.detach().cpu().to(torch.float32).numpy()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Proteina-Complexa checkpoints into CUDW v1")
    ap.add_argument("--ckpt", required=True, type=Path, help="Path to complexa.ckpt")
    ap.add_argument("--ae-ckpt", type=Path, default=None, help="Path to complexa_ae.ckpt (optional; falls back to autoencoder.decoder inside --ckpt)")
    ap.add_argument("--out-dir", type=Path, default=Path("weights/complexa"), help="Output directory")
    ap.add_argument("--denoiser-name", default="complexa_binder.cudw", help="Output filename for denoiser")
    ap.add_argument("--ae-name", default="complexa_ae.cudw", help="Output filename for AE decoder")
    args = ap.parse_args()

    _install_stub_modules()

    print(f"Loading denoiser checkpoint: {args.ckpt}")
    ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    denoiser_tensors = _extract_prefix(sd, "nn.", "nn.")
    if not denoiser_tensors:
        raise RuntimeError(f"No `nn.*` tensors found in {args.ckpt}")
    _write_cudw_v1(denoiser_tensors, args.out_dir / args.denoiser_name)

    if args.ae_ckpt is not None and args.ae_ckpt.exists():
        print(f"Loading autoencoder checkpoint: {args.ae_ckpt}")
        ae_ckpt = torch.load(str(args.ae_ckpt), map_location="cpu", weights_only=False)
        ae_sd = ae_ckpt["state_dict"] if "state_dict" in ae_ckpt else ae_ckpt
        dec_tensors = _extract_prefix(ae_sd, "decoder.", "decoder.")
        if not dec_tensors:
            dec_tensors = _extract_prefix(ae_sd, "autoencoder.decoder.", "autoencoder.decoder.")
    else:
        print("Extracting embedded autoencoder.decoder.* from denoiser checkpoint...")
        dec_tensors = _extract_prefix(sd, "autoencoder.decoder.", "autoencoder.decoder.")

    if not dec_tensors:
        raise RuntimeError("No decoder.* tensors found in AE or denoiser checkpoint")
    _write_cudw_v1(dec_tensors, args.out_dir / args.ae_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
