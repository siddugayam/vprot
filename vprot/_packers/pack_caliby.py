#!/usr/bin/env python3
"""Pack upstream Caliby Lightning checkpoint (.ckpt) into CUDW v1 binary slab."""
from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Dict

import numpy as np
import torch


POTTS_PARAM_MAP = {
    "linear": 0,
    "factor": 1,
    "score": 2,
    "score_zsum": 3,
    "score_scale": 4,
}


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


def _clean_caliby_key(k: str) -> str | None:
    """Strip Lightning / torch.compile prefixes and return canonical CalibyMPNN key."""
    k = k.replace("_orig_mod.", "")
    if k.startswith("model."):
        k = k[len("model.") :]
    for prefix in ("denoiser.atom_mpnn.", "denoiser.mpnn."):
        if k.startswith(prefix):
            return k[len(prefix) :]
    return None


def pack_caliby(ckpt_path: Path, out_path: Path) -> None:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    hp_cfg = ckpt.get("hyper_parameters", {}).get("cfg", {})
    denoiser_cfg = hp_cfg.get("model", {}).get("denoiser", {})
    mpnn_cfg = denoiser_cfg.get("mpnn", {})
    tf_cfg = mpnn_cfg.get("token_features", {})
    potts_cfg = mpnn_cfg.get("potts", {})

    tensors: Dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        ck = _clean_caliby_key(k)
        if ck is None:
            continue
        t = v.detach().cpu()
        if t.is_floating_point():
            arr = np.ascontiguousarray(t.to(torch.float32).numpy())
            if arr.ndim == 0:
                arr = arr.reshape(1)
            tensors[ck] = arr
        elif t.dtype in (torch.int32, torch.int64):
            arr = np.ascontiguousarray(t.numpy())
            if arr.ndim == 0:
                arr = arr.reshape(1)
            tensors[ck] = arr

    if "token_features.edge_embedding.weight" not in tensors:
        raise ValueError(f"Checkpoint {ckpt_path} does not appear to contain CalibyMPNN weights.")

    n_channel = int(tensors["W_e.weight"].shape[0])
    n_tokens = int(tensors["W_s.weight"].shape[1])
    edge_in = int(tensors["token_features.edge_embedding.weight"].shape[1])
    num_pos = int(tensors["token_features.embeddings.linear.weight"].shape[0])
    n_layers = int(mpnn_cfg.get("n_layers", 3))
    k_neighbors = int(mpnn_cfg.get("k_neighbors", 48))
    num_rbf = int(tf_cfg.get("num_rbf", 16))
    ca_only = 1 if bool(tf_cfg.get("ca_only", False)) else 0
    use_multichain = 1 if bool(tf_cfg.get("use_multichain_encoding", False)) else 0

    # Infer model_version from edge_in if not explicitly set
    default_mv = 0 if edge_in == (num_pos + num_rbf * (23 * 23) + 1) else 1
    model_version = int(denoiser_cfg.get("model_version", default_mv))

    k_neighbors_potts_raw = potts_cfg.get("k_neighbors_potts", None)
    k_neighbors_potts = int(k_neighbors_potts_raw) if k_neighbors_potts_raw is not None else k_neighbors
    param_str = str(potts_cfg.get("parameterization", "factor"))
    scale_beta = 1 if param_str.endswith("_beta") else 0
    base_param = param_str.split("_beta")[0]
    param_id = POTTS_PARAM_MAP[base_param]
    num_factors_raw = potts_cfg.get("num_factors", None)
    num_factors = int(num_factors_raw) if num_factors_raw is not None else 0
    symmetric_J = 1 if bool(potts_cfg.get("symmetric_J", True)) else 0
    has_W_out = 1 if "W_out.weight" in tensors else 0

    meta_cfg = np.array(
        [
            n_channel,
            k_neighbors,
            n_layers,
            num_rbf,
            num_pos,
            n_tokens,
            k_neighbors_potts,
            model_version,
            ca_only,
            use_multichain,
            param_id,
            num_factors,
            symmetric_J,
            has_W_out,
            scale_beta,
            edge_in,
        ],
        dtype=np.int32,
    )
    tensors["meta.config"] = meta_cfg
    write_cudw(tensors, out_path)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Pack Caliby .ckpt checkpoint into CUDW v1 format.")
    p.add_argument(
        "--ckpt",
        type=Path,
        default=repo_root / "tmp" / "invfold_ckpt" / "caliby.ckpt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=repo_root / "weights" / "invfold" / "caliby.cudw",
    )
    args = p.parse_args()
    pack_caliby(args.ckpt, args.out)


if __name__ == "__main__":
    main()
