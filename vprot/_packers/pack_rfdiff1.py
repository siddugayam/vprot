"""Pack general RFdiffusion v1 checkpoints (Base_ckpt.pt, Complex_base_ckpt.pt, etc.) into CUDW v1 slabs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from vprot.design.mpnn.pack_weights import write_cudw


def infer_rfdiff1_dims(shapes: dict[str, list[int]]) -> dict[str, int]:
    """Infer RFdiffusion v1 channel and block counts directly from state_dict tensor shapes."""
    d_t1d = shapes["templ_emb.emb_t1d.weight"][1] - 30
    d_t2d = shapes["templ_emb.emb.weight"][1] - 2 * d_t1d
    n_extra = sum(1 for k in shapes if k.startswith("simulator.extra_block.") and k.endswith(".msa2msa.ff.norm.weight"))
    n_main = sum(1 for k in shapes if k.startswith("simulator.main_block.") and k.endswith(".msa2msa.ff.norm.weight"))
    d_msa = shapes["latent_emb.emb.weight"][0]
    d_msa_full = shapes["full_emb.emb.weight"][0]
    d_pair = shapes["latent_emb.emb_left.weight"][1]
    d_templ = shapes["templ_emb.emb.weight"][0]
    return {
        "d_t1d": int(d_t1d),
        "d_t2d": int(d_t2d),
        "n_extra_block": int(n_extra),
        "n_main_block": int(n_main),
        "d_msa": int(d_msa),
        "d_msa_full": int(d_msa_full),
        "d_pair": int(d_pair),
        "d_templ": int(d_templ),
    }


def pack_rfdiff1_checkpoint(
    ckpt_path: Path,
    out_cudw: Path,
    out_meta: Path | None = None,
    state_key: str = "model_state_dict",
) -> dict[str, Any]:
    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt[state_key] if isinstance(ckpt, dict) and state_key in ckpt else ckpt
    tensors: dict[str, np.ndarray] = {}
    shape_map: dict[str, list[int]] = {}
    for k, v in sd.items():
        if torch.is_tensor(v):
            arr = v.detach().cpu().to(torch.float32).numpy()
            tensors[k] = arr
            shape_map[k] = list(arr.shape)

    dims = infer_rfdiff1_dims(shape_map)
    write_cudw(tensors, out_cudw)
    print(
        f"[pack_rfdiff1] {ckpt_path.name} -> {out_cudw} "
        f"(tensors={len(tensors)}, d_t1d={dims['d_t1d']}, d_t2d={dims['d_t2d']}, "
        f"extra={dims['n_extra_block']}, main={dims['n_main_block']})"
    )

    meta: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "state_key": state_key,
        "num_tensors": len(tensors),
        "inferred_dims": dims,
        "shapes": shape_map,
    }
    if isinstance(ckpt, dict) and "config_dict" in ckpt:
        try:
            from omegaconf import OmegaConf

            meta["config_dict"] = OmegaConf.to_container(ckpt["config_dict"], resolve=False)
        except Exception:
            meta["config_dict"] = str(ckpt["config_dict"])

    if out_meta is not None:
        out_meta.parent.mkdir(parents=True, exist_ok=True)
        out_meta.write_text(json.dumps(meta, indent=2, default=str))
        print(f"[pack_rfdiff1] Wrote metadata -> {out_meta}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Pack RFdiffusion v1 .pt checkpoints into CUDW v1 slabs.")
    p.add_argument("--ckpt", type=Path, default=None, help="Input RFdiffusion .pt checkpoint")
    p.add_argument("--out", type=Path, default=None, help="Output .cudw path")
    p.add_argument("--meta", type=Path, default=None, help="Optional metadata JSON path")
    p.add_argument("--state-key", type=str, default="model_state_dict")
    p.add_argument(
        "--weights-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "weights" / "rfdiff1",
        help="Directory for --all packing",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Pack Base_ckpt.pt -> base_ckpt.cudw and Complex_base_ckpt.pt -> complex_base_ckpt.cudw",
    )
    args = p.parse_args()

    if args.all:
        pairs = [
            ("Base_ckpt.pt", "base_ckpt.cudw", "base_ckpt_meta.json"),
            ("Complex_base_ckpt.pt", "complex_base_ckpt.cudw", "complex_base_ckpt_meta.json"),
        ]
        for pt_name, cudw_name, meta_name in pairs:
            pt_path = args.weights_dir / pt_name
            if not pt_path.is_file():
                print(f"[pack_rfdiff1] Skipping missing {pt_path}")
                continue
            pack_rfdiff1_checkpoint(
                pt_path,
                args.weights_dir / cudw_name,
                args.weights_dir / meta_name,
                state_key=args.state_key,
            )
        return

    if args.ckpt is None or args.out is None:
        p.error("Provide --ckpt and --out, or pass --all")
    pack_rfdiff1_checkpoint(args.ckpt, args.out, args.meta, state_key=args.state_key)


if __name__ == "__main__":
    main()
