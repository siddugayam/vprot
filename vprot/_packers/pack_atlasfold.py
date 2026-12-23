#!/usr/bin/env python3
"""Pack AtlasLM-3B, AtlasFold Monomer, and AtlasFold-M Multimer checkpoints into CUDW v1."""

import argparse
import os
import struct
import sys
import numpy as np
import torch


DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_F16 = 2
DTYPE_I32 = 3
DTYPE_I64 = 4


def _tensor_to_bytes_and_dtype(t: torch.Tensor, keep_bf16: bool = False):
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        if keep_bf16:
            raw = t.view(torch.uint16).numpy().tobytes()
            return raw, DTYPE_BF16
        arr = t.float().numpy()
        return arr.tobytes(), DTYPE_F32
    elif t.dtype == torch.float32:
        arr = t.numpy()
        return arr.tobytes(), DTYPE_F32
    elif t.dtype == torch.float16:
        raw = t.view(torch.uint16).numpy().tobytes()
        return raw, DTYPE_F16
    elif t.dtype == torch.int32:
        return t.numpy().tobytes(), DTYPE_I32
    elif t.dtype == torch.int64:
        return t.numpy().tobytes(), DTYPE_I64
    else:
        arr = t.float().numpy()
        return arr.tobytes(), DTYPE_F32


def write_cudw(out_path: str, entries: list[tuple[str, list[int], int, bytes]]):
    """Write CUDW v1 file with 16-byte aligned tensor offsets."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    header_parts = [struct.pack("<4sIII", b"CUDW", 1, len(entries), 0)]
    offset = 0
    aligned_entries = []
    for name, shape, dtype_code, raw in entries:
        pad = (16 - (offset % 16)) % 16
        offset += pad
        name_b = name.encode("utf-8")
        meta = [struct.pack("<I", len(name_b)), name_b, struct.pack("<I", len(shape))]
        if shape:
            meta.append(struct.pack(f"<{len(shape)}q", *shape))
        meta.append(struct.pack("<IQQ", dtype_code, offset, len(raw)))
        header_parts.append(b"".join(meta))
        aligned_entries.append((pad, raw))
        offset += len(raw)

    # Reserve 8 bytes for data_offset, then pad to 16 bytes
    header_bytes_no_off = b"".join(header_parts)
    pre_data_size = len(header_bytes_no_off) + 8
    header_pad = (16 - (pre_data_size % 16)) % 16
    data_offset = pre_data_size + header_pad

    with open(out_path, "wb") as f:
        f.write(header_bytes_no_off)
        f.write(struct.pack("<Q", data_offset))
        if header_pad:
            f.write(b"\x00" * header_pad)
        for pad, raw in aligned_entries:
            if pad:
                f.write(b"\x00" * pad)
            f.write(raw)

    total_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"[pack_atlasfold] Wrote {out_path} ({len(entries)} tensors, {total_mb:.2f} MiB)")


def pack_atlaslm(src_pth: str, out_cudw: str):
    print(f"[pack_atlasfold] Loading AtlasLM-3B from {src_pth} ...")
    sd = torch.load(src_pth, map_location="cpu", weights_only=True)
    vocab_size, d_model = sd["embed.weight"].shape
    n_layers = sum(
        1 for k in sd.keys() if k.startswith("transformer.blocks.") and k.endswith(".attn.out_proj.weight")
    )
    d_head = 64
    n_heads = d_model // d_head
    ffn_dim = sd["transformer.blocks.0.ffn.3.weight"].shape[1]

    cfg = np.array(
        [d_model, n_layers, n_heads, d_head, ffn_dim, vocab_size, 1, 10000],
        dtype=np.int32,
    )
    entries = [("plm_config", [len(cfg)], DTYPE_I32, cfg.tobytes())]
    for k, v in sd.items():
        # Store AtlasLM-3B natively in BF16 (matches upstream checkpoint bit-for-bit!)
        raw, dtype_code = _tensor_to_bytes_and_dtype(v, keep_bf16=True)
        entries.append((k, list(v.shape), dtype_code, raw))

    write_cudw(out_cudw, entries)


def pack_atlasfold_model(src_pth: str, out_cudw: str, is_multimer: bool):
    tag = "AtlasFold-M (multimer)" if is_multimer else "AtlasFold (monomer)"
    print(f"[pack_atlasfold] Loading {tag} from {src_pth} ...")
    sd = torch.load(src_pth, map_location="cpu", weights_only=True)

    channel_s = int(sd["s_init.weight"].shape[0])
    channel_z = int(sd["z_rel_pos.weight"].shape[0])
    channel_lm = int(sd["lm_emb_to_s_lm.0.weight"].shape[0])

    lm_blocks = sum(
        1 for k in sd.keys() if k.startswith("lm_stack.blocks.") and k.endswith(".tri_mul_out.linear_out.weight")
    )
    main_blocks = sum(
        1 for k in sd.keys() if k.startswith("main_stack.blocks.") and k.endswith(".tri_mul_out.linear_out.weight")
    )
    main_single_blocks = sum(
        1 for k in sd.keys() if k.startswith("main_stack.blocks.") and k.endswith(".attention.linear_o.weight")
    )
    pair_only_blocks = main_blocks - main_single_blocks
    diff_blocks = sum(
        1
        for k in sd.keys()
        if k.startswith("diffusion_head.score_model.diffusion_transformer.blocks.")
        and k.endswith(".attention.linear_o.weight")
    )
    atom_blocks = sum(
        1
        for k in sd.keys()
        if k.startswith("diffusion_head.score_model.atom_encoder.stack.stack.blocks.")
        and k.endswith(".attention.linear_o.weight")
    )
    has_template = int("template_module.linear_template.weight" in sd)
    has_pde = int("confidence_head.pde_head.head.1.weight" in sd)
    if is_multimer:
        conf_blocks = sum(
            1
            for k in sd.keys()
            if k.startswith("confidence_head.stack.blocks.") and k.endswith(".tri_mul_out.linear_out.weight")
        )
    else:
        conf_blocks = sum(
            1
            for k in sd.keys()
            if k.startswith("confidence_head.single_stack.blocks.") and k.endswith(".tri_mul_out.linear_out.weight")
        )

    tmpl_blocks = (
        sum(
            1
            for k in sd.keys()
            if k.startswith("template_module.stack.blocks.") and k.endswith(".tri_mul_out.linear_out.weight")
        )
        if has_template
        else 0
    )

    cfg = np.array(
        [
            1 if is_multimer else 0,
            channel_s,
            channel_z,
            channel_lm,
            lm_blocks,
            main_blocks,
            pair_only_blocks,
            diff_blocks,
            atom_blocks,
            conf_blocks,
            has_template,
            has_pde,
            tmpl_blocks,
        ],
        dtype=np.int32,
    )
    print(
        f"[pack_atlasfold] Config: multimer={is_multimer}, c_s={channel_s}, c_z={channel_z}, "
        f"c_lm={channel_lm}, lm_blocks={lm_blocks}, main_blocks={main_blocks} "
        f"(pair_only={pair_only_blocks}), diff_blocks={diff_blocks}, atom_blocks={atom_blocks}, "
        f"conf_blocks={conf_blocks}, has_template={has_template} (tmpl_blocks={tmpl_blocks}), "
        f"has_pde={has_pde}"
    )

    entries = [("atlasfold_config", [len(cfg)], DTYPE_I32, cfg.tobytes())]
    for k, v in sd.items():
        raw, dtype_code = _tensor_to_bytes_and_dtype(v, keep_bf16=False)
        entries.append((k, list(v.shape), dtype_code, raw))

    write_cudw(out_cudw, entries)


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser(description="Pack AtlasFold & AtlasLM-3B checkpoints into CUDW v1.")
    ap.add_argument(
        "--downloads-dir",
        default=os.path.join(repo_root, "tmp", "atlasfold_downloads"),
        help="Directory containing atlaslm_3b_base.pth, atlasfold-260703.pth, atlasfold-m-260725.pth",
    )
    ap.add_argument(
        "--out-dir",
        default=os.path.join(repo_root, "weights", "atlasfold"),
        help="Output directory for .cudw packs",
    )
    ap.add_argument("--only", choices=["all", "lm", "monomer", "multimer"], default="all")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.only in ("all", "lm"):
        pack_atlaslm(
            os.path.join(args.downloads_dir, "atlaslm_3b_base.pth"),
            os.path.join(args.out_dir, "atlaslm_3b.cudw"),
        )
    if args.only in ("all", "monomer"):
        pack_atlasfold_model(
            os.path.join(args.downloads_dir, "atlasfold-260703.pth"),
            os.path.join(args.out_dir, "atlasfold_monomer.cudw"),
            is_multimer=False,
        )
    if args.only in ("all", "multimer"):
        pack_atlasfold_model(
            os.path.join(args.downloads_dir, "atlasfold-m-260725.pth"),
            os.path.join(args.out_dir, "atlasfold_multimer.cudw"),
            is_multimer=True,
        )


if __name__ == "__main__":
    main()
