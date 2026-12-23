#!/usr/bin/env python3
"""Pack official Biohub ESMC and ESMFold2-Experimental safetensors into CUDW v1 slabs.

Supports single-file (`model.safetensors`) and sharded (`model.safetensors.index.json`)
HuggingFace checkpoints without requiring the `safetensors` Python package.

Writes CUDW v1 slabs with canonical `colabfold-cuda/grad/` tensor names and Haiku `(in, out)`
linear weight layout (pre-transposed once at pack time):
  - `weights/ef2inv/esmc_<tag>.cudw`   (ESMC-300M / 600M / 6B tower + lm_head)
  - `weights/ef2inv/ef2_<tag>.cudw`    (ESMFold2-Experimental inputs + shim + z_init + trunk + distogram)

Usage:
  python3 scripts/pack_ef2inv.py \\
      --esmc-dir tmp/ef2inv_ckpt/esmc_300m \\
      --ef2-dir tmp/ef2inv_ckpt/ef2_fast_300m \\
      --out-dir weights/ef2inv \\
      --esmc-name esmc_300m.cudw \\
      --ef2-name ef2_fast_300m.cudw
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path

import numpy as np

CUDW_MAGIC = b"CUDW"
CUDW_VERSION = 1
DTYPE_F32 = 0
DTYPE_BF16 = 1

_SAFETENSORS_DTYPES = {
    "F32": ("<f4", 4),
    "F16": ("<f2", 2),
    "BF16": ("<u2", 2),
    "F64": ("<f8", 8),
    "I32": ("<i4", 4),
    "I64": ("<i8", 8),
}


def _bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((u + rounding_bias) >> 16).astype(np.uint16)


class SafeTensorsReader:
    """Minimal zero-dependency reader for single or sharded `.safetensors` checkpoints."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._files: dict[str, tuple[Path, int, dict]] = {}
        self._key_to_file: dict[str, str] = {}

        idx_path = model_dir / "model.safetensors.index.json"
        single_path = model_dir / "model.safetensors"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text())
            shards = sorted(set(idx["weight_map"].values()))
            for shard in shards:
                self._register_file(model_dir / shard)
        elif single_path.is_file():
            self._register_file(single_path)
        else:
            st_files = sorted(model_dir.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
            for p in st_files:
                self._register_file(p)

    def _register_file(self, path: Path) -> None:
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        fname = path.name
        self._files[fname] = (path, data_base, hdr)
        for k in hdr:
            if k != "__metadata__":
                self._key_to_file[k] = fname

    def keys(self) -> list[str]:
        return sorted(self._key_to_file.keys())

    def has(self, key: str) -> bool:
        return key in self._key_to_file

    def shape(self, key: str) -> list[int]:
        fname = self._key_to_file[key]
        return list(self._files[fname][2][key]["shape"])

    def load_f32(self, key: str) -> np.ndarray:
        fname = self._key_to_file[key]
        path, data_base, hdr = self._files[fname]
        meta = hdr[key]
        dt_str = meta["dtype"]
        if dt_str not in _SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dt_str} for {key}")
        np_dt, _ = _SAFETENSORS_DTYPES[dt_str]
        off0, off1 = meta["data_offsets"]
        with open(path, "rb") as f:
            f.seek(data_base + off0)
            raw = f.read(off1 - off0)
        arr = np.frombuffer(raw, dtype=np_dt).reshape(meta["shape"])
        if dt_str == "BF16":
            return _bf16_to_f32(arr).copy()
        return np.ascontiguousarray(arr, dtype=np.float32)


def _align16(x: int) -> int:
    return (x + 15) & ~15


def write_cudw_v1(
    tensors: dict[str, tuple[np.ndarray, int]], out_path: Path
) -> tuple[int, int, int]:
    """Write CUDW v1 weight pack. Values are `(array, dtype_code)`."""
    entries: list[tuple[str, tuple[int, ...], int, int, int, bytes]] = []
    offset = 0
    total_params = 0
    for name in sorted(tensors.keys()):
        arr, dtype_code = tensors[name]
        shape = tuple(int(d) for d in arr.shape)
        total_params += int(arr.size)
        if dtype_code == DTYPE_BF16:
            raw = _f32_to_bf16_u16(arr).tobytes()
        elif dtype_code == DTYPE_F32:
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        else:
            raise ValueError(f"Unsupported CUDW dtype_code {dtype_code}")
        offset = _align16(offset)
        entries.append((name, shape, dtype_code, offset, len(raw), raw))
        offset += len(raw)
    slab_bytes = _align16(offset)

    header = bytearray()
    header += CUDW_MAGIC
    header += struct.pack("<III", CUDW_VERSION, len(entries), 0)
    for name, shape, dtype_code, off, nbytes, _ in entries:
        nb = name.encode("utf-8")
        header += struct.pack("<I", len(nb))
        header += nb
        header += struct.pack("<I", len(shape))
        if shape:
            header += struct.pack(f"<{len(shape)}q", *shape)
        header += struct.pack("<IQQ", dtype_code, off, nbytes)

    data_offset = _align16(len(header) + 8)
    header += struct.pack("<Q", data_offset)
    if len(header) < data_offset:
        header += b"\x00" * (data_offset - len(header))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        cur = 0
        for _, _, _, off, nbytes, raw in entries:
            if off > cur:
                f.write(b"\x00" * (off - cur))
                cur = off
            f.write(raw)
            cur += nbytes
        if slab_bytes > cur:
            f.write(b"\x00" * (slab_bytes - cur))
    os.replace(tmp_path, out_path)
    return len(entries), total_params, data_offset + slab_bytes


def pack_esmc(esmc_dir: Path, out_path: Path, store_bf16: bool = False) -> None:
    rdr = SafeTensorsReader(esmc_dir)
    wt_dtype = DTYPE_BF16 if store_bf16 else DTYPE_F32
    out: dict[str, tuple[np.ndarray, int]] = {}

    def put(name: str, arr: np.ndarray, allow_bf16: bool = True) -> None:
        dt = wt_dtype if (allow_bf16 and arr.ndim == 2) else DTYPE_F32
        out[name] = (np.ascontiguousarray(arr, dtype=np.float32), dt)

    # Detect HF ESMC layout (`esmc.layers.{l}.self_attn.{q,k,v,o}_proj`) vs native (`esmc.transformer.blocks.{l}...`)
    if rdr.has("esmc.embed_tokens.weight"):
        put("embed/weights", rdr.load_f32("esmc.embed_tokens.weight"), allow_bf16=False)
        n_layers = 0
        while rdr.has(f"esmc.layers.{n_layers}.self_attn.q_proj.weight"):
            n_layers += 1
        for l in range(n_layers):
            p = f"esmc.layers.{l}"
            b = f"blocks/{l}"
            put(f"{b}/attn_norm/scale", rdr.load_f32(f"{p}.input_layernorm.weight"), False)
            put(f"{b}/attn_norm/offset", rdr.load_f32(f"{p}.input_layernorm.bias"), False)
            wq = rdr.load_f32(f"{p}.self_attn.q_proj.weight")
            wk = rdr.load_f32(f"{p}.self_attn.k_proj.weight")
            wv = rdr.load_f32(f"{p}.self_attn.v_proj.weight")
            qkv = np.concatenate([wq, wk, wv], axis=0).T  # [C, 3*C]
            put(f"{b}/qkv/weights", qkv)
            put(f"{b}/q_norm/scale", rdr.load_f32(f"{p}.self_attn.q_norm.weight"), False)
            put(f"{b}/k_norm/scale", rdr.load_f32(f"{p}.self_attn.k_norm.weight"), False)
            put(f"{b}/attn_out/weights", rdr.load_f32(f"{p}.self_attn.o_proj.weight").T)
            put(f"{b}/ffn_norm/scale", rdr.load_f32(f"{p}.post_attention_layernorm.weight"), False)
            put(f"{b}/ffn_norm/offset", rdr.load_f32(f"{p}.post_attention_layernorm.bias"), False)
            wg = rdr.load_f32(f"{p}.mlp.gate_proj.weight")
            wu = rdr.load_f32(f"{p}.mlp.up_proj.weight")
            fc1 = np.concatenate([wg, wu], axis=0).T  # [C, 2*F]: silu(first) * second
            put(f"{b}/fc1/weights", fc1)
            put(f"{b}/fc2/weights", rdr.load_f32(f"{p}.mlp.down_proj.weight").T)
        put("final_norm/scale", rdr.load_f32("esmc.norm.weight"), False)
        if rdr.has("lm_head.dense.weight"):
            put("head/dense/weights", rdr.load_f32("lm_head.dense.weight").T, False)
            put("head/dense/bias", rdr.load_f32("lm_head.dense.bias"), False)
            put("head/norm/scale", rdr.load_f32("lm_head.layer_norm.weight"), False)
            put("head/norm/offset", rdr.load_f32("lm_head.layer_norm.bias"), False)
            put("head/out/weights", rdr.load_f32("lm_head.decoder.weight").T, False)
            put("head/out/bias", rdr.load_f32("lm_head.decoder.bias"), False)
    elif rdr.has("esmc.embed.weight"):
        # Biohub/transformers fork layout (`esmc.transformer.blocks.{l}...` + `lm_head.{0,2,3}`)
        put("embed/weights", rdr.load_f32("esmc.embed.weight"), allow_bf16=False)
        n_layers = 0
        while rdr.has(f"esmc.transformer.blocks.{n_layers}.attn.out_proj.weight"):
            n_layers += 1
        for l in range(n_layers):
            p = f"esmc.transformer.blocks.{l}"
            b = f"blocks/{l}"
            if rdr.has(f"{p}.attn.layernorm_qkv.layer_norm_weight"):
                put(f"{b}/attn_norm/scale", rdr.load_f32(f"{p}.attn.layernorm_qkv.layer_norm_weight"), False)
                put(f"{b}/attn_norm/offset", rdr.load_f32(f"{p}.attn.layernorm_qkv.layer_norm_bias"), False)
                put(f"{b}/qkv/weights", rdr.load_f32(f"{p}.attn.layernorm_qkv.weight").T)
            else:
                put(f"{b}/attn_norm/scale", rdr.load_f32(f"{p}.attn.layernorm_qkv.0.weight"), False)
                put(f"{b}/attn_norm/offset", rdr.load_f32(f"{p}.attn.layernorm_qkv.0.bias"), False)
                put(f"{b}/qkv/weights", rdr.load_f32(f"{p}.attn.layernorm_qkv.1.weight").T)
            put(f"{b}/q_norm/scale", rdr.load_f32(f"{p}.attn.q_ln.weight"), False)
            put(f"{b}/k_norm/scale", rdr.load_f32(f"{p}.attn.k_ln.weight"), False)
            put(f"{b}/attn_out/weights", rdr.load_f32(f"{p}.attn.out_proj.weight").T)
            if rdr.has(f"{p}.ffn.layer_norm_weight"):
                put(f"{b}/ffn_norm/scale", rdr.load_f32(f"{p}.ffn.layer_norm_weight"), False)
                put(f"{b}/ffn_norm/offset", rdr.load_f32(f"{p}.ffn.layer_norm_bias"), False)
                put(f"{b}/fc1/weights", rdr.load_f32(f"{p}.ffn.fc1_weight").T)
                put(f"{b}/fc2/weights", rdr.load_f32(f"{p}.ffn.fc2_weight").T)
            else:
                put(f"{b}/ffn_norm/scale", rdr.load_f32(f"{p}.ffn.0.weight"), False)
                put(f"{b}/ffn_norm/offset", rdr.load_f32(f"{p}.ffn.0.bias"), False)
                put(f"{b}/fc1/weights", rdr.load_f32(f"{p}.ffn.1.weight").T)
                put(f"{b}/fc2/weights", rdr.load_f32(f"{p}.ffn.3.weight").T)
        put("final_norm/scale", rdr.load_f32("esmc.transformer.norm.weight"), False)
        if rdr.has("lm_head.0.weight"):
            put("head/dense/weights", rdr.load_f32("lm_head.0.weight").T, False)
            put("head/dense/bias", rdr.load_f32("lm_head.0.bias"), False)
            put("head/norm/scale", rdr.load_f32("lm_head.2.weight"), False)
            put("head/norm/offset", rdr.load_f32("lm_head.2.bias"), False)
            put("head/out/weights", rdr.load_f32("lm_head.3.weight").T, False)
            put("head/out/bias", rdr.load_f32("lm_head.3.bias"), False)
    else:
        raise RuntimeError(f"Unrecognized ESMC checkpoint layout in {esmc_dir}")

    n_ten, n_par, n_bytes = write_cudw_v1(out, out_path)
    print(
        f"Packed ESMC ({n_layers}L, {'bf16-2d' if store_bf16 else 'f32'}): "
        f"{n_ten} tensors ({n_par:,} params) -> {out_path} ({n_bytes / (1024**2):.2f} MiB)"
    )


def pack_ef2(ef2_dir: Path, out_path: Path) -> None:
    rdr = SafeTensorsReader(ef2_dir)
    out: dict[str, tuple[np.ndarray, int]] = {}

    def put(name: str, arr: np.ndarray) -> None:
        out[name] = (np.ascontiguousarray(arr, dtype=np.float32), DTYPE_F32)

    # 1. LanguageModelShim
    put("lm/combine", rdr.load_f32("language_model.base_z_combine"))
    put("lm/norm/scale", rdr.load_f32("language_model.base_z_linear.0.weight"))
    put("lm/norm/offset", rdr.load_f32("language_model.base_z_linear.0.bias"))
    put("lm/projection/weights", rdr.load_f32("language_model.base_z_linear.1.weight").T)
    put("lm/downproject/weights", rdr.load_f32("language_model.base_z_mlp.0.downproject.weight").T)
    put("lm/downproject/bias", rdr.load_f32("language_model.base_z_mlp.0.downproject.bias"))
    put("lm/pair_mlp_1/weights", rdr.load_f32("language_model.base_z_mlp.0.output_mlp.0.weight").T)
    put("lm/pair_mlp_1/bias", rdr.load_f32("language_model.base_z_mlp.0.output_mlp.0.bias"))
    put("lm/pair_mlp_2/weights", rdr.load_f32("language_model.base_z_mlp.0.output_mlp.2.weight").T)
    put("lm/pair_mlp_2/bias", rdr.load_f32("language_model.base_z_mlp.0.output_mlp.2.bias"))
    put("lm/pair_norm/scale", rdr.load_f32("language_model.base_z_mlp.1.weight"))
    put("lm/pair_norm/offset", rdr.load_f32("language_model.base_z_mlp.1.bias"))

    # 2. InputsEmbedder (Atom Attention Encoder)
    ae = "inputs_embedder.atom_attention_encoder"
    put("atom/linear", rdr.load_f32(f"{ae}.atom_linear.weight").T)
    put("atom/norm/scale", rdr.load_f32(f"{ae}.atom_norm.weight"))
    put("atom/norm/offset", rdr.load_f32(f"{ae}.atom_norm.bias"))
    put("atom/toToken", rdr.load_f32(f"{ae}.atom_to_token_linear.weight").T)
    n_atom_blocks = 0
    while rdr.has(f"{ae}.atom_transformer.blocks.{n_atom_blocks}.attn.Wqkv.weight"):
        p = f"{ae}.atom_transformer.blocks.{n_atom_blocks}"
        b = f"atom/blocks/{n_atom_blocks}"
        put(f"{b}/adaln", rdr.load_f32(f"{p}.adaln_modulation.1.weight").T)
        put(f"{b}/qkv", rdr.load_f32(f"{p}.attn.Wqkv.weight").T)
        put(f"{b}/attnGate", rdr.load_f32(f"{p}.attn.gate_proj.weight").T)
        put(f"{b}/attnOut", rdr.load_f32(f"{p}.attn.out_proj.weight").T)
        put(f"{b}/ffnUp", rdr.load_f32(f"{p}.ffn.w_up.weight").T)
        put(f"{b}/ffnDown", rdr.load_f32(f"{p}.ffn.w_down.weight").T)
        n_atom_blocks += 1

    # 3. ZInit & Recycle
    put("featuriser/zInit1", rdr.load_f32("z_init_1.weight").T)
    put("featuriser/zInit2", rdr.load_f32("z_init_2.weight").T)
    put("featuriser/relPos", rdr.load_f32("rel_pos.embed.weight").T)
    put("featuriser/tokenBonds", rdr.load_f32("token_bonds.weight").reshape(-1))
    put("recycle/norm/scale", rdr.load_f32("pair_loop_proj.0.weight"))
    put("recycle/norm/offset", rdr.load_f32("pair_loop_proj.0.bias"))
    put("recycle/projection", rdr.load_f32("pair_loop_proj.1.weight").T)

    # 4. FoldingTrunk (24 or 48 PairUpdateBlocks)
    # Note: Biohub's proj_bundle is [4*C, C] split into signal[:2C] and gate[2C:], each BLOCKED [a(C) | b(C)].
    # We store projection [C, 2C] and gate [C, 2C] blocked and set TriMul::interleaved=false, triIn.swapAB=true.
    n_blocks = 0
    while rdr.has(f"folding_trunk.blocks.{n_blocks}.pair_transition.norm.weight"):
        p = f"folding_trunk.blocks.{n_blocks}"
        b = f"blocks/{n_blocks}"
        for src_sub, dst_sub in (
            ("tri_mul_out._engine", "triangleMultiplicationOutgoing"),
            ("tri_mul_in._engine", "triangleMultiplicationIncoming"),
        ):
            sp = f"{p}.{src_sub}"
            dp = f"{b}/{dst_sub}"
            put(f"{dp}/leftNormInputScale", rdr.load_f32(f"{sp}.norm_start.weight"))
            put(f"{dp}/leftNormInputOffset", rdr.load_f32(f"{sp}.norm_start.bias"))
            put(f"{dp}/centerNormScale", rdr.load_f32(f"{sp}.norm_mix.weight"))
            put(f"{dp}/centerNormOffset", rdr.load_f32(f"{sp}.norm_mix.bias"))
            bundle = rdr.load_f32(f"{sp}.proj_bundle.weight")  # [4*C, C]
            half = bundle.shape[0] // 2
            put(f"{dp}/projection", bundle[:half, :].T)
            put(f"{dp}/gate", bundle[half:, :].T)
            put(f"{dp}/outputProjection", rdr.load_f32(f"{sp}.proj_emit.weight").T)
            put(f"{dp}/gatingLinear", rdr.load_f32(f"{sp}.proj_gate.weight").T)

        put(f"{b}/pairTransition/inputLayerNormScale", rdr.load_f32(f"{p}.pair_transition.norm.weight"))
        put(f"{b}/pairTransition/inputLayerNormOffset", rdr.load_f32(f"{p}.pair_transition.norm.bias"))
        put(f"{b}/pairTransition/transition1", rdr.load_f32(f"{p}.pair_transition.ffn.w12.weight").T)
        put(f"{b}/pairTransition/transition2", rdr.load_f32(f"{p}.pair_transition.ffn.w3.weight").T)
        n_blocks += 1

    # 5. Distogram head
    put("distogram/weights", rdr.load_f32("distogram_head.weight").T)
    put("distogram/bias", rdr.load_f32("distogram_head.bias"))

    n_ten, n_par, n_bytes = write_cudw_v1(out, out_path)
    print(
        f"Packed ESMFold2-Experimental ({n_blocks}L trunk, {n_atom_blocks}L atom): "
        f"{n_ten} tensors ({n_par:,} params) -> {out_path} ({n_bytes / (1024**2):.2f} MiB)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Biohub ESMC + ESMFold2-Experimental checkpoints into CUDW v1")
    ap.add_argument("--esmc-dir", type=Path, default=None, help="Directory with ESMC safetensors")
    ap.add_argument("--ef2-dir", type=Path, default=None, help="Directory with ESMFold2-Experimental safetensors")
    ap.add_argument("--out-dir", type=Path, default=Path("weights/ef2inv"), help="Output directory")
    ap.add_argument("--esmc-name", default="esmc_300m.cudw", help="Output ESMC .cudw filename")
    ap.add_argument("--ef2-name", default="ef2_fast_300m.cudw", help="Output EF2 .cudw filename")
    ap.add_argument("--esmc-bf16", action="store_true", help="Store 2D ESMC linear weights in BF16 (recommended for ESMC-6B)")
    args = ap.parse_args()

    if args.esmc_dir is None and args.ef2_dir is None:
        ap.error("Provide at least one of --esmc-dir or --ef2-dir")
    if args.esmc_dir is not None:
        pack_esmc(args.esmc_dir, args.out_dir / args.esmc_name, store_bf16=args.esmc_bf16)
    if args.ef2_dir is not None:
        pack_ef2(args.ef2_dir, args.out_dir / args.ef2_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
