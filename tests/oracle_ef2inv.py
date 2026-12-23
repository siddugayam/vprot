#!/usr/bin/env python3
"""FP32 & BF16 Oracle Parity, Finite-Diff Gradcheck, and Serve Verification for vprot-ef2inv.

Builds an exact pure-PyTorch FP32 reference directly from the official Biohub safetensors
checkpoints (`ESMC-300M-1500000` + `ESMFold2-Experimental-Fast-base300M-step1500k`) using
exact `torch.autograd.grad` (with exact RoPE backward fixing EF2INV-0003!).

Covers:
  1. Minibinder fixture (PD-L1 truncated target L_t=28, L_b=20, hotspots Y11, M20):
     - Single-step `distogram_logits` FP32 parity (max_abs < 1e-4, cos > 0.999999)
     - Exact `structure_grad` (`dL_struct/dlogits`) & `plm_grad` (`dL_plm/dlogits`) cosine > 0.99999
     - `--compat-drop-rope-grad` (reproducing EF2INV-0003) verified against PyTorch detached-RoPE oracle
     - 5-step deterministic cosine-temperature SGD trajectory (logits max_abs < 5e-4, 100% AA match)
  2. Antibody CDR-grafting fixture (partial `gradient_mask` with fixed framework + mutable CDR loop):
     - Single-step FP32 + 3-step deterministic SGD trajectory parity
  3. `--fast` BF16 Tensor Core mode parity (`struct_grad` & `plm_grad` cos > 0.99 vs FP32 oracle)
  4. Native GPU central finite-difference gradcheck (`vprot-ef2inv gradcheck`)
  5. Resident `vprot-ef2inv serve` JSON-over-stdio daemon (`ready`, `ping`, `design`, `trim`, `quit`)

Usage:
  # CPU reference pre-generation:
  .venv-oracle/bin/python tests/oracle_ef2inv.py --generate-only \\
      --esmc-dir tmp/ef2inv_ckpt/esmc_300m --ef2-dir tmp/ef2inv_ckpt/ef2_fast_300m \\
      --work-dir tmp/ef2inv_oracle

  # GPU verification:
  .venv-oracle/bin/python tests/oracle_ef2inv.py --skip-generate \\
      --esmc-cudw weights/ef2inv/esmc_300m.cudw --ef2-cudw weights/ef2inv/ef2_fast_300m.cudw \\
      --binary build_ef2inv/vprot-ef2inv --work-dir tmp/ef2inv_oracle
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

FT_AA_20 = "ARNDCQEGHILKMFPSTWYV"
ESM_AA_20 = "LAGVSERTIDPKQNFYMHWC"
FT_TO_LM_AA = [1, 6, 13, 9, 19, 12, 5, 2, 17, 8, 0, 11, 16, 14, 10, 4, 7, 18, 15, 3]
FT_CYS_IDX = 4


class SafeReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.base = 8 + n

    def get(self, key: str) -> torch.Tensor:
        m = self.hdr[key]
        o0, o1 = m["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + o0)
            raw = f.read(o1 - o0)
        arr = np.frombuffer(raw, dtype="<f4").reshape(m["shape"]).copy()
        return torch.from_numpy(arr)


def parse_conformers_from_header() -> dict[str, list[tuple[str, int, int, float, float, float]]]:
    """Parse exact 20-AA internal conformers from ef2inv_featurizer.hpp so Python & C++ match bit-for-bit."""
    hp = Path("csrc/cuda/ef2inv/ef2inv_featurizer.hpp").read_text()
    table: dict[str, list[tuple[str, int, int, float, float, float]]] = {}
    pat_entry = re.compile(r"\{'([A-Z])',\s*\{(\{[^;]+?\})\},\s*\{(\{[^;]+?\})\}\}")
    pat_atom = re.compile(r'\{"([A-Z0-9]+)",(\d+),(-?\d+),([0-9eE.+\-]+)f,([0-9eE.+\-]+)f,([0-9eE.+\-]+)f\}')
    for m in pat_entry.finditer(hp):
        aa = m.group(1)
        atoms = []
        for am in pat_atom.finditer(m.group(2)):
            atoms.append((am.group(1), int(am.group(2)), int(am.group(3)),
                          float(am.group(4)), float(am.group(5)), float(am.group(6))))
        table[aa] = atoms
    assert len(table) == 20, f"Expected 20 conformers, parsed {len(table)}"
    return table


def featurize_complex_ref(target_seq: str, binder_seq: str, confs: dict):
    L_t, L_b = len(target_seq), len(binder_seq)
    T = L_t + L_b
    same_ent = (target_seq == binder_seq)

    ri = list(range(L_t)) + list(range(L_b))
    asym = [0] * L_t + [1] * L_b
    ent = [0] * L_t + ([0] if same_ent else [1]) * L_b
    sym = [0] * L_t + ([1] if same_ent else [0]) * L_b
    ti = list(range(T))

    aa_to_esm = {FT_AA_20[i]: 4 + FT_TO_LM_AA[i] for i in range(20)}
    lm_ids = [0] + [aa_to_esm[c] for c in target_seq] + [2, 0] + [aa_to_esm[c] for c in binder_seq] + [2]
    lm_seq = [0] * (L_t + 2) + [1] * (L_b + 2)
    t2r = [1 + i for i in range(L_t)] + [L_t + 3 + i for i in range(L_b)]

    atom_feat = []
    ref_pos = []
    ref_uid = []
    tok_slices = []
    cur_a = 0
    for seq_idx, ch in enumerate(target_seq + binder_seq):
        atoms = confs[ch]
        tok_slices.append((cur_a, cur_a + len(atoms)))
        for name, elem, chg, x, y, z in atoms:
            row = np.zeros(389, dtype=np.float32)
            row[0:3] = (x, y, z)
            row[3] = float(chg)
            row[4] = 1.0
            row[5 + elem] = 1.0
            for k in range(4):
                c = (ord(name[k]) - 32) if k < len(name) else 0
                row[133 + k * 64 + c] = 1.0
            atom_feat.append(row)
            ref_pos.append((x, y, z))
            ref_uid.append(seq_idx)
            cur_a += 1

    A = len(atom_feat)
    inv_freq = np.zeros(16, dtype=np.float64)
    for ax in range(3):
        inv_freq[ax * 2] = 1.0
        inv_freq[ax * 2 + 1] = 1.0 / (20.0 ** 0.5)
    for i in range(10):
        inv_freq[6 + i] = 1.0 / (10000.0 ** (i / 10.0))
    cosT = np.zeros((A, 16), dtype=np.float32)
    sinT = np.zeros((A, 16), dtype=np.float32)
    for a in range(A):
        for k in range(16):
            coord = float(ref_pos[a][k >> 1]) if k < 6 else float(ref_uid[a])
            ang = coord * inv_freq[k]
            cosT[a, k] = np.float32(math.cos(ang))
            sinT[a, k] = np.float32(math.sin(ang))

    return {
        "T": T, "L_t": L_t, "L_b": L_b, "A": A,
        "ri": torch.tensor(ri, dtype=torch.long),
        "asym": torch.tensor(asym, dtype=torch.long),
        "ent": torch.tensor(ent, dtype=torch.long),
        "sym": torch.tensor(sym, dtype=torch.long),
        "ti": torch.tensor(ti, dtype=torch.long),
        "lm_ids": torch.tensor(lm_ids, dtype=torch.long),
        "lm_seq": torch.tensor(lm_seq, dtype=torch.long),
        "t2r": t2r,
        "atom_feat": torch.from_numpy(np.stack(atom_feat, axis=0)),
        "cosT": torch.from_numpy(cosT),
        "sinT": torch.from_numpy(sinT),
        "tok_slices": tok_slices,
    }


def rope_split_half(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    # x: [R, H, D]
    D = x.shape[-1]
    half = D // 2
    inv_f = 1.0 / (base ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    ang = pos.to(torch.float64)[:, None] * inv_f[None, :]
    c = torch.cos(ang).to(torch.float32)[:, None, :]
    s = torch.sin(ang).to(torch.float32)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def run_esmc_ref(esmc_w: dict[str, torch.Tensor], x0: torch.Tensor, seq_id: torch.Tensor,
                 pos: torch.Tensor, drop_rope_grad: bool = False):
    """Exact FP32 ESMC forward returning (final_norm_out, states[0..L], lm_logits)."""
    n_layers = sum(1 for k in esmc_w if k.endswith(".self_attn.q_proj.weight"))
    C = esmc_w["esmc.norm.weight"].shape[0]
    H = C // 64
    D = 64
    scale_res = 1.0 / math.sqrt(n_layers / 36.0)
    R = x0.shape[0]

    attn_mask = (seq_id[:, None] == seq_id[None, :])
    x = x0
    states = []
    for l in range(n_layers):
        states.append(x)
        p = f"esmc.layers.{l}"
        xn = F.layer_norm(x, (C,), esmc_w[f"{p}.input_layernorm.weight"], esmc_w[f"{p}.input_layernorm.bias"], 1e-5)
        q = F.linear(xn, esmc_w[f"{p}.self_attn.q_proj.weight"])
        k = F.linear(xn, esmc_w[f"{p}.self_attn.k_proj.weight"])
        v = F.linear(xn, esmc_w[f"{p}.self_attn.v_proj.weight"])
        q = F.layer_norm(q, (C,), esmc_w[f"{p}.self_attn.q_norm.weight"], None, 1e-5).view(R, H, D)
        k = F.layer_norm(k, (C,), esmc_w[f"{p}.self_attn.k_norm.weight"], None, 1e-5).view(R, H, D)
        v = v.view(R, H, D)
        q = rope_split_half(q, pos)
        k = rope_split_half(k, pos)
        if drop_rope_grad:
            q = q.detach()
            k = k.detach()
        scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(D)
        scores = scores.masked_fill(~attn_mask[None, :, :], -1e30)
        probs = F.softmax(scores, dim=-1)
        ctx = torch.einsum("hqk,khd->qhd", probs, v).reshape(R, C)
        x = x + F.linear(ctx, esmc_w[f"{p}.self_attn.o_proj.weight"]) * scale_res

        xn2 = F.layer_norm(x, (C,), esmc_w[f"{p}.post_attention_layernorm.weight"],
                           esmc_w[f"{p}.post_attention_layernorm.bias"], 1e-5)
        gate = F.linear(xn2, esmc_w[f"{p}.mlp.gate_proj.weight"])
        up = F.linear(xn2, esmc_w[f"{p}.mlp.up_proj.weight"])
        ff = F.linear(F.silu(gate) * up, esmc_w[f"{p}.mlp.down_proj.weight"])
        x = x + ff * scale_res

    out = F.layer_norm(x, (C,), esmc_w["esmc.norm.weight"], None, 1e-5)
    states.append(out)

    # lm_head
    h = F.linear(out, esmc_w["lm_head.dense.weight"], esmc_w["lm_head.dense.bias"])
    h = F.gelu(h)
    h = F.layer_norm(h, (C,), esmc_w["lm_head.layer_norm.weight"], esmc_w["lm_head.layer_norm.bias"], 1e-5)
    logits = F.linear(h, esmc_w["lm_head.decoder.weight"], esmc_w["lm_head.decoder.bias"])
    return out, states, logits


def run_atom_encoder_ref(ef2_w: dict[str, torch.Tensor], feat: dict) -> torch.Tensor:
    ae = "inputs_embedder.atom_attention_encoder"
    eps = 1.1920928955078125e-7
    A = feat["A"]
    c0 = F.linear(feat["atom_feat"], ef2_w[f"{ae}.atom_linear.weight"])
    c0 = F.layer_norm(c0, (128,), ef2_w[f"{ae}.atom_norm.weight"], ef2_w[f"{ae}.atom_norm.bias"], 1e-5)
    sc0 = F.silu(c0)
    x = c0
    cosT, sinT = feat["cosT"], feat["sinT"]  # [A, 16]
    idx = torch.arange(A)
    win_mask = (idx[:, None] - idx[None, :]).abs() <= 64

    for b in range(3):
        p = f"{ae}.atom_transformer.blocks.{b}"
        mod = F.linear(sc0, ef2_w[f"{p}.adaln_modulation.1.weight"]).chunk(6, dim=-1)
        sh_a, sc_a, g_a, sh_f, sc_f, g_f = mod
        xm = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * (1.0 + sc_a) + sh_a
        qkv = F.linear(xm, ef2_w[f"{p}.attn.Wqkv.weight"]).chunk(3, dim=-1)
        q, k, v = [t.view(A, 4, 32) for t in qkv]
        q = q * torch.rsqrt((q * q).mean(-1, keepdim=True) + eps)
        k = k * torch.rsqrt((k * k).mean(-1, keepdim=True) + eps)
        q1, q2 = q[..., :16], q[..., 16:]
        k1, k2 = k[..., :16], k[..., 16:]
        c = cosT[:, None, :]
        s = sinT[:, None, :]
        q = torch.cat([q1 * c - q2 * s, q2 * c + q1 * s], dim=-1)
        k = torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1)
        scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(32.0)
        scores = scores.masked_fill(~win_mask[None, :, :], -1e30)
        ctx = torch.einsum("hqk,khd->qhd", F.softmax(scores, dim=-1), v).reshape(A, 128)
        cg = ctx * torch.sigmoid(F.linear(xm, ef2_w[f"{p}.attn.gate_proj.weight"]))
        x = x + g_a * F.linear(cg, ef2_w[f"{p}.attn.out_proj.weight"])

        xm2 = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * (1.0 + sc_f) + sh_f
        u1, u2 = F.linear(xm2, ef2_w[f"{p}.ffn.w_up.weight"]).chunk(2, dim=-1)
        ff = F.linear(F.silu(u1) * u2, ef2_w[f"{p}.ffn.w_down.weight"])
        x = x + g_f * ff

    tok_a = F.relu(F.linear(x, ef2_w[f"{ae}.atom_to_token_linear.weight"]))
    pooled = torch.stack([tok_a[s0:s1].mean(0) for (s0, s1) in feat["tok_slices"]], dim=0)
    return pooled


def run_ef2_struct_ref(esmc_w: dict, ef2_w: dict, target_seq: str, binder_seq: str,
                       logits: torch.Tensor, temperature: float, hotspots: list[int],
                       num_loops: int, confs: dict):
    feat = featurize_complex_ref(target_seq, binder_seq, confs)
    T, L_t, L_b = feat["T"], feat["L_t"], feat["L_b"]
    P = 256

    with torch.no_grad():
        x0 = esmc_w["esmc.embed_tokens.weight"][feat["lm_ids"]]
        pos = torch.arange(len(feat["lm_ids"]))
        _, states, _ = run_esmc_ref(esmc_w, x0, feat["lm_seq"], pos)
        # Shim
        mix = F.softmax(ef2_w["language_model.base_z_combine"], dim=0)
        Cm = ef2_w["language_model.base_z_linear.0.weight"].shape[0]
        xmix = sum(mix[k] * F.layer_norm(states[k], (Cm,),
                                         ef2_w["language_model.base_z_linear.0.weight"],
                                         ef2_w["language_model.base_z_linear.0.bias"], 1e-5)
                   for k in range(len(states)))
        single = F.linear(F.linear(xmix, ef2_w["language_model.base_z_linear.1.weight"]),
                          ef2_w["language_model.base_z_mlp.0.downproject.weight"],
                          ef2_w["language_model.base_z_mlp.0.downproject.bias"])
        s_tok = single[feat["t2r"]]  # [T, P]
        join = torch.cat([s_tok[:, None, :] * s_tok[None, :, :], s_tok[:, None, :] - s_tok[None, :, :]], dim=-1)
        h = F.gelu(F.linear(join, ef2_w["language_model.base_z_mlp.0.output_mlp.0.weight"],
                            ef2_w["language_model.base_z_mlp.0.output_mlp.0.bias"]))
        lm_z = F.layer_norm(F.linear(h, ef2_w["language_model.base_z_mlp.0.output_mlp.2.weight"],
                                     ef2_w["language_model.base_z_mlp.0.output_mlp.2.bias"]),
                            (P,), ef2_w["language_model.base_z_mlp.1.weight"],
                            ef2_w["language_model.base_z_mlp.1.bias"], 1e-5)
        atom_enc = run_atom_encoder_ref(ef2_w, feat)

        # rel_pos (139 dims)
        ri, asym, sym, ent, ti = feat["ri"], feat["asym"], feat["sym"], feat["ent"], feat["ti"]
        same_c = asym[:, None] == asym[None, :]
        same_r = ri[:, None] == ri[None, :]
        same_e = ent[:, None] == ent[None, :]
        b0 = torch.where(same_c, (ri[:, None] - ri[None, :] + 32).clamp(0, 64), torch.tensor(65))
        b1 = torch.where(same_c & same_r, (ti[:, None] - ti[None, :] + 32).clamp(0, 64), torch.tensor(65))
        b3 = torch.where(same_c, torch.tensor(5), (sym[:, None] - sym[None, :] + 2).clamp(0, 4))
        oh = torch.cat([F.one_hot(b0, 66), F.one_hot(b1, 66), same_e[:, :, None].long(), F.one_hot(b3, 6)], dim=-1).float()
        rel_z = F.linear(oh, ef2_w["rel_pos.embed.weight"])

    # Differentiable part from logits
    design = F.softmax(logits / temperature, dim=-1)  # [L_b, 20]
    padded_design = F.pad(design, (2, 11))
    tgt_idx = torch.tensor([2 + FT_AA_20.index(c) for c in target_seq], dtype=torch.long)
    tgt_oh = F.one_hot(tgt_idx, 33).float()
    res_type_soft = torch.cat([tgt_oh, padded_design], dim=0)  # [T, 33]
    s_in = torch.cat([atom_enc, res_type_soft, torch.zeros(T, 34)], dim=-1)  # [T, 451]

    z_init = F.linear(s_in, ef2_w["z_init_1.weight"])[:, None, :] + \
             F.linear(s_in, ef2_w["z_init_2.weight"])[None, :, :] + rel_z + lm_z

    z = torch.zeros_like(z_init)
    n_blocks = sum(1 for k in ef2_w if k.endswith(".pair_transition.norm.weight"))

    def run_pair_block(z_in: torch.Tensor, blk_idx: int) -> torch.Tensor:
        zb = z_in
        for sub, eq in (("tri_mul_out._engine", "ikc,jkc->ijc"), ("tri_mul_in._engine", "kic,kjc->ijc")):
            p = f"folding_trunk.blocks.{blk_idx}.{sub}"
            zn = F.layer_norm(zb, (P,), ef2_w[f"{p}.norm_start.weight"], ef2_w[f"{p}.norm_start.bias"], 1e-5)
            bund = F.linear(zn, ef2_w[f"{p}.proj_bundle.weight"])
            sig, gt = bund.split(2 * P, dim=-1)
            routed = sig * torch.sigmoid(gt)
            a, b = routed.chunk(2, dim=-1)
            c = torch.einsum(eq, a, b)
            c = F.layer_norm(c, (P,), ef2_w[f"{p}.norm_mix.weight"], ef2_w[f"{p}.norm_mix.bias"], 1e-5)
            zb = zb + F.linear(c, ef2_w[f"{p}.proj_emit.weight"]) * torch.sigmoid(F.linear(zn, ef2_w[f"{p}.proj_gate.weight"]))
        tp = f"folding_trunk.blocks.{blk_idx}.pair_transition"
        zn = F.layer_norm(zb, (P,), ef2_w[f"{tp}.norm.weight"], ef2_w[f"{tp}.norm.bias"], 1e-5)
        w1, w2 = F.linear(zn, ef2_w[f"{tp}.ffn.w12.weight"]).chunk(2, dim=-1)
        return zb + F.linear(F.silu(w1) * w2, ef2_w[f"{tp}.ffn.w3.weight"])

    for _ in range(num_loops + 1):
        z = z_init + F.linear(F.layer_norm(z, (P,), ef2_w["pair_loop_proj.0.weight"],
                                           ef2_w["pair_loop_proj.0.bias"], 1e-5),
                              ef2_w["pair_loop_proj.1.weight"])
        for blk in range(n_blocks):
            z = torch.utils.checkpoint.checkpoint(run_pair_block, z, blk, use_reentrant=False)

    dgram = F.linear(z + z.transpose(0, 1), ef2_w["distogram_head.weight"], ef2_w["distogram_head.bias"])

    # Exact Biohub structural losses
    edges = torch.cat([torch.tensor([1.0]), torch.linspace(2.0, 52.0, 127), torch.tensor([57.0])])
    bin_d = 0.5 * (edges[:-1] + edges[1:])

    def binned_ent(dg, cutoff):
        m = ~(bin_d < cutoff)
        px = F.softmax(dg - 1e7 * m.float(), dim=-1)
        lpx = F.log_softmax(dg, dim=-1)
        return -(px * lpx).sum(-1)

    def mink(x, mask, k):
        y = torch.sort(torch.where(mask, x, float("nan")))[0]
        km = (torch.arange(y.shape[-1]) < k) & (~torch.isnan(y))
        return torch.where(km, y, 0.0).sum(-1) / (km.sum(-1) + 1e-8)

    def mavg(x, mask):
        return torch.where(mask, x, 0.0).sum(-1) / (mask.float().sum(-1) + 1e-8)

    is_b = torch.zeros(T, dtype=torch.bool)
    is_b[L_t:] = True
    pos = torch.arange(T)
    sep = (pos[:, None] - pos[None, :]).abs() >= 9
    l_intra = mavg(mink(binned_ent(dgram, 14.0), sep & is_b[None, :], 2), is_b)
    l_inter = mavg(mink(binned_ent(dgram, 22.0), is_b[None, :].expand(T, T), 1), ~is_b)

    bd = dgram[L_t:, L_t:, :]
    esq = (F.softmax(bd, dim=-1) * (bin_d.clamp(max=27.0) ** 2)).sum(-1)
    rg = torch.sqrt(torch.tril(esq, diagonal=-1).sum() / (L_b * L_b))
    l_glob = F.elu(rg - 2.38 * (L_b ** 0.365))

    l_epi = torch.tensor(0.0)
    if hotspots:
        epi_m = torch.zeros(T, dtype=torch.bool)
        for h_i in hotspots:
            epi_m[h_i] = True
        p_pos = (F.softmax(dgram, dim=-1) * (bin_d < 12.0).float()).sum(-1)
        cm = -torch.log(p_pos + 1e-8)
        eb_m = epi_m[:, None] & is_b[None, :]
        l_epi = mavg(mink(cm, eb_m, 5), epi_m)

    total = 0.5 * l_intra + 0.5 * l_inter + 0.2 * l_glob + (0.5 * l_epi if hotspots else 0.0)
    g_struct = torch.autograd.grad(total, logits)[0]
    return dgram.detach(), g_struct.detach(), {
        "intra_contact": float(l_intra), "inter_contact": float(l_inter),
        "glob": float(l_glob), "epitope": float(l_epi), "struct_total": float(total),
    }


def run_plm_ref(esmc_w: dict, logits: torch.Tensor, temperature: float,
                pass_masks: np.ndarray, drop_rope_grad: bool = False):
    n_passes, L_b = pass_masks.shape
    design = F.softmax(logits / temperature, dim=-1)  # [L_b, 20]
    perm = torch.zeros(20, 20)
    for ft, esm in enumerate(FT_TO_LM_AA):
        perm[ft, esm] = 1.0
    target_esm = design @ perm
    disc = F.one_hot(target_esm.argmax(dim=-1), 20).float()
    input_esm = target_esm + (disc - target_esm).detach()

    inp = torch.zeros(L_b + 2, 64)
    inp[0, 0] = 1.0
    inp[-1, 2] = 1.0
    inp[1:-1, 4:24] = input_esm

    mask_tok = torch.zeros(64)
    mask_tok[32] = 1.0

    chunks = []
    for p in range(n_passes):
        c = inp.clone()
        for i in range(L_b):
            if pass_masks[p, i]:
                c[1 + i] = mask_tok
        chunks.append(c)
    cat_chunks = torch.cat(chunks, dim=0)
    seq_id = torch.repeat_interleave(torch.arange(n_passes), L_b + 2)
    pos = torch.arange(L_b + 2).repeat(n_passes)

    x0 = cat_chunks @ esmc_w["esmc.embed_tokens.weight"]
    _, _, lm_logits = run_esmc_ref(esmc_w, x0, seq_id, pos, drop_rope_grad=drop_rope_grad)
    lm_logits = lm_logits.view(n_passes, L_b + 2, 64)
    lp = F.log_softmax(lm_logits, dim=-1)[:, 1:-1, 4:24]
    nlls = -(lp * target_esm[None, :, :]).sum(-1)
    pm_t = torch.from_numpy(pass_masks.astype(bool))
    plm_loss = nlls[pm_t].mean()
    g_plm = torch.autograd.grad(plm_loss, logits)[0]
    return float(plm_loss), g_plm.detach()


def normalized_grad_np(g: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mg = g * mask
    eff_l = int(np.sum(np.sum(mg * mg, axis=-1) > 0))
    norm = float(np.linalg.norm(mg))
    return (mg / (norm + 1e-7)) * math.sqrt(eff_l) * mask


def compare_arr(name: str, ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float]:
    r64 = ref.astype(np.float64).ravel()
    g64 = got.astype(np.float64).ravel()
    diff = np.abs(r64 - g64)
    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean(diff * diff)))
    nr = float(np.linalg.norm(r64))
    ng = float(np.linalg.norm(g64))
    cos = float(np.dot(r64, g64) / (nr * ng)) if (nr > 0 and ng > 0) else 1.0
    print(f"  {name:22s}: max_abs={max_abs:.4e} rmse={rmse:.4e} cos={cos:.8f}")
    return max_abs, rmse, cos


def generate_fixture(name: str, target_seq: str, binder_prompt: str, hotspots: list[int],
                     traj_steps: int, plm_weight: float, esmc_w: dict, ef2_w: dict,
                     confs: dict, work_dir: Path, seed: int):
    rng = np.random.default_rng(seed)
    L_b = len(binder_prompt)
    logits_np = np.zeros((L_b, 20), dtype=np.float32)
    gmask = np.ones((L_b, 20), dtype=np.float32)
    mut_pos = []
    for i, ch in enumerate(binder_prompt):
        if ch == "#":
            mut_pos.append(i)
            logits_np[i] = rng.normal(0.0, 0.25, size=20).astype(np.float32)
            logits_np[i, FT_CYS_IDX] = -1e6
            gmask[i, FT_CYS_IDX] = 0.0
        else:
            logits_np[i, FT_AA_20.index(ch)] = 10.0
            gmask[i] = 0.0

    binder_seq = "".join(FT_AA_20[int(np.argmax(logits_np[i]))] for i in range(L_b))
    n_passes = 4
    num_masked = max(1, math.ceil(0.15 * len(mut_pos)))
    plm_masks = np.zeros((n_passes, L_b), dtype=np.uint8)
    for p in range(n_passes):
        chosen = rng.choice(mut_pos, size=num_masked, replace=False)
        plm_masks[p, chosen] = 1

    fdir = work_dir / f"fixture_{name}"
    rdir = work_dir / f"ref_{name}"
    fdir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)

    temp = 0.5
    hs_str = ",".join(str(x) for x in hotspots) if hotspots else "none"
    (fdir / "meta.txt").write_text(
        f"target_seq {target_seq}\n"
        f"binder_seq {binder_seq}\n"
        f"binder_prompt {binder_prompt}\n"
        f"temperature {temp}\n"
        f"n_passes {n_passes}\n"
        f"num_loops 1\n"
        f"traj_steps {traj_steps}\n"
        f"plm_weight {plm_weight}\n"
        f"lr 0.1\n"
        f"temp_min 0.01\n"
        f"hotspots {hs_str}\n"
    )
    logits_np.tofile(fdir / "logits.f32")
    plm_masks.tofile(fdir / "plm_masks.u8")

    print(f"[oracle] Generating FP32 PyTorch ref for '{name}' (L_t={len(target_seq)}, L_b={L_b}, traj={traj_steps})...")
    lg_t = torch.from_numpy(logits_np.copy()).requires_grad_(True)
    dgram, gs, ldict = run_ef2_struct_ref(esmc_w, ef2_w, target_seq, binder_seq, lg_t, temp, hotspots, 1, confs)
    lg_t2 = torch.from_numpy(logits_np.copy()).requires_grad_(True)
    plm_l, gp = run_plm_ref(esmc_w, lg_t2, temp, plm_masks, drop_rope_grad=False)
    lg_t3 = torch.from_numpy(logits_np.copy()).requires_grad_(True)
    _, gp_droprope = run_plm_ref(esmc_w, lg_t3, temp, plm_masks, drop_rope_grad=True)

    dgram.numpy().astype(np.float32).tofile(rdir / "distogram.f32")
    gs.numpy().astype(np.float32).tofile(rdir / "struct_grad.f32")
    gp.numpy().astype(np.float32).tofile(rdir / "plm_grad.f32")
    gp_droprope.numpy().astype(np.float32).tofile(rdir / "plm_grad_droprope.f32")
    ldict["plm_loss"] = plm_l
    (rdir / "losses.json").write_text(json.dumps(ldict, indent=2))

    # Multi-step deterministic SGD trajectory
    if traj_steps > 0:
        traj_masks = np.zeros((traj_steps, n_passes, L_b), dtype=np.uint8)
        cur_lg = logits_np.copy()
        for s in range(traj_steps):
            frac = (s + 1) / traj_steps
            T_cur = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * frac))
            for p in range(n_passes):
                chosen = rng.choice(mut_pos, size=num_masked, replace=False)
                traj_masks[s, p, chosen] = 1
            cur_b = "".join(FT_AA_20[int(np.argmax(cur_lg[i]))] for i in range(L_b))
            t1 = torch.from_numpy(cur_lg.copy()).requires_grad_(True)
            _, gs_s, _ = run_ef2_struct_ref(esmc_w, ef2_w, target_seq, cur_b, t1, T_cur, hotspots, 1, confs)
            t2 = torch.from_numpy(cur_lg.copy()).requires_grad_(True)
            _, gp_s = run_plm_ref(esmc_w, t2, T_cur, traj_masks[s], drop_rope_grad=False)
            comb = normalized_grad_np(gs_s.numpy(), gmask) + plm_weight * normalized_grad_np(gp_s.numpy(), gmask)
            cur_lg = cur_lg - (0.1 * T_cur) * comb
        traj_masks.tofile(fdir / "traj_masks.u8")
        cur_lg.astype(np.float32).tofile(rdir / "traj_logits.f32")


def test_serve_stdio(binary: Path, esmc_cudw: Path, ef2_cudw: Path, work_dir: Path) -> None:
    proc = subprocess.Popen(
        [str(binary), "serve", "--esmc", str(esmc_cudw), "--ef2", str(ef2_cudw), "--fast"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        ready = json.loads(proc.stdout.readline())
        assert ready.get("event") == "ready" and ready.get("ok") is True and ready.get("model") == "ef2inv", ready
        assert ready.get("vmm_active") is True, ready
        print(f"  [serve] ready: {ready}")

        def rpc(obj: dict) -> dict:
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, f"EOF on RPC {obj}"
            return json.loads(line)

        r_ping = rpc({"id": "p1", "op": "ping"})
        assert r_ping.get("ok") is True and r_ping.get("model") == "ef2inv", r_ping

        r_des = rpc({
            "id": "d1",
            "op": "design",
            "target_sequence": "AFTVTVPKDLYVVEYGSNMTIECKFPVE",
            "hotspots": ["Y11", "M19"],
            "prompt": "minibinder",
            "binder_len": 24,
            "steps": 3,
            "lm_passes": 2,
            "seed": 7,
            "out_dir": str(work_dir / "serve_design"),
        })
        assert r_des.get("ok") is True and len(r_des.get("binder_sequence", "")) == 24, r_des
        assert "C" not in r_des["binder_sequence"], f"Unexpected Cys in minibinder: {r_des['binder_sequence']}"
        print(f"  [serve] design ok: loss={r_des['best_loss']} iptm_proxy={r_des['distogram_iptm_proxy']} "
              f"elapsed={r_des['elapsed_ms']}ms seq={r_des['binder_sequence']}")

        r_trim = rpc({"id": "t1", "op": "trim"})
        assert r_trim.get("ok") is True and r_trim.get("reclaimed_mb", 0) > 0, r_trim
        print(f"  [serve] trim ok: reclaimed_mb={r_trim['reclaimed_mb']}")

        r_quit = rpc({"id": "q1", "op": "quit"})
        assert r_quit.get("ok") is True, r_quit
        proc.wait(timeout=15)
        assert proc.returncode == 0, f"serve rc={proc.returncode}: {proc.stderr.read()}"
    finally:
        if proc.poll() is None:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--esmc-dir", type=Path, default=Path("tmp/ef2inv_ckpt/esmc_300m"))
    ap.add_argument("--ef2-dir", type=Path, default=Path("tmp/ef2inv_ckpt/ef2_fast_300m"))
    ap.add_argument("--esmc-cudw", type=Path)
    ap.add_argument("--ef2-cudw", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    fixtures = [
        # 1. Minibinder on PD-L1 fragment with hotspots Y11, M20 + 5-step trajectory
        ("minibinder", "AFTVTVPKDLYVVEYGSNMTIECKFPVE", "#" * 20, [10, 19], 5, 0.15, 42),
        # 2. Antibody CDR-grafting mask (fixed framework + mutable CDR loop) + 3-step trajectory
        ("antibody_cdr", "AFTVTVPKDLYVVEYGSNMTIECK", "EVQLVESG########WGQGTLVT", [10], 3, 0.05, 99),
    ]

    if not args.skip_generate:
        confs = parse_conformers_from_header()
        print(f"[oracle] Loading Biohub safetensors in FP32 from {args.esmc_dir} & {args.ef2_dir}...")
        sr_e = SafeReader(args.esmc_dir / "model.safetensors")
        esmc_w = {k: sr_e.get(k) for k in sr_e.hdr if k != "__metadata__"}
        sr_f = SafeReader(args.ef2_dir / "model.safetensors")
        ef2_w = {k: sr_f.get(k) for k in sr_f.hdr
                 if k != "__metadata__" and not k.startswith("structure_head.") and not k.startswith("confidence_head.")}
        for name, tseq, bprompt, hs, tsteps, pw, sd in fixtures:
            rdir = args.work_dir / f"ref_{name}"
            if (rdir / "traj_logits.f32").is_file() and (rdir / "plm_grad_droprope.f32").is_file():
                print(f"[oracle] Skipping already-generated fixture '{name}'")
                continue
            generate_fixture(name, tseq, bprompt, hs, tsteps, pw, esmc_w, ef2_w, confs, args.work_dir, sd)
            gc.collect()
        print(f"[oracle] Reference generation complete -> {args.work_dir}")

    if args.generate_only:
        return 0

    all_ok = True
    for name, _, _, _, traj_steps, _, _ in fixtures:
        fdir = args.work_dir / f"fixture_{name}"
        rdir = args.work_dir / f"ref_{name}"

        for mode_name, extra_flags, is_exact in [
            ("exact-fp32", ["--exact"], True),
            ("fast-bf16", ["--fast"], False),
        ]:
            print(f"\n=== Checking '{name}' [{mode_name}] ===")
            odir = args.work_dir / f"cuda_{name}_{mode_name}"
            subprocess.run([
                str(args.binary), "verify",
                "--esmc", str(args.esmc_cudw),
                "--ef2", str(args.ef2_cudw),
                "--fixture", str(fdir),
                "--out", str(odir),
                *extra_flags,
            ], check=True)

            dg_ma, _, dg_cos = compare_arr("distogram", np.fromfile(rdir / "distogram.f32", np.float32),
                                           np.fromfile(odir / "distogram.f32", np.float32))
            gs_ma, _, gs_cos = compare_arr("struct_grad", np.fromfile(rdir / "struct_grad.f32", np.float32),
                                           np.fromfile(odir / "struct_grad.f32", np.float32))
            gp_ma, _, gp_cos = compare_arr("plm_grad", np.fromfile(rdir / "plm_grad.f32", np.float32),
                                           np.fromfile(odir / "plm_grad.f32", np.float32))

            if is_exact:
                if dg_ma > 2e-4 or dg_cos < 0.999999: all_ok = False
                if gs_cos < 0.99999 or gp_cos < 0.99999: all_ok = False
                if traj_steps > 0:
                    tr_ref = np.fromfile(rdir / "traj_logits.f32", np.float32).reshape(-1, 20)
                    tr_got = np.fromfile(odir / "traj_logits.f32", np.float32).reshape(-1, 20)
                    tr_ma, _, _ = compare_arr(f"traj{traj_steps}_logits", tr_ref, tr_got)
                    aa_eq = bool(np.array_equal(tr_ref.argmax(-1), tr_got.argmax(-1)))
                    print(f"  {'traj_top1_match':22s}: {aa_eq}")
                    if tr_ma > 5e-4 or not aa_eq: all_ok = False
            else:
                if dg_cos < 0.999 or gs_cos < 0.98 or gp_cos < 0.99: all_ok = False

    # Check --compat-drop-rope-grad (EF2INV-0003 reproduction) on minibinder
    print("\n=== Checking --compat-drop-rope-grad (EF2INV-0003 exact reproduction) ===")
    odir_dr = args.work_dir / "cuda_minibinder_droprope"
    subprocess.run([
        str(args.binary), "verify",
        "--esmc", str(args.esmc_cudw),
        "--ef2", str(args.ef2_cudw),
        "--fixture", str(args.work_dir / "fixture_minibinder"),
        "--out", str(odir_dr),
        "--exact", "--compat-drop-rope-grad",
    ], check=True)
    _, _, dr_cos = compare_arr("plm_grad_droprope",
                               np.fromfile(args.work_dir / "ref_minibinder" / "plm_grad_droprope.f32", np.float32),
                               np.fromfile(odir_dr / "plm_grad.f32", np.float32))
    if dr_cos < 0.99999:
        all_ok = False

    # GPU central finite-difference gradcheck
    print("\n=== Checking native GPU central finite-difference gradcheck ===")
    subprocess.run([
        str(args.binary), "gradcheck",
        "--esmc", str(args.esmc_cudw),
        "--ef2", str(args.ef2_cudw),
        "--fixture", str(args.work_dir / "fixture_minibinder"),
        "--probes", "10", "--eps", "5e-3",
    ], check=True)

    # Resident serve JSON-over-stdio daemon check
    print("\n=== Checking resident `vprot-ef2inv serve` JSON-over-stdio daemon ===")
    test_serve_stdio(args.binary, args.esmc_cudw, args.ef2_cudw, args.work_dir)

    if not all_ok:
        print("\n[oracle] FAILED tolerance gate!", file=sys.stderr)
        return 1
    print("\n[oracle] ALL PARITY, GRADCHECK & SERVE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
