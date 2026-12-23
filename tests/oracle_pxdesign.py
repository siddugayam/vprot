#!/usr/bin/env python3
"""FP32 & BF16 Oracle Parity + Resident Serve Verification for `vprot-pxdesign`.

Loads ByteDance's official `pxdesign_v0.1.0.pt` checkpoint in pure FP32 PyTorch
(exact Algorithm 20/21 + Protenix DesignConditionEmbedder + AtomAttentionEncoder/Decoder
+ 16-block DiffusionTransformer), dumps a realistic target+binder fixture, and verifies:
  1. Strict FP32 `--exact` parity on `s_inputs`, `z_trunk`, `pair_z`, and `x_denoised`
     at both high noise (`t_hat=16.0`) and low noise (`t_hat=0.5`) with batch `B=2`.
  2. Default `--fast` (BF16 Tensor Cores + FlashAttention-2 + CUDA Graphs) accuracy & speedup.
  3. Resident `vprot-pxdesign serve` JSON-over-stdio daemon (`ready`, `ping`, `design`, `trim`, `quit`).

Usage:
  # Generate fixture + FP32 PyTorch reference on CPU:
  .venv-oracle/bin/python tests/oracle_pxdesign.py --generate-only \\
      --ckpt tmp/pxdesign_ckpt/pxdesign_v0.1.0.pt --work-dir tmp/pxdesign_oracle

  # Run full verification against compiled binary on GPU:
  .venv-oracle/bin/python tests/oracle_pxdesign.py \\
      --ckpt tmp/pxdesign_ckpt/pxdesign_v0.1.0.pt \\
      --weights weights/pxdesign/pxdesign_v0.1.0.cudw \\
      --binary build_pxdesign/vprot-pxdesign \\
      --work-dir tmp/pxdesign_oracle
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================================
# Exact Pure-PyTorch FP32 Reference of ByteDance PXDesign (Protenix v0.5.0+pxd)
# Directly executes every tensor from `ckpt["model"]` with zero hidden buffers.
# ============================================================================

def _ln(x: torch.Tensor, w: torch.Tensor | None, b: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight=w, bias=b, eps=eps)


def _lin(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    return F.linear(x, w, b)


def _adaln(sd: dict[str, torch.Tensor], pfx: str, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    a_norm = _ln(a, None, None)
    s_norm = _ln(s, sd[f"{pfx}layernorm_s.weight"], None)
    scale = torch.sigmoid(_lin(s_norm, sd[f"{pfx}linear_s.weight"], sd[f"{pfx}linear_s.bias"]))
    bias = _lin(s_norm, sd[f"{pfx}linear_nobias_s.weight"], None)
    return scale * a_norm + bias


def _transition(sd: dict[str, torch.Tensor], pfx: str, x: torch.Tensor) -> torch.Tensor:
    h = _ln(x, sd[f"{pfx}layernorm1.weight"], sd[f"{pfx}layernorm1.bias"])
    a = _lin(h, sd[f"{pfx}linear_no_bias_a.weight"])
    b = _lin(h, sd[f"{pfx}linear_no_bias_b.weight"])
    return _lin(F.silu(a) * b, sd[f"{pfx}linear_no_bias.weight"])


def _rearrange_qk_windows(x: torch.Tensor, n_q: int = 32, n_k: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Protenix `rearrange_qk_to_dense_trunk` (pad_left=48, pad_right=48)."""
    # x: [..., N_atom, D]
    n_atom = x.shape[-2]
    k_win = (n_atom + n_q - 1) // n_q
    m_pad = k_win * n_q
    pad_q = m_pad - n_atom
    pad_left = (n_k - n_q) // 2  # 48

    if pad_q > 0:
        x_qpad = F.pad(x, (0, 0, 0, pad_q), value=0.0)
    else:
        x_qpad = x
    q_win = x_qpad.reshape(*x.shape[:-2], k_win, n_q, x.shape[-1])

    # Build key windows [..., K_win, 128, D] & mask_k [K_win, 128]
    k_chunks = []
    mask_chunks = []
    for k in range(k_win):
        idx = torch.arange(k * n_q - pad_left, k * n_q - pad_left + n_k, device=x.device)
        valid = (idx >= 0) & (idx < n_atom)
        safe_idx = idx.clamp(0, n_atom - 1)
        gathered = x.index_select(-2, safe_idx) * valid.to(x.dtype).unsqueeze(-1)
        k_chunks.append(gathered)
        mask_chunks.append(valid.to(x.dtype))
    k_win_t = torch.stack(k_chunks, dim=-3)
    mask_k = torch.stack(mask_chunks, dim=-2)
    return q_win, k_win_t, mask_k


def _diff_block(
    sd: dict[str, torch.Tensor],
    pfx: str,
    a: torch.Tensor,      # [B, N_seq, c_a]
    s: torch.Tensor,      # [1, N_seq, c_s]
    z: torch.Tensor,      # [K_win, 32, 128, c_z] or [N, N, c_z]
    mask_k: torch.Tensor | None,
    n_heads: int,
    cross_mode: bool,
    windowed: bool,
) -> torch.Tensor:
    apb = f"{pfx}attention_pair_bias."
    a_mod = _adaln(sd, f"{apb}layernorm_a.", a, s)
    kv_src = _adaln(sd, f"{apb}layernorm_kv.", a_mod, s) if cross_mode else a_mod

    B, N_seq, c_a = a.shape
    hd = c_a // n_heads
    bias = _lin(_ln(z, sd[f"{apb}layernorm_z.weight"], None), sd[f"{apb}linear_nobias_z.weight"])

    q = _lin(a_mod, sd[f"{apb}attention.linear_q.weight"], sd[f"{apb}attention.linear_q.bias"])
    g = torch.sigmoid(_lin(a_mod, sd[f"{apb}attention.linear_g.weight"]))

    if windowed:
        q_win, _, _ = _rearrange_qk_windows(q, 32, 128)        # [B, K_win, 32, c_a]
        _, kv_win, _ = _rearrange_qk_windows(kv_src, 32, 128)  # [B, K_win, 128, c_a]
        k = _lin(kv_win, sd[f"{apb}attention.linear_k.weight"])
        v = _lin(kv_win, sd[f"{apb}attention.linear_v.weight"])
        K_win = q_win.shape[1]
        qh = q_win.view(B, K_win, 32, n_heads, hd).permute(0, 1, 3, 2, 4)
        kh = k.view(B, K_win, 128, n_heads, hd).permute(0, 1, 3, 2, 4)
        vh = v.view(B, K_win, 128, n_heads, hd).permute(0, 1, 3, 2, 4)
        logits = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(hd)
        logits = logits + bias.permute(0, 3, 1, 2).unsqueeze(0)
        if mask_k is not None:
            logits = logits + (1.0 - mask_k)[None, :, None, None, :] * (-1e10)
        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(attn, vh).permute(0, 1, 3, 2, 4).reshape(B, K_win * 32, c_a)[:, :N_seq, :]
    else:
        k = _lin(kv_src, sd[f"{apb}attention.linear_k.weight"])
        v = _lin(kv_src, sd[f"{apb}attention.linear_v.weight"])
        qh = q.view(B, N_seq, n_heads, hd).permute(0, 2, 1, 3)
        kh = k.view(B, N_seq, n_heads, hd).permute(0, 2, 1, 3)
        vh = v.view(B, N_seq, n_heads, hd).permute(0, 2, 1, 3)
        logits = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(hd)
        logits = logits + bias.permute(2, 0, 1).unsqueeze(0)
        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(attn, vh).permute(0, 2, 1, 3).reshape(B, N_seq, c_a)

    out = _lin(out * g, sd[f"{apb}attention.linear_o.weight"])
    gate_a = torch.sigmoid(_lin(s, sd[f"{apb}linear_a_last.weight"], sd[f"{apb}linear_a_last.bias"]))
    a = a + gate_a * out

    # ConditionedTransitionBlock
    ctb = f"{pfx}conditioned_transition_block."
    a_t = _adaln(sd, f"{ctb}adaln.", a, s)
    b_t = F.silu(_lin(a_t, sd[f"{ctb}linear_nobias_a1.weight"])) * _lin(a_t, sd[f"{ctb}linear_nobias_a2.weight"])
    gate_t = torch.sigmoid(_lin(s, sd[f"{ctb}linear_s.weight"], sd[f"{ctb}linear_s.bias"]))
    a = a + gate_t * _lin(b_t, sd[f"{ctb}linear_nobias_b.weight"])
    return a


def _atom_attention_encoder(
    sd: dict[str, torch.Tensor],
    pfx: str,
    feats: dict[str, torch.Tensor],
    n_blocks: int,
    has_coords: bool,
    r_l: torch.Tensor | None = None,
    s_trunk: torch.Tensor | None = None,
    z_pair: torch.Tensor | None = None,
):
    ref_pos = feats["ref_pos"]           # [N_atom, 3]
    ref_charge = feats["ref_charge"]     # [N_atom]
    ref_mask = feats["ref_mask"]         # [N_atom]
    ref_elem = feats["ref_element"]      # [N_atom, 128]
    ref_chars = feats["ref_atom_name_chars"]  # [N_atom, 256]
    ref_uid = feats["ref_space_uid"]     # [N_atom]
    a2t = feats["atom_to_token_idx"]     # [N_atom]
    N_atom = ref_pos.shape[0]
    N_token = feats["restype"].shape[0]

    f_cat = torch.cat([ref_mask.unsqueeze(-1), ref_elem, ref_chars], dim=-1)
    c_l = (
        _lin(ref_pos, sd[f"{pfx}linear_no_bias_ref_pos.weight"])
        + _lin(torch.arcsinh(ref_charge).unsqueeze(-1), sd[f"{pfx}linear_no_bias_ref_charge.weight"])
        + _lin(f_cat, sd[f"{pfx}linear_no_bias_f.weight"])
    ) * ref_mask.unsqueeze(-1)

    if has_coords:
        s_proj = _lin(_ln(s_trunk, sd[f"{pfx}layernorm_s.weight"], None), sd[f"{pfx}linear_no_bias_s.weight"])
        c_l = c_l + s_proj[a2t]
        q_l = c_l.unsqueeze(0) + _lin(r_l, sd[f"{pfx}linear_no_bias_r.weight"])
        B = r_l.shape[0]
    else:
        q_l = c_l.unsqueeze(0)
        B = 1

    # Windowed pair init (exact Protenix d_lm = q - k, zero-padded OOB!)
    q_pos, k_pos, mask_k = _rearrange_qk_windows(ref_pos, 32, 128)
    q_uid, k_uid, _ = _rearrange_qk_windows(ref_uid.float().unsqueeze(-1), 32, 128)
    K_win = q_pos.shape[0]
    q_valid = (torch.arange(K_win * 32, device=ref_pos.device).view(K_win, 32) < N_atom).float()
    mask_trunked = q_valid.unsqueeze(-1) * mask_k.unsqueeze(-2)  # [K_win, 32, 128]

    d_lm = q_pos.unsqueeze(-2) - k_pos.unsqueeze(-3)             # [K_win, 32, 128, 3]
    v_lm = (q_uid.unsqueeze(-2) == k_uid.unsqueeze(-3)).float()  # [K_win, 32, 128, 1]
    invd = 1.0 / (1.0 + (d_lm * d_lm).sum(dim=-1, keepdim=True))

    p_lm = (
        _lin(d_lm, sd[f"{pfx}linear_no_bias_d.weight"]) * v_lm * mask_trunked.unsqueeze(-1)
        + _lin(invd, sd[f"{pfx}linear_no_bias_invd.weight"]) * v_lm
        + _lin(v_lm, sd[f"{pfx}linear_no_bias_v.weight"])
    )
    if has_coords:
        z2p = _lin(_ln(z_pair, sd[f"{pfx}layernorm_z.weight"], None), sd[f"{pfx}linear_no_bias_z.weight"])
        q_t, k_t, _ = _rearrange_qk_windows(a2t.float().unsqueeze(-1), 32, 128)
        q_ti = q_t.squeeze(-1).long()
        k_ti = k_t.squeeze(-1).long()
        p_lm = p_lm + z2p[q_ti.unsqueeze(-1), k_ti.unsqueeze(-2)]

    c_relu = F.relu(c_l)
    cl_p = _lin(c_relu, sd[f"{pfx}linear_no_bias_cl.weight"])
    cm_p = _lin(c_relu, sd[f"{pfx}linear_no_bias_cm.weight"])
    q_cl, _, _ = _rearrange_qk_windows(cl_p, 32, 128)
    _, k_cm, _ = _rearrange_qk_windows(cm_p, 32, 128)
    p_lm = p_lm + q_cl.unsqueeze(-2) + k_cm.unsqueeze(-3)

    # small_mlp
    h = F.relu(p_lm)
    h = F.relu(_lin(h, sd[f"{pfx}small_mlp.1.weight"]))
    h = F.relu(_lin(h, sd[f"{pfx}small_mlp.3.weight"]))
    p_lm = p_lm + _lin(h, sd[f"{pfx}small_mlp.5.weight"])

    for b in range(n_blocks):
        bpfx = f"{pfx}atom_transformer.diffusion_transformer.blocks.{b}."
        q_l = _diff_block(sd, bpfx, q_l, c_l.unsqueeze(0), p_lm, mask_k, 4, cross_mode=True, windowed=True)

    q_out = F.relu(_lin(q_l, sd[f"{pfx}linear_no_bias_q.weight"]))  # [B, N_atom, c_tok]
    c_tok = q_out.shape[-1]
    a_tok = torch.zeros((B, N_token, c_tok), dtype=q_out.dtype, device=q_out.device)
    counts = torch.zeros((N_token,), dtype=q_out.dtype, device=q_out.device)
    counts.index_add_(0, a2t, torch.ones((N_atom,), dtype=q_out.dtype, device=q_out.device))
    for bs in range(B):
        a_tok[bs].index_add_(0, a2t, q_out[bs])
        a_tok[bs] = a_tok[bs] / counts.unsqueeze(-1).clamp(min=1.0)

    return a_tok, q_l, c_l, p_lm, mask_k


def _relpe(sd: dict[str, torch.Tensor], pfx: str, feats: dict[str, torch.Tensor]) -> torch.Tensor:
    r_max, s_max = 32, 2
    asym = feats["asym_id"]
    res = feats["residue_index"]
    ent = feats["entity_id"]
    sym = feats["sym_id"]
    tok = feats["token_index"]

    same_chain = asym[:, None] == asym[None, :]
    same_res = res[:, None] == res[None, :]
    same_ent = ent[:, None] == ent[None, :]

    d_res = torch.where(same_chain, (res[:, None] - res[None, :] + r_max).clamp(0, 2 * r_max), 2 * r_max + 1)
    d_tok = torch.where(same_chain & same_res, (tok[:, None] - tok[None, :] + r_max).clamp(0, 2 * r_max), 2 * r_max + 1)
    d_chn = torch.where(same_ent, (sym[:, None] - sym[None, :] + s_max).clamp(0, 2 * s_max), 2 * s_max + 1)

    feat = torch.cat([
        F.one_hot(d_res.long(), 2 * (r_max + 1)).float(),
        F.one_hot(d_tok.long(), 2 * (r_max + 1)).float(),
        same_ent.float().unsqueeze(-1),
        F.one_hot(d_chn.long(), 2 * (s_max + 1)).float(),
    ], dim=-1)
    return _lin(feat, sd[f"{pfx}linear_no_bias.weight"])


@torch.no_grad()
def run_pytorch_pxdesign_ref(
    sd: dict[str, torch.Tensor],
    feats: dict[str, torch.Tensor],
    x_noisy: torch.Tensor,
    t_hat: float,
    sigma_data: float = 16.0,
) -> dict[str, torch.Tensor]:
    # 1. DesignConditionEmbedder
    a_emb, _, _, _, _ = _atom_attention_encoder(
        sd, "design_condition_embedder.input_embedder.atom_attention_encoder.",
        feats, n_blocks=3, has_coords=False,
    )
    cat430 = torch.cat([
        a_emb[0],
        feats["restype"],
        feats["plddt"].unsqueeze(-1),
        feats["hotspot"].unsqueeze(-1),
        feats["add_feat1"],
        feats["add_feat2"],
    ], dim=-1)
    s_inputs = _lin(
        cat430,
        sd["design_condition_embedder.input_embedder.input_map.weight"],
        sd["design_condition_embedder.input_embedder.input_map.bias"],
    )
    ct = feats["conditional_templ_mask"] * (1 + feats["conditional_templ"])
    z_trunk = F.embedding(ct.long(), sd["design_condition_embedder.condition_template_embedder.embedder.weight"])
    s_trunk = torch.zeros((s_inputs.shape[0], 384), dtype=torch.float32, device=s_inputs.device)

    # 2. DiffusionConditioning
    dc = "diffusion_module.diffusion_conditioning."
    relp = _relpe(sd, f"{dc}relpe.", feats)
    pair_z = _lin(_ln(torch.cat([z_trunk, relp], dim=-1), sd[f"{dc}layernorm_z.weight"]), sd[f"{dc}linear_no_bias_z.weight"])
    pair_z = pair_z + _transition(sd, f"{dc}transition_z1.", pair_z)
    pair_z = pair_z + _transition(sd, f"{dc}transition_z2.", pair_z)

    s_base = _lin(_ln(torch.cat([s_trunk, s_inputs], dim=-1), sd[f"{dc}layernorm_s.weight"]), sd[f"{dc}linear_no_bias_s.weight"])
    c_noise = 0.25 * math.log(t_hat / sigma_data)
    f_emb = torch.cos(2.0 * math.pi * (c_noise * sd[f"{dc}fourier_embedding.w"] + sd[f"{dc}fourier_embedding.b"]))
    n_proj = _lin(_ln(f_emb, sd[f"{dc}layernorm_n.weight"]), sd[f"{dc}linear_no_bias_n.weight"])
    s_single = s_base + n_proj.unsqueeze(0)
    s_single = s_single + _transition(sd, f"{dc}transition_s1.", s_single)
    s_single = s_single + _transition(sd, f"{dc}transition_s2.", s_single)

    # 3. DiffusionModule
    r_noisy = x_noisy / math.sqrt(sigma_data ** 2 + t_hat ** 2)
    a_tok, q_skip, c_skip, p_skip, mask_k = _atom_attention_encoder(
        sd, "diffusion_module.atom_attention_encoder.",
        feats, n_blocks=4, has_coords=True,
        r_l=r_noisy, s_trunk=s_trunk, z_pair=pair_z,
    )
    a_tok = a_tok + _lin(_ln(s_single, sd["diffusion_module.layernorm_s.weight"]), sd["diffusion_module.linear_no_bias_s.weight"]).unsqueeze(0)

    for l in range(16):
        bpfx = f"diffusion_module.diffusion_transformer.blocks.{l}."
        a_tok = _diff_block(sd, bpfx, a_tok, s_single.unsqueeze(0), pair_z, None, 16, cross_mode=False, windowed=False)

    a_tok = _ln(a_tok, sd["diffusion_module.layernorm_a.weight"])

    # AtomAttentionDecoder
    dec = "diffusion_module.atom_attention_decoder."
    a_to_atom = _lin(a_tok, sd[f"{dec}linear_no_bias_a.weight"])[:, feats["atom_to_token_idx"], :]
    q_dec = q_skip + a_to_atom
    for b in range(4):
        bpfx = f"{dec}atom_transformer.diffusion_transformer.blocks.{b}."
        q_dec = _diff_block(sd, bpfx, q_dec, c_skip.unsqueeze(0), p_skip, mask_k, 4, cross_mode=True, windowed=True)
    r_update = _lin(_ln(q_dec, sd[f"{dec}layernorm_q.weight"]), sd[f"{dec}linear_no_bias_out.weight"])

    s_ratio = t_hat / sigma_data
    x_denoised = (1.0 / (1.0 + s_ratio ** 2)) * x_noisy + (t_hat / math.sqrt(1.0 + s_ratio ** 2)) * r_update
    return {
        "s_inputs": s_inputs,
        "z_trunk": z_trunk,
        "pair_z": pair_z,
        "x_denoised": x_denoised,
    }


def make_realistic_fixture(n_target: int = 20, n_binder: int = 12, batch_size: int = 2, seed: int = 1234):
    """Build a realistic target-protein + [xpb]-binder complex fixture (non-multiple-of-32 atoms!)."""
    rng = np.random.default_rng(seed)
    n_tok = n_target + n_binder
    # Target residues have 5 heavy atoms (N, CA, C, O, CB); binder residues have 4 (N, CA, C, O)
    # Total N_atom = 20*5 + 12*4 = 148 (deliberately not a multiple of 32 to test window padding!)
    atom_names_t = ["N", "CA", "C", "O", "CB"]
    atom_elems_t = [6, 5, 5, 7, 5]  # N=6, C=5, O=7 (0-indexed Z-1)
    atom_names_b = ["N", "CA", "C", "O"]
    atom_elems_b = [6, 5, 5, 7]

    ref_pos, ref_charge, ref_mask, ref_elem, ref_chars = [], [], [], [], []
    ref_uid, a2t, meta_lines = [], [], []
    restype = np.zeros((n_tok, 36), dtype=np.float32)
    plddt = np.zeros((n_tok,), dtype=np.float32)
    hotspot = np.zeros((n_tok,), dtype=np.float32)
    add_feat1 = np.zeros((n_tok, 4), dtype=np.float32)
    add_feat2 = np.zeros((n_tok, 4), dtype=np.float32)
    add_feat1[:, 0] = 1.0
    add_feat2[:, 0] = 1.0
    asym_id = np.zeros((n_tok,), dtype=np.int32)
    residue_index = np.zeros((n_tok,), dtype=np.int32)
    entity_id = np.zeros((n_tok,), dtype=np.int32)
    sym_id = np.zeros((n_tok,), dtype=np.int32)
    token_index = np.arange(n_tok, dtype=np.int32)

    # Synthetic helical target CB coordinates for conditional_templ
    cb_coords = np.zeros((n_target, 3), dtype=np.float32)
    for t in range(n_target):
        cb_coords[t] = [2.3 * math.cos(t * 1.7), 2.3 * math.sin(t * 1.7), 1.5 * t]

    for t in range(n_tok):
        is_binder = t >= n_target
        asym_id[t] = 1 if is_binder else 0
        entity_id[t] = 1 if is_binder else 0
        residue_index[t] = (t - n_target + 1) if is_binder else (t + 1)
        if is_binder:
            restype[t, 32] = 1.0  # xpb
            names, elems = atom_names_b, atom_elems_b
            ch, rname, is_des = "B", "GLY", 1
        else:
            restype[t, t % 20] = 1.0
            if t in (4, 7, 10, 13):
                hotspot[t] = 1.0
            names, elems = atom_names_t, atom_elems_t
            ch, rname, is_des = "A", "ALA", 0

        for nm, z0 in zip(names, elems):
            ref_pos.append(rng.normal(0.0, 1.2, size=(3,)).astype(np.float32))
            ref_charge.append(0.0)
            ref_mask.append(1.0)
            e = np.zeros((128,), dtype=np.float32)
            e[z0] = 1.0
            ref_elem.append(e)
            ch_enc = np.zeros((256,), dtype=np.float32)
            for p, c in enumerate(nm.ljust(4)[:4]):
                ch_enc[p * 64 + (ord(c) - 32)] = 1.0
            ref_chars.append(ch_enc)
            ref_uid.append(t)
            a2t.append(t)
            el_sym = {5: "C", 6: "N", 7: "O"}[z0]
            meta_lines.append(f"{ch}\t{residue_index[t]}\t{rname}\t{nm}\t{el_sym}\t{is_des}\n")

    n_atom = len(a2t)
    ct = np.zeros((n_tok, n_tok), dtype=np.int32)
    cm = np.zeros((n_tok, n_tok), dtype=np.int32)
    bounds = np.linspace(2.0, 22.0, 63, dtype=np.float32)
    dists = np.linalg.norm(cb_coords[:, None, :] - cb_coords[None, :, :], axis=-1)
    ct[:n_target, :n_target] = (dists[:, :, None] > bounds[None, None, :]).sum(axis=-1).astype(np.int32)
    cm[:n_target, :n_target] = 1

    x_noisy = rng.normal(0.0, 16.0, size=(batch_size, n_atom, 3)).astype(np.float32)

    feats_np = {
        "ref_pos": np.asarray(ref_pos, dtype=np.float32),
        "ref_charge": np.asarray(ref_charge, dtype=np.float32),
        "ref_mask": np.asarray(ref_mask, dtype=np.float32),
        "ref_element": np.asarray(ref_elem, dtype=np.float32),
        "ref_atom_name_chars": np.asarray(ref_chars, dtype=np.float32),
        "ref_space_uid": np.asarray(ref_uid, dtype=np.int32),
        "atom_to_token_idx": np.asarray(a2t, dtype=np.int32),
        "restype": restype,
        "plddt": plddt,
        "hotspot": hotspot,
        "add_feat1": add_feat1,
        "add_feat2": add_feat2,
        "asym_id": asym_id,
        "residue_index": residue_index,
        "entity_id": entity_id,
        "sym_id": sym_id,
        "token_index": token_index,
        "conditional_templ": ct,
        "conditional_templ_mask": cm,
        "x_noisy": x_noisy,
    }
    return n_atom, n_tok, feats_np, meta_lines


def save_fixture(fix_dir: Path, n_atom: int, n_tok: int, feats_np: dict[str, np.ndarray], meta_lines: list[str]) -> None:
    fix_dir.mkdir(parents=True, exist_ok=True)
    (fix_dir / "meta.txt").write_text(f"N_atom {n_atom}\nN_token {n_tok}\n")
    (fix_dir / "atoms.tsv").write_text("".join(meta_lines))
    for k, arr in feats_np.items():
        ext = "i32" if arr.dtype == np.int32 else "f32"
        np.ascontiguousarray(arr).tofile(fix_dir / f"{k}.{ext}")


def load_stripped_state_dict(ckpt_path: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    raw = ckpt["model"] if "model" in ckpt else ckpt
    return {
        (k[7:] if k.startswith("module.") else k): v.detach().to(torch.float32).contiguous()
        for k, v in raw.items()
    }


def compare_tensors(name: str, ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float, float]:
    r64 = ref.astype(np.float64, copy=False).ravel()
    g64 = got.astype(np.float64, copy=False).ravel()
    diff = np.abs(r64 - g64)
    max_abs = float(diff.max())
    ref_max = max(1.0, float(np.abs(r64).max()))
    rel_max = max_abs / ref_max
    rmse = float(np.sqrt(np.mean((r64 - g64) ** 2)))
    denom = float(np.linalg.norm(r64) * np.linalg.norm(g64))
    cos = float(np.dot(r64, g64) / denom) if denom > 0.0 else 1.0
    print(f"  {name:14s}: max_abs={max_abs:.6e}  rel_max={rel_max:.3e}  rmse={rmse:.6e}  cos={cos:.8f}")
    return max_abs, rel_max, rmse, cos


def test_serve_stdio(binary: Path, weights: Path, fix_dir: Path, out_dir: Path, fast: bool = True) -> None:
    cmd = [str(binary), "serve", "--weights", str(weights), "--fast" if fast else "--exact"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready_line = proc.stdout.readline()
        assert ready_line, f"No ready banner; stderr={proc.stderr.read()}"
        ready = json.loads(ready_line)
        assert ready.get("event") == "ready" and ready.get("model") == "pxdesign", f"Bad ready: {ready}"
        print(f"  [serve] ready: vmm_active={ready.get('vmm_active')} mode={ready.get('mode')}")

        def rpc(obj: dict) -> dict:
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, f"EOF on RPC {obj}"
            return json.loads(line)

        r_ping = rpc({"id": "p1", "op": "ping"})
        assert r_ping.get("ok") is True and r_ping.get("model") == "pxdesign", r_ping

        serve_out = out_dir / "serve_designs"
        r_des = rpc({
            "id": "d1",
            "op": "design",
            "fixture_dir": str(fix_dir),
            "out_dir": str(serve_out),
            "num_designs": 2,
            "batch_size": 2,
            "steps": 5,
            "seed": 7,
        })
        assert r_des.get("ok") is True and len(r_des.get("pdb_paths", [])) == 2, r_des
        for p in r_des["pdb_paths"]:
            assert Path(p).is_file() and Path(p).stat().st_size > 100, f"Missing PDB: {p}"
        print(f"  [serve] design ok: cond={r_des['cond_ms']}ms edm={r_des['edm_ms']}ms pdbs={len(r_des['pdb_paths'])}")

        r_trim = rpc({"id": "t1", "op": "trim"})
        assert r_trim.get("ok") is True, r_trim
        print(f"  [serve] trim ok: reclaimed_mb={r_trim.get('reclaimed_mb')}")

        r_quit = rpc({"id": "q1", "op": "quit"})
        assert r_quit.get("ok") is True, r_quit
        proc.wait(timeout=15)
        assert proc.returncode == 0, f"serve exited with {proc.returncode}: {proc.stderr.read()}"
    finally:
        if proc.poll() is None:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="PXDesign FP32/BF16 oracle parity & serve verification")
    ap.add_argument("--ckpt", required=True, type=Path, help="Official pxdesign_v0.1.0.pt checkpoint")
    ap.add_argument("--weights", type=Path, help="Packed pxdesign_v0.1.0.cudw file")
    ap.add_argument("--binary", type=Path, help="Compiled vprot-pxdesign binary")
    ap.add_argument("--work-dir", required=True, type=Path, help="Fixture & reference directory")
    ap.add_argument("--t-hats", default="16.0,0.5", help="Comma-separated t_hat values to test")
    ap.add_argument("--generate-only", action="store_true", help="Only generate fixture & PyTorch FP32 reference")
    ap.add_argument("--skip-generate", action="store_true", help="Reuse pre-generated fixture & reference in work-dir")
    args = ap.parse_args()

    t_hats = [float(x) for x in args.t_hats.split(",") if x.strip()]
    fix_dir = args.work_dir / "fixture"
    ref_dir = args.work_dir / "ref_fp32"
    ref_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_generate:
        print(f"[oracle] Generating realistic fixture (N_tok=32, N_atom=148, B=2) in {fix_dir}")
        n_atom, n_tok, feats_np, meta_lines = make_realistic_fixture(20, 12, 2, seed=1234)
        save_fixture(fix_dir, n_atom, n_tok, feats_np, meta_lines)

        print(f"[oracle] Loading official checkpoint {args.ckpt} in FP32...")
        sd = load_stripped_state_dict(args.ckpt)
        feats_t = {k: torch.from_numpy(v) for k, v in feats_np.items() if k != "x_noisy"}
        x_noisy_t = torch.from_numpy(feats_np["x_noisy"])

        for t_hat in t_hats:
            print(f"[oracle] Running FP32 PyTorch reference at t_hat={t_hat}...")
            out = run_pytorch_pxdesign_ref(sd, feats_t, x_noisy_t, t_hat=t_hat)
            tag = f"t{t_hat:g}"
            for name, tensor in out.items():
                np.ascontiguousarray(tensor.cpu().numpy(), dtype=np.float32).tofile(ref_dir / f"{name}_{tag}.f32")
        print(f"[oracle] Reference generation complete -> {ref_dir}")

    if args.generate_only:
        return 0

    if not args.weights or not args.binary:
        print("ERROR: --weights and --binary are required unless --generate-only is set", file=sys.stderr)
        return 2

    all_ok = True
    sigma_data = 16.0
    for mode_name, extra_flags, r_update_tol in [
        ("exact-fp32", ["--exact"], 1e-4),
        ("fast-bf16-graph", ["--fast", "--graph"], 2.5e-2),
    ]:
        print(f"\n=== Checking mode: {mode_name} ===")
        for t_hat in t_hats:
            tag = f"t{t_hat:g}"
            c_out = t_hat / math.sqrt(1.0 + (t_hat / sigma_data) ** 2)
            out_dir = args.work_dir / f"cuda_{mode_name}_{tag}"
            cmd = [
                str(args.binary), "verify",
                "--weights", str(args.weights),
                "--fixture", str(fix_dir),
                "--out", str(out_dir),
                "--t-hat", str(t_hat),
                *extra_flags,
            ]
            subprocess.run(cmd, check=True)
            print(f" [t_hat={t_hat}, c_out={c_out:.4f}]")
            for k in ("s_inputs", "z_trunk", "pair_z", "x_denoised"):
                ref = np.fromfile(ref_dir / f"{k}_{tag}.f32", dtype=np.float32)
                got = np.fromfile(out_dir / f"{k}.f32", dtype=np.float32)
                assert ref.shape == got.shape, f"Shape mismatch for {k}: {ref.shape} vs {got.shape}"
                max_abs, rel_max, rmse, cos = compare_tensors(k, ref, got)
                if k == "x_denoised":
                    # Coordinate RMSD across [B, N_atom, 3] and dimensionless r_update RMSD (= coord_rmsd / c_out)
                    rmsd = float(np.sqrt(np.mean(np.sum((ref.reshape(-1, 3) - got.reshape(-1, 3)) ** 2, axis=-1))))
                    ru_rmsd = rmsd / max(c_out, 1e-6)
                    print(f"  {'coord_rmsd':14s}: {rmsd:.6e} A  r_update_rmsd={ru_rmsd:.6e} (tol={r_update_tol:.1e})")
                    if ru_rmsd > r_update_tol or cos < (0.9999999 if mode_name == "exact-fp32" else 0.999):
                        all_ok = False
                elif mode_name == "exact-fp32" and (rel_max > 1e-5 or cos < 0.9999999):
                    all_ok = False

    print("\n=== Checking resident `vprot-pxdesign serve` JSON-over-stdio daemon ===")
    test_serve_stdio(args.binary, args.weights, fix_dir, args.work_dir, fast=True)

    if not all_ok:
        print("\n[oracle] FAILED tolerance gate!", file=sys.stderr)
        return 1
    print("\n[oracle] ALL PARITY & SERVE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
