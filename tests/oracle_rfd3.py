#!/usr/bin/env python3
"""Strict FP32 Oracle & Verification Suite for native CUDA `vprot-rfd3` (RFdiffusion3).

Implements a self-contained, zero-AtomWorks pure-PyTorch FP32 reference model
loading all 807 EMA shadow weights from `rfd3_latest.ckpt` (`strict=True`),
matches upstream RosettaCommons Foundry RFD3 math verbatim, generates binary
verification fixtures on CPU, and verifies `vprot-rfd3` on GPU across:
  1. `uncond_monomer` (I=24, L=336, sparse K=128 atom attention): init, steps t={16.0,1.0}, 4-step rollout
  2. `binder_motif_hotspot` (I=24, L=240, fixed motif + hotspots + RASA + H-bond + CFG=1.5): init, step, CFG rollout
  3. `sym_c3` (I=18, L=252, C3 point-group symmetry): init, step, 4-step symmetric rollout + equivariance check
  4. `large_tok_local` (I=140, L=140, I > 128 exercising LocalTokenTransformer K_tok=128): init, step
  5. `--exact` (eager vs CUDA Graph parity) & `--fast` (BF16 TC + CUDA Graph parity & speed)
  6. Live `vprot-rfd3 serve` stdio protocol (`ready`, `ping`, `design`, `trim` VMM reclamation, `quit`).

Usage:
  # On CPU (pre-generate fixtures once):
  python3 tests/oracle_rfd3.py --generate-fixtures \
      --ckpt tmp/rfd3_ckpt/rfd3_latest.ckpt \
      --fixture-root tmp/rfd3_fixtures

  # On GPU (run full verification):
  python3 tests/oracle_rfd3.py --verify-gpu \
      --binary build_rfd3/vprot-rfd3 \
      --weights weights/rfd3/rfd3_latest.cudw \
      --fixture-root tmp/rfd3_fixtures
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Pure-PyTorch FP32 Reference Implementation (verbatim upstream Foundry RFD3)
# ============================================================================

class RefRMSNorm(nn.Module):
    def __init__(self, normalized_shape: int, elementwise_affine: bool = True):
        super().__init__()
        self.normalized_shape = (normalized_shape,)
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(x.dtype).eps
        out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        if self.weight is not None:
            out = out * self.weight
        return out


def rmsnorm(c: int, elementwise_affine: bool = True) -> nn.Module:
    if hasattr(nn, "RMSNorm"):
        return nn.RMSNorm(c, elementwise_affine=elementwise_affine)
    return RefRMSNorm(c, elementwise_affine=elementwise_affine)


def linear_no_bias(in_f: int, out_f: int) -> nn.Linear:
    return nn.Linear(in_f, out_f, bias=False)


def collapse(x: torch.Tensor, L: int) -> torch.Tensor:
    return x.reshape((L, x.numel() // L))


def scatter_mean_ref(src: torch.Tensor, tok_idx: torch.Tensor, I: int) -> torch.Tensor:
    # src: [B, L, C], tok_idx: [L]
    B, L, C = src.shape
    out = torch.zeros((B, I, C), dtype=src.dtype, device=src.device)
    cnt = torch.zeros((I,), dtype=src.dtype, device=src.device)
    cnt.scatter_add_(0, tok_idx.long(), torch.ones((L,), dtype=src.dtype, device=src.device))
    idx_exp = tok_idx.long()[None, :, None].expand(B, L, C)
    out.scatter_add_(1, idx_exp, src)
    return out / cnt.clamp(min=1.0)[None, :, None]


def bucketize_scaled_distogram(
    R_L: torch.Tensor,
    min_dist: float = 1.0,
    max_dist: float = 30.0,
    sigma_data: float = 16.0,
    n_bins: int = 65,
) -> torch.Tensor:
    D_LL = R_L.unsqueeze(-2) - R_L.unsqueeze(-3)
    D_LL = torch.linalg.norm(D_LL, dim=-1)
    lo, hi = min_dist / sigma_data, max_dist / sigma_data
    bins = torch.linspace(lo, hi, n_bins - 1, device=D_LL.device, dtype=D_LL.dtype)
    bin_idxs = torch.bucketize(D_LL, bins)
    return F.one_hot(bin_idxs, num_classes=n_bins).float()


def build_valid_mask(tok_idx: torch.Tensor) -> torch.Tensor:
    _, counts = torch.unique(tok_idx, return_counts=True)
    A = int(counts.max().item())
    return torch.arange(A, device=tok_idx.device)[None, :] < counts[:, None]


def ungroup_atoms(Q_L: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    B, _, c = Q_L.shape
    I, A = valid_mask.shape
    Q_IA = torch.zeros((B, I, A, c), dtype=Q_L.dtype, device=Q_L.device)
    Q_IA.masked_scatter_(valid_mask[None, :, :, None].expand(B, I, A, c), Q_L)
    return Q_IA


def group_atoms(Q_IA: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    B, I, A, c = Q_IA.shape
    return Q_IA[valid_mask[None, :, :, None].expand(B, I, A, c)].view(B, -1, c)


def pairwise_mean_pool(
    pairwise_atom_features: torch.Tensor,
    atom_to_token_map: torch.Tensor,
    I: int,
) -> torch.Tensor:
    B = pairwise_atom_features.shape[0]
    onehot = F.one_hot(atom_to_token_map.long(), num_classes=I).to(pairwise_atom_features.dtype)
    temp = torch.einsum("ia,bacd->bicd", onehot.T, pairwise_atom_features)
    tok_sum = torch.einsum("cj,bicd->bijd", onehot, temp)
    counts = onehot.sum(dim=0)
    pair_counts = torch.outer(counts, counts).unsqueeze(0).expand(B, -1, -1).clamp(min=1.0)
    return tok_sum / pair_counts.unsqueeze(-1)


def build_index_mask(
    tok_idx: torch.Tensor,
    n_seq_neigh: int,
    k_max: int,
    chain_id: torch.Tensor,
    base_mask: torch.Tensor,
) -> torch.Tensor:
    device = tok_idx.device
    L = tok_idx.shape[0]
    k_max = min(k_max, L)
    I = int(tok_idx.max().item()) + 1
    n_atoms_per_token = torch.zeros(I, device=device)
    n_atoms_per_token.scatter_add_(0, tok_idx.long(), torch.ones(L, device=device))

    tok_i = tok_idx[:, None]
    tok_j = tok_idx[None, :]
    atom_idx = torch.arange(L, device=device)
    mask = ((tok_i - tok_j).abs() <= n_seq_neigh) & ((atom_idx[:, None] - atom_idx[None, :]).abs() <= (k_max // 2))

    n_q = torch.zeros((L, I), device=device)
    n_q.scatter_add_(1, tok_idx.long()[None, :].expand(L, -1).contiguous(), mask.float())
    fully_inc = n_q == n_atoms_per_token[None, :]

    n_atoms_full = torch.zeros((I, I), device=device)
    n_atoms_full.index_add_(0, tok_idx.long(), fully_inc.float())
    full_tok_mask = (n_atoms_full == n_atoms_per_token[:, None])[tok_i, tok_j]
    mask = mask & full_tok_mask
    mask = mask & (chain_id[:, None] == chain_id[None, :])
    mask = mask & base_mask
    return mask


def create_attention_indices(
    f: dict[str, torch.Tensor],
    n_attn_keys: int,
    n_attn_seq_neighbours: int,
    X_L: torch.Tensor,
    tok_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    tok_idx = f["atom_to_token_map"] if tok_idx is None else tok_idx
    L = len(tok_idx)
    k_actual = min(n_attn_keys, L)
    D_LL = torch.cdist(X_L, X_L, p=2)
    base_mask = ~f["unindexing_pair_mask"][tok_idx[None, :], tok_idx[:, None]]
    chain_id = f["asym_id"][tok_idx]

    if len(torch.unique(chain_id)) > 3:
        k_inter = max(32, k_actual // 4)
        k_intra = k_actual - k_inter
        INTER_CHAIN_CUTOFF = 12.0
        same = chain_id[:, None] == chain_id[None, :]
        local = (tok_idx[:, None] - tok_idx[None, :]).abs() <= n_attn_seq_neighbours
        inf = float("inf")
        d_inter = D_LL.masked_fill(~(base_mask & ~same) | (D_LL >= INTER_CHAIN_CUTOFF), inf)
        for c in torch.unique(chain_id).tolist():
            cols = chain_id == c
            d_c = d_inter[..., cols]
            d_inter[..., cols] = d_c.argsort(-1).argsort(-1) * INTER_CHAIN_CUTOFF + d_c
        reserved_d, reserved = torch.topk(d_inter, min(k_inter, L), dim=-1, largest=False)
        filled = torch.isfinite(reserved_d)
        d_intra = torch.where(same, D_LL, D_LL + (D_LL.max() + 1.0))
        d_intra.masked_fill_(base_mask & same & local, -1.0)
        d_intra.masked_fill_(~base_mask, inf)
        d_intra.scatter_(-1, reserved, torch.where(filled, inf, d_intra.gather(-1, reserved)))
        intra = torch.topk(d_intra, min(k_intra + k_inter, L), dim=-1, largest=False).indices
        inter = torch.where(filled, reserved, intra[..., k_intra : k_intra + k_inter])
        return torch.cat([intra[..., :k_intra], inter], dim=-1).sort(dim=-1).values

    mask = build_index_mask(tok_idx, n_attn_seq_neighbours, k_actual, chain_id, base_mask)
    B = D_LL.shape[0]
    inf = torch.tensor(float("inf"), dtype=D_LL.dtype, device=D_LL.device)
    all_idx = torch.arange(L, device=D_LL.device)[None, :].expand(L, L)
    indices = torch.where(mask, all_idx.to(D_LL.dtype), inf).sort(dim=1).values[:, :k_actual]
    D_masked = torch.where(mask, inf, D_LL)
    filler = torch.topk(D_masked, k_actual, dim=-1, largest=False).indices.flip(dims=[-1])
    to_fill = (indices == inf).expand_as(filler)
    out = torch.where(to_fill, filler, indices.expand_as(filler).long())
    return out.sort(dim=-1).values


class RefTransition(nn.Module):
    def __init__(self, c: int, n: int):
        super().__init__()
        self.layer_norm_1 = rmsnorm(c)
        self.linear_1 = linear_no_bias(c, n * c)
        self.linear_2 = linear_no_bias(c, n * c)
        self.linear_3 = linear_no_bias(n * c, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm_1(x)
        return self.linear_3(F.silu(self.linear_1(x)) * self.linear_2(x))


class RefAdaLN(nn.Module):
    def __init__(self, c_a: int, c_s: int):
        super().__init__()
        self.ln_a = rmsnorm(c_a, elementwise_affine=False)
        self.ln_s = rmsnorm(c_s)
        self.to_gain = nn.Sequential(nn.Linear(c_s, c_a), nn.Sigmoid())
        self.to_bias = linear_no_bias(c_s, c_a)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.to_gain(self.ln_s(s)) * self.ln_a(a) + self.to_bias(self.ln_s(s))


class RefCondTransition(nn.Module):
    def __init__(self, c_token: int, c_s: int, n: int = 2):
        super().__init__()
        self.ada_ln = RefAdaLN(c_token, c_s)
        self.linear_1 = linear_no_bias(c_token, c_token * n)
        self.linear_2 = linear_no_bias(c_token, c_token * n)
        self.linear_output_project = nn.Sequential(nn.Linear(c_s, c_token), nn.Sigmoid())
        self.linear_3 = linear_no_bias(c_token * n, c_token)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.ada_ln(a, s)
        return self.linear_output_project(s) * self.linear_3(F.silu(self.linear_1(h)) * self.linear_2(h))


class RefMultiDimLinear(nn.Linear):
    def __init__(self, in_f: int, out_shape: tuple[int, ...], bias: bool = True, norm: bool = False):
        self.out_shape = out_shape
        out_f = int(math.prod(out_shape))
        super().__init__(in_f, out_f, bias=bias)
        self.use_ln = norm
        if norm:
            self.ln = rmsnorm(out_f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o = super().forward(x)
        if self.use_ln:
            o = self.ln(o)
        return o.reshape(x.shape[:-1] + self.out_shape)


class RefPairformerAttn(nn.Module):
    def __init__(self, c_a: int = 384, c_pair: int = 128, n_head: int = 16):
        super().__init__()
        self.n_head = n_head
        self.c = c_a // n_head
        self.to_q = RefMultiDimLinear(c_a, (n_head, self.c), bias=True, norm=False)
        self.to_k = RefMultiDimLinear(c_a, (n_head, self.c), bias=False, norm=True)
        self.to_v = RefMultiDimLinear(c_a, (n_head, self.c), bias=False, norm=True)
        self.to_b = linear_no_bias(c_pair, n_head)
        self.to_g = nn.Sequential(RefMultiDimLinear(c_a, (n_head, self.c), bias=False), nn.Sigmoid())
        self.to_a = linear_no_bias(c_a, c_a)
        self.ln_0 = rmsnorm(c_pair)
        self.ln_1 = rmsnorm(c_a)

    def forward(self, A_I: torch.Tensor, Z_II: torch.Tensor) -> torch.Tensor:
        A_I = self.ln_1(A_I)
        Q = self.to_q(A_I) / math.sqrt(self.c)
        K = self.to_k(A_I)
        V = self.to_v(A_I)
        B = self.to_b(self.ln_0(Z_II))
        G = self.to_g(A_I)
        attn = torch.softmax(torch.einsum("...ihd,...jhd->...ijh", Q, K) + B, dim=-2)
        out = (G * torch.einsum("...ijh,...jhc->...ihc", attn, V)).flatten(start_dim=-2)
        return self.to_a(out)


class RefPairformerBlock(nn.Module):
    def __init__(self, c_s: int = 384, c_z: int = 128):
        super().__init__()
        self.z_transition = RefTransition(c_z, 4)
        self.s_transition = RefTransition(c_s, 4)
        self.attention_pair_bias = RefPairformerAttn(c_s, c_z, 16)

    def forward(self, S_I: torch.Tensor, Z_II: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Z_II = Z_II + self.z_transition(Z_II)
        S_I = S_I + self.attention_pair_bias(S_I, Z_II)
        S_I = S_I + self.s_transition(S_I)
        return S_I, Z_II


class RefGCA(nn.Module):
    def __init__(self, c_query: int, c_kv: int, c_model: int = 128, n_head: int = 4):
        super().__init__()
        self.n_head = n_head
        self.scale = 1.0 / math.sqrt(c_model // n_head)
        self.ln_q = rmsnorm(c_query)
        self.ln_kv = rmsnorm(c_kv)
        self.to_q = linear_no_bias(c_query, c_model)
        self.to_k = linear_no_bias(c_kv, c_model)
        self.to_v = linear_no_bias(c_kv, c_model)
        self.to_g = nn.Sequential(linear_no_bias(c_query, c_model), nn.Sigmoid())
        self.to_out = nn.Sequential(nn.Linear(c_model, c_query))
        self.k_norm = rmsnorm(c_model)
        self.q_norm = rmsnorm(c_model)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        q = self.ln_q(q)
        kv = self.ln_kv(kv)
        qh, kh, vh, gh = self.q_norm(self.to_q(q)), self.k_norm(self.to_k(kv)), self.to_v(kv), self.to_g(q)
        B, T, nq, C = qh.shape
        nkv = kh.shape[2]
        H, d = self.n_head, C // self.n_head
        qh = qh.view(B, T, nq, H, d).permute(0, 3, 1, 2, 4)
        kh = kh.view(B, T, nkv, H, d).permute(0, 3, 1, 2, 4)
        vh = vh.view(B, T, nkv, H, d).permute(0, 3, 1, 2, 4)
        gh = gh.view(B, T, nq, H, d).permute(0, 3, 1, 2, 4)
        attn = torch.einsum("bhtqc,bhtkc->bhtqk", qh, kh) * self.scale
        attn = attn.masked_fill(~attn_mask[None, None], float("-inf"))
        invalid_q = ~torch.any(attn_mask, dim=-1)
        attn[:, :, invalid_q, :] = 0.0
        attn = F.softmax(attn, dim=-1)
        out = (torch.einsum("bhtqk,bhtkd->bhtqd", attn, vh) * gh).permute(0, 2, 3, 1, 4).reshape(B, T, nq, C)
        return self.to_out(out)


class RefDowncast(nn.Module):
    def __init__(self, c_atom: int, c_token: int, c_s: int | None = None):
        super().__init__()
        self.gca = RefGCA(c_query=c_token, c_kv=c_atom, c_model=128, n_head=4)
        self.process_s = nn.Sequential(rmsnorm(c_s), linear_no_bias(c_s, c_token)) if c_s is not None else None

    def forward(self, Q_L: torch.Tensor, A_I: torch.Tensor, S_I: torch.Tensor | None, tok_idx: torch.Tensor) -> torch.Tensor:
        valid_mask = build_valid_mask(tok_idx)
        squeeze = Q_L.ndim == 2
        if squeeze:
            Q_L = Q_L.unsqueeze(0)
            A_I = A_I.unsqueeze(0)
            if S_I is not None:
                S_I = S_I.unsqueeze(0)
        Q_IA = ungroup_atoms(Q_L, valid_mask)
        A_I = A_I + self.gca(A_I.unsqueeze(-2), Q_IA, valid_mask.unsqueeze(-2)).squeeze(-2)
        if self.process_s is not None and S_I is not None:
            A_I = A_I + self.process_s(S_I)
        return A_I.squeeze(0) if squeeze else A_I


class RefUpcast(nn.Module):
    def __init__(self, c_token: int = 768, c_atom: int = 128, n_split: int = 3):
        super().__init__()
        self.n_split = n_split
        self.gca = RefGCA(c_query=c_atom, c_kv=c_token // n_split, c_model=128, n_head=4)

    def forward(self, Q_L: torch.Tensor, A_I: torch.Tensor, tok_idx: torch.Tensor) -> torch.Tensor:
        valid_mask = build_valid_mask(tok_idx)
        Q_IA = ungroup_atoms(Q_L, valid_mask)
        B, I, C = A_I.shape
        A_sp = A_I.view(B, I, self.n_split, C // self.n_split)
        attn_mask = valid_mask[:, :, None].expand(-1, -1, self.n_split)
        Q_IA = Q_IA + self.gca(Q_IA, A_sp, attn_mask)
        return group_atoms(Q_IA, valid_mask)


class RefLocalAttnPairBias(nn.Module):
    def __init__(self, c_a: int, c_s: int, c_pair: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.c = c_a
        self.ada_ln_1 = RefAdaLN(c_a, c_s)
        self.to_q = linear_no_bias(c_a, c_a)
        self.to_k = linear_no_bias(c_a, c_a)
        self.to_v = linear_no_bias(c_a, c_a)
        self.to_b = linear_no_bias(c_pair, n_head)
        self.to_g = nn.Sequential(linear_no_bias(c_a, c_a), nn.Sigmoid())
        self.ln_q = rmsnorm(c_a)
        self.ln_k = rmsnorm(c_a)
        self.to_o = linear_no_bias(c_a, c_a)
        self.linear_output_project = nn.Sequential(nn.Linear(c_s, c_a), nn.Sigmoid())

    def forward(self, Q_L: torch.Tensor, C_L: torch.Tensor, P_LL: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        h = self.ada_ln_1(Q_L, C_L)
        q = self.ln_q(self.to_q(h))
        k = self.ln_k(self.to_k(h))
        v = self.to_v(h)
        g = self.to_g(h)
        b = self.to_b(P_LL)

        D, L, c = q.shape
        H, d = self.n_head, c // self.n_head
        K_n = indices.shape[-1]
        batch_idx = torch.arange(D, device=q.device).view(-1, 1, 1)
        query_idx = torch.arange(L, device=q.device).view(1, L, 1).expand(D, -1, K_n)
        K_g = k[batch_idx, indices].reshape(D, L, K_n, H, d).permute(0, 3, 1, 2, 4)
        V_g = v[batch_idx, indices].reshape(D, L, K_n, H, d).permute(0, 3, 1, 2, 4)
        B_g = (b[query_idx, indices, :] if b.ndim == 3 else b[batch_idx, query_idx, indices, :]).permute(0, 3, 1, 2)
        Q_h = q.reshape(D, L, H, d).permute(0, 2, 1, 3)
        G_h = g.reshape(D, L, H, d).permute(0, 2, 1, 3)

        attn = torch.einsum("...ld,...lkd->...lk", Q_h, K_g) / math.sqrt(d) + B_g
        attn = torch.softmax(attn, dim=-1)
        out = (torch.einsum("...ij,...ijc->...ic", attn, V_g) * G_h).permute(0, 2, 1, 3).reshape(D, L, c)
        return self.linear_output_project(C_L) * self.to_o(out)


class RefLocalBlock(nn.Module):
    def __init__(self, c_atom: int, c_s: int, c_pair: int, n_head: int):
        super().__init__()
        self.attention_pair_bias = RefLocalAttnPairBias(c_atom, c_s, c_pair, n_head)
        self.transition_block = RefCondTransition(c_atom, c_s, n=2)

    def forward(self, Q_L: torch.Tensor, C_L: torch.Tensor, P_LL: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        Q_L = Q_L + self.attention_pair_bias(Q_L, C_L, P_LL, indices)
        Q_L = Q_L + self.transition_block(Q_L, C_L)
        return Q_L


class RefOneDFeatureEmbedder(nn.Module):
    def __init__(self, features: dict[str, int], out_c: int):
        super().__init__()
        self.features = features
        self.embedders = nn.ModuleDict({k: linear_no_bias(v, out_c) for k, v in features.items()})

    def forward(self, f: dict[str, torch.Tensor], L: int) -> torch.Tensor:
        out = None
        for k in self.features:
            val = self.embedders[k](collapse(f[k].float(), L))
            out = val if out is None else (out + val)
        return out


class RefPositionPairDistEmbedder(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.process_inverse_dist = linear_no_bias(1, c)
        self.process_valid_mask = linear_no_bias(1, c)

    def forward(self, pos: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        D = pos.unsqueeze(-2) - pos.unsqueeze(-3)
        norm = torch.clamp(torch.linalg.norm(D, dim=-1, keepdim=True) ** 2, min=1e-6)
        inv_dist = 1.0 / (1.0 + norm)
        P = self.process_inverse_dist(inv_dist) * valid_mask
        return P + self.process_valid_mask(valid_mask.to(P.dtype)) * valid_mask


class RefSinusoidalDistEmbed(nn.Module):
    def __init__(self, c: int = 16, n_freqs: int = 32):
        super().__init__()
        self.n_freqs = n_freqs
        self.output_proj = linear_no_bias(2 * n_freqs, c)
        self.process_valid_mask = linear_no_bias(1, c)

    def forward(self, pos: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        dist = torch.linalg.norm(pos.unsqueeze(-2) - pos.unsqueeze(-3), dim=-1)
        freq = torch.exp(-math.log(10000.0) * torch.arange(0, self.n_freqs, dtype=torch.float32, device=pos.device) / self.n_freqs)
        ang = dist.unsqueeze(-1) * freq
        sc = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        P = self.output_proj(sc) * valid_mask
        return P + self.process_valid_mask(valid_mask.to(P.dtype)) * valid_mask


class RefRPE(nn.Module):
    def __init__(self, r_max: int = 32, s_max: int = 2, c_z: int = 128):
        super().__init__()
        self.r_max = r_max
        self.s_max = s_max
        self.num_bins = 2 * r_max + 3
        self.linear = linear_no_bias(2 * self.num_bins + (2 * s_max + 2) + 1, c_z)

    def forward(self, f: dict[str, torch.Tensor]) -> torch.Tensor:
        same_ch = f["asym_id"].unsqueeze(-1) == f["asym_id"].unsqueeze(-2)
        same_ent = f["entity_id"].unsqueeze(-1) == f["entity_id"].unsqueeze(-2)
        res_off = f["residue_index"].unsqueeze(-1) - f["residue_index"].unsqueeze(-2)
        d_res = torch.where(same_ch, torch.clip(res_off + self.r_max, 0, 2 * self.r_max), 2 * self.r_max + 1)
        same_res = f["residue_index"].unsqueeze(-1) == f["residue_index"].unsqueeze(-2)
        tok_off = f["token_index"].unsqueeze(-1) - f["token_index"].unsqueeze(-2) + self.r_max
        d_tok = torch.where(same_ch & same_res, torch.clip(tok_off, 0, 2 * self.r_max), 2 * self.r_max + 1)
        d_ch = torch.where(same_ent, torch.clip(f["sym_id"].unsqueeze(-1) - f["sym_id"].unsqueeze(-2) + self.s_max, 0, 2 * self.s_max), 2 * self.s_max + 1)
        um = f["unindexing_pair_mask"]
        d_res = d_res.clone()
        d_tok = d_tok.clone()
        d_res[um] = self.num_bins - 1
        d_tok[um] = self.num_bins - 1
        feats = torch.cat([
            F.one_hot(d_res.long(), self.num_bins),
            F.one_hot(d_tok.long(), self.num_bins),
            same_ent.unsqueeze(-1).long(),
            F.one_hot(d_ch.long(), 2 * self.s_max + 2),
        ], dim=-1).float()
        return self.linear(feats)


class RefTokenInitializer(nn.Module):
    def __init__(self):
        super().__init__()
        tok_feats = {"ref_motif_token_type": 3, "restype": 32, "ref_plddt": 1, "is_non_loopy": 1}
        atom_feats = {
            "ref_atom_name_chars": 256, "ref_element": 128, "ref_charge": 1, "ref_mask": 1,
            "ref_is_motif_atom_with_fixed_coord": 1, "ref_is_motif_atom_unindexed": 1,
            "has_zero_occupancy": 1, "ref_pos": 3, "ref_atomwise_rasa": 3,
            "active_donor": 1, "active_acceptor": 1, "is_atom_level_hotspot": 1,
        }
        self.atom_1d_embedder_1 = RefOneDFeatureEmbedder(atom_feats, 384)
        self.atom_1d_embedder_2 = RefOneDFeatureEmbedder(atom_feats, 128)
        self.token_1d_embedder = RefOneDFeatureEmbedder(tok_feats, 384)
        self.downcast_atom = RefDowncast(384, 384, None)
        self.transition_post_token = RefTransition(384, 2)
        self.transition_post_atom = RefTransition(384, 2)
        self.process_s_init = nn.Sequential(rmsnorm(384), linear_no_bias(384, 384))
        self.to_z_init_i = linear_no_bias(384, 128)
        self.to_z_init_j = linear_no_bias(384, 128)
        self.relative_position_encoding = RefRPE(32, 2, 128)
        self.relative_position_encoding2 = RefRPE(32, 2, 128)
        self.process_token_bonds = linear_no_bias(1, 128)
        self.process_z_init = nn.Sequential(rmsnorm(256), linear_no_bias(256, 128))
        self.transition_1 = nn.ModuleList([RefTransition(128, 2), RefTransition(128, 2)])
        self.ref_pos_embedder_tok = RefPositionPairDistEmbedder(128)
        self.transformer_stack = nn.ModuleList([RefPairformerBlock(384, 128) for _ in range(2)])
        self.process_s_trunk = nn.Sequential(rmsnorm(384), linear_no_bias(384, 128))
        self.process_single_l = nn.Sequential(nn.ReLU(), linear_no_bias(128, 16))
        self.process_single_m = nn.Sequential(nn.ReLU(), linear_no_bias(128, 16))
        self.process_z = nn.Sequential(rmsnorm(128), linear_no_bias(128, 16))
        self.motif_pos_embedder = RefSinusoidalDistEmbed(16, 32)
        self.ref_pos_embedder = RefPositionPairDistEmbedder(16)
        self.pair_mlp = nn.Sequential(
            nn.ReLU(), linear_no_bias(16, 16),
            nn.ReLU(), linear_no_bias(16, 16),
            nn.ReLU(), linear_no_bias(16, 16),
        )
        self.process_pll = linear_no_bias(16, 16)
        self.project_pll = linear_no_bias(16, 128)

    def forward(self, f: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        tok_idx = f["atom_to_token_map"]
        L = len(tok_idx)
        I = len(f["restype"])
        S_I = self.token_1d_embedder(f, I)
        S_I = S_I + self.transition_post_token(S_I)
        S_I = self.downcast_atom(self.atom_1d_embedder_1(f, L), S_I, None, tok_idx)
        S_I = S_I + self.transition_post_atom(S_I)
        S_I = self.process_s_init(S_I)

        Z = self.to_z_init_i(S_I).unsqueeze(-3) + self.to_z_init_j(S_I).unsqueeze(-2)
        Z = Z + self.relative_position_encoding(f)
        Z = Z + self.process_token_bonds(f["token_bonds"].unsqueeze(-1).float())
        tid = f["ref_space_uid"][f["is_ca"]]
        Z = Z + self.ref_pos_embedder_tok(f["ref_pos"][f["is_ca"]], (tid.unsqueeze(-1) == tid.unsqueeze(-2)).unsqueeze(-1))
        for blk in self.transformer_stack:
            S_I, Z = blk(S_I, Z)
        Z = self.process_z_init(torch.cat([Z, self.relative_position_encoding2(f)], dim=-1))
        for b in range(2):
            Z = Z + self.transition_1[b](Z)

        Q_L_init = self.atom_1d_embedder_2(f, L)
        C_L = Q_L_init + self.process_s_trunk(S_I)[tok_idx]

        vm_m = (f["is_motif_atom_with_fixed_coord"].unsqueeze(-1) & f["is_motif_atom_with_fixed_coord"].unsqueeze(-2)).unsqueeze(-1)
        P_LL = self.motif_pos_embedder(f["motif_pos"], vm_m)
        same_uid = (f["ref_space_uid"].unsqueeze(-1) == f["ref_space_uid"].unsqueeze(-2)).unsqueeze(-1)
        has_seq = (f["is_motif_atom_with_fixed_seq"].unsqueeze(-1) & f["is_motif_atom_with_fixed_seq"].unsqueeze(-2)).unsqueeze(-1)
        P_LL = P_LL + self.ref_pos_embedder(f["ref_pos"], same_uid & has_seq)
        P_LL = P_LL + self.process_single_l(C_L).unsqueeze(-2) + self.process_single_m(C_L).unsqueeze(-3)
        P_LL = P_LL + self.process_z(Z)[tok_idx][:, tok_idx]
        P_LL = P_LL + self.pair_mlp(P_LL)
        pooled = pairwise_mean_pool(self.process_pll(P_LL).unsqueeze(0), tok_idx, I).squeeze(0)
        Z = Z + self.project_pll(pooled)
        return {"S_I": S_I, "Z_II": Z, "Q_L_init": Q_L_init, "C_L": C_L, "P_LL": P_LL}


class RefFourierEmbedding(nn.Module):
    def __init__(self, c: int = 256):
        super().__init__()
        self.register_buffer("w", torch.zeros(c))
        self.register_buffer("b", torch.zeros(c))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return torch.cos(2.0 * math.pi * (t[..., None] * self.w + self.b))


class RefLinearEmbedWithPool(nn.Module):
    def __init__(self, c_token: int = 768):
        super().__init__()
        self.linear = linear_no_bias(3, c_token)

    def forward(self, R_L: torch.Tensor, tok_idx: torch.Tensor, I: int) -> torch.Tensor:
        return scatter_mean_ref(self.linear(R_L), tok_idx, I)


class RefDiffusionTokenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.transition_1 = nn.ModuleList([RefTransition(384, 2), RefTransition(384, 2)])
        self.process_z = nn.Sequential(rmsnorm(258), linear_no_bias(258, 128))
        self.transition_2 = nn.ModuleList([RefTransition(128, 2), RefTransition(128, 2)])
        self.pairformer_stack = nn.ModuleList([RefPairformerBlock(384, 128) for _ in range(2)])

    def forward(self, f: dict[str, torch.Tensor], R_L: torch.Tensor, D_II_self: torch.Tensor | None,
                S_init_I: torch.Tensor, Z_init_II: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = R_L.shape[0]
        S_I = S_init_I
        for b in range(2):
            S_I = S_I + self.transition_1[b](S_I)
        Z_II = Z_init_II.unsqueeze(0).expand(B, -1, -1, -1)
        D_LL = bucketize_scaled_distogram(R_L[..., f["is_ca"], :], 1.0, 30.0, 16.0, 65)
        if D_II_self is None:
            D_II_self = torch.zeros(Z_II.shape[:-1] + (65,), dtype=Z_II.dtype, device=Z_II.device)
        Z_II = self.process_z(torch.cat([Z_II, D_LL, D_II_self], dim=-1))
        for b in range(2):
            Z_II = Z_II + self.transition_2[b](Z_II)
        for blk in self.pairformer_stack:
            S_I, Z_II = blk(S_I, Z_II)
        return S_I, Z_II


class RefLocalAtomTransformer(nn.Module):
    def __init__(self, n_blocks: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList([RefLocalBlock(128, 128, 16, 4) for _ in range(n_blocks)])

    def forward(self, Q_L: torch.Tensor, C_L: torch.Tensor, P_LL: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            Q_L = blk(Q_L, C_L, P_LL, indices)
        return Q_L


class RefLocalTokenTransformer(nn.Module):
    def __init__(self, n_block: int = 18):
        super().__init__()
        self.blocks = nn.ModuleList([RefLocalBlock(768, 384, 128, 16) for _ in range(n_block)])

    def forward(self, A_I: torch.Tensor, S_I: torch.Tensor, Z_II: torch.Tensor,
                f: dict[str, torch.Tensor], X_ca: torch.Tensor) -> torch.Tensor:
        indices = create_attention_indices(f, 128, 32, X_ca, tok_idx=torch.arange(A_I.shape[1], device=A_I.device))
        for blk in self.blocks:
            A_I = blk(A_I, S_I, Z_II, indices)
        return A_I


class RefStreamingDecoder(nn.Module):
    def __init__(self, n_blocks: int = 3):
        super().__init__()
        self.upcast = nn.ModuleList([RefUpcast(768, 128, 3) for _ in range(n_blocks)])
        self.atom_transformer = nn.ModuleList([RefLocalBlock(128, 128, 16, 4) for _ in range(n_blocks)])
        self.downcast = RefDowncast(128, 768, 384)

    def forward(self, A_I: torch.Tensor, S_I: torch.Tensor, Q_L: torch.Tensor, C_L: torch.Tensor,
                P_LL: torch.Tensor, tok_idx: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for i in range(len(self.upcast)):
            Q_L = self.upcast[i](Q_L, A_I, tok_idx)
            Q_L = self.atom_transformer[i](Q_L, C_L, P_LL, indices)
        A_I = self.downcast(Q_L, A_I, S_I, tok_idx)
        return A_I, Q_L


class RefSequenceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("valid_out_mask", torch.ones(32, dtype=torch.bool))
        self.linear = nn.Linear(768, 32)

    def forward(self, A_I: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.linear(A_I)
        probs = F.softmax(logits, dim=-1) * self.valid_out_mask[None, None, :].to(logits.dtype)
        probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-8)
        return logits, probs.argmax(dim=-1)


class RefDiffusionModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.sigma_data = 16.0
        self.process_r = linear_no_bias(3, 128)
        self.to_r_update = nn.Sequential(rmsnorm(128), linear_no_bias(128, 3))
        self.sequence_head = RefSequenceHead()
        self.fourier_embedding = nn.ModuleList([RefFourierEmbedding(256), RefFourierEmbedding(256)])
        self.process_n = nn.ModuleList([
            nn.Sequential(rmsnorm(256), linear_no_bias(256, 128)),
            nn.Sequential(rmsnorm(256), linear_no_bias(256, 384)),
        ])
        self.downcast_c = RefDowncast(128, 384, None)
        self.downcast_q = RefDowncast(128, 768, 384)
        self.process_a = RefLinearEmbedWithPool(768)
        self.process_c = nn.Sequential(rmsnorm(128), linear_no_bias(128, 128))
        self.encoder = RefLocalAtomTransformer(3)
        self.diffusion_token_encoder = RefDiffusionTokenEncoder()
        self.diffusion_transformer = RefLocalTokenTransformer(18)
        self.decoder = RefStreamingDecoder(3)

    def process_time_(self, t_L: torch.Tensor, idx: int) -> torch.Tensor:
        out = self.process_n[idx](self.fourier_embedding[idx](0.25 * torch.log(torch.clamp(t_L, min=1e-20) / self.sigma_data)))
        return out * (t_L > 0).float()[..., None]

    def forward(self, X_noisy_L: torch.Tensor, t: torch.Tensor, f: dict[str, torch.Tensor],
                init_out: dict[str, torch.Tensor], n_recycle: int = 2) -> dict[str, torch.Tensor]:
        tok_idx = f["atom_to_token_map"]
        L = len(tok_idx)
        I = int(tok_idx.max().item()) + 1
        attn_indices = create_attention_indices(f, 128, 2, X_noisy_L)

        t_L = t.unsqueeze(-1).expand(-1, L) * (~f["is_motif_atom_with_fixed_coord"]).float().unsqueeze(0)
        t_I = t.unsqueeze(-1).expand(-1, I) * (~f["is_motif_token_with_fully_fixed_coord"]).float().unsqueeze(0)

        R_L_uniform = X_noisy_L / torch.sqrt(t[:, None, None] ** 2 + self.sigma_data ** 2)
        R_noisy_L = X_noisy_L / torch.sqrt(t_L[:, :, None] ** 2 + self.sigma_data ** 2)

        A_I = self.process_a(R_noisy_L, tok_idx, I)
        S_I = self.downcast_c(init_out["C_L"], init_out["S_I"], None, tok_idx)
        Q_L = init_out["Q_L_init"].unsqueeze(0) + self.process_r(R_noisy_L)
        C_L = init_out["C_L"].unsqueeze(0) + self.process_time_(t_L, 0)
        S_I = S_I.unsqueeze(0) + self.process_time_(t_I, 1)
        C_L = C_L + self.process_c(C_L)

        Q_L = self.encoder(Q_L, C_L, init_out["P_LL"], attn_indices)
        A_I = self.downcast_q(Q_L, A_I, S_I, tok_idx)

        D_II_self = None
        X_L_self = None
        X_out_L = None
        seq_logits = None
        seq_indices = None
        for _ in range(n_recycle):
            S_r, Z_r = self.diffusion_token_encoder(f, R_L_uniform, D_II_self, S_I, init_out["Z_II"])
            X_ca = X_noisy_L[..., f["is_ca"], :] if X_L_self is None else X_L_self[..., f["is_ca"], :]
            A_r = self.diffusion_transformer(A_I, S_r, Z_r, f, X_ca)
            A_r, Q_r = self.decoder(A_r, S_r, Q_L, C_L, init_out["P_LL"], tok_idx, attn_indices)
            R_upd = self.to_r_update(Q_r)
            s2 = self.sigma_data ** 2
            tl = t_L[:, :, None]
            X_out_L = (s2 / (s2 + tl ** 2)) * X_noisy_L + (self.sigma_data * tl / torch.sqrt(s2 + tl ** 2)) * R_upd
            seq_logits, seq_indices = self.sequence_head(A_r)
            D_II_self = bucketize_scaled_distogram(X_out_L[..., f["is_ca"], :], 1.0, 30.0, 1.0, 65)
            X_L_self = X_out_L

        return {"X_L": X_out_L, "sequence_logits_I": seq_logits, "sequence_indices_I": seq_indices}


class RefRFD3(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("use_rmsnorm", torch.tensor(True))
        self.token_initializer = RefTokenInitializer()
        self.diffusion_module = RefDiffusionModule()

    @classmethod
    def from_checkpoint(cls, ckpt_path: str) -> "RefRFD3":
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        shadow = {k[len("shadow."):]: v for k, v in sd.items() if k.startswith("shadow.")}
        model = cls()
        model.load_state_dict(shadow, strict=True)
        model.eval()
        return model


# ============================================================================
# Synthetic Realistic Fixture Builders & Rollout Oracle
# ============================================================================

def encode_atom_name(name: str) -> np.ndarray:
    out = np.zeros(256, dtype=np.float32)
    s = (name[:4]).ljust(4)
    for i, ch in enumerate(s):
        code = max(0, min(63, ord(ch) - 32))
        out[i * 64 + code] = 1.0
    return out


def build_base_feature_dict(
    I: int,
    atoms_per_tok: list[int],
    asym_id: list[int],
    entity_id: list[int],
    residue_index: list[int],
    sym_id: list[int],
    fixed_tokens: set[int],
    hotspot_tokens: set[int],
    with_rasa_hbond: bool = False,
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    L = sum(atoms_per_tok)
    tok_idx = []
    for t, cnt in enumerate(atoms_per_tok):
        tok_idx.extend([t] * cnt)
    tok_idx_arr = np.array(tok_idx, dtype=np.int32)

    ref_motif_token_type = np.zeros((I, 3), dtype=np.float32)
    restype = np.zeros((I, 32), dtype=np.float32)
    is_fixed_tok = np.zeros(I, dtype=bool)
    for t in range(I):
        if t in fixed_tokens:
            ref_motif_token_type[t, 1] = 1.0
            restype[t, int(rng.integers(0, 20))] = 1.0
            is_fixed_tok[t] = True
        else:
            ref_motif_token_type[t, 0] = 1.0
            restype[t, 20] = 1.0  # UNK

    atom_names_14 = ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "CZ", "O1", "O2", "N1", "N2", "S1"]
    ref_chars = np.zeros((L, 256), dtype=np.float32)
    ref_elem = np.zeros((L, 128), dtype=np.float32)
    ref_pos = np.zeros((L, 3), dtype=np.float32)
    motif_pos = np.zeros((L, 3), dtype=np.float32)
    ref_rasa = np.zeros((L, 3), dtype=np.float32)
    active_donor = np.zeros(L, dtype=np.float32)
    active_acceptor = np.zeros(L, dtype=np.float32)
    hotspot = np.zeros(L, dtype=np.float32)
    is_ca = np.zeros(L, dtype=bool)
    is_fixed_atom = np.zeros(L, dtype=bool)
    is_fixed_seq = np.zeros(L, dtype=bool)

    cursor = 0
    for t, cnt in enumerate(atoms_per_tok):
        base_xyz = np.array([t * 3.8, math.sin(t * 0.5) * 4.0, math.cos(t * 0.5) * 4.0], dtype=np.float32)
        for a in range(cnt):
            l = cursor + a
            aname = "CA" if cnt == 1 else atom_names_14[a % len(atom_names_14)]
            ref_chars[l] = encode_atom_name(aname)
            z = 7 if aname.startswith("N") else (8 if aname.startswith("O") else (16 if aname.startswith("S") else 6))
            ref_elem[l, z] = 1.0
            if (cnt == 1 and a == 0) or (cnt > 1 and a == 1):
                is_ca[l] = True
            if t in fixed_tokens:
                is_fixed_atom[l] = True
                is_fixed_seq[l] = True
                xyz = base_xyz + rng.normal(0.0, 0.8, size=3).astype(np.float32)
                ref_pos[l] = xyz
                motif_pos[l] = xyz
                if t in hotspot_tokens:
                    hotspot[l] = 1.0
                if with_rasa_hbond:
                    ref_rasa[l] = np.array([0.2, 0.5, 0.3], dtype=np.float32)
                    if aname.startswith("N"):
                        active_donor[l] = 1.0
                    if aname.startswith("O"):
                        active_acceptor[l] = 1.0
        cursor += cnt

    token_bonds = np.zeros((I, I), dtype=np.float32)
    for i in range(I - 1):
        if asym_id[i] == asym_id[i + 1]:
            token_bonds[i, i + 1] = 1.0
            token_bonds[i + 1, i] = 1.0

    return {
        "ref_motif_token_type": torch.from_numpy(ref_motif_token_type),
        "restype": torch.from_numpy(restype),
        "ref_plddt": torch.zeros(I, dtype=torch.float32),
        "is_non_loopy": torch.zeros(I, dtype=torch.float32),
        "asym_id": torch.tensor(asym_id, dtype=torch.int32),
        "entity_id": torch.tensor(entity_id, dtype=torch.int32),
        "residue_index": torch.tensor(residue_index, dtype=torch.int32),
        "token_index": torch.arange(I, dtype=torch.int32),
        "sym_id": torch.tensor(sym_id, dtype=torch.int32),
        "unindexing_pair_mask": torch.zeros((I, I), dtype=torch.bool),
        "token_bonds": torch.from_numpy(token_bonds),
        "is_motif_token_with_fully_fixed_coord": torch.from_numpy(is_fixed_tok),
        "is_motif_token_unindexed": torch.zeros(I, dtype=torch.bool),
        "ref_atom_name_chars": torch.from_numpy(ref_chars),
        "ref_element": torch.from_numpy(ref_elem),
        "ref_charge": torch.zeros(L, dtype=torch.float32),
        "ref_mask": torch.ones(L, dtype=torch.float32),
        "ref_is_motif_atom_with_fixed_coord": torch.from_numpy(is_fixed_atom.astype(np.float32)),
        "ref_is_motif_atom_unindexed": torch.zeros(L, dtype=torch.float32),
        "has_zero_occupancy": torch.zeros(L, dtype=torch.float32),
        "ref_pos": torch.from_numpy(ref_pos),
        "ref_atomwise_rasa": torch.from_numpy(ref_rasa),
        "active_donor": torch.from_numpy(active_donor),
        "active_acceptor": torch.from_numpy(active_acceptor),
        "is_atom_level_hotspot": torch.from_numpy(hotspot),
        "atom_to_token_map": torch.from_numpy(tok_idx_arr),
        "ref_space_uid": torch.from_numpy(tok_idx_arr.copy()),
        "is_ca": torch.from_numpy(is_ca),
        "is_motif_atom_with_fixed_coord": torch.from_numpy(is_fixed_atom),
        "is_motif_atom_with_fixed_seq": torch.from_numpy(is_fixed_seq),
        "is_motif_atom_unindexed": torch.zeros(L, dtype=torch.bool),
        "motif_pos": torch.from_numpy(motif_pos),
        "coord_to_be_noised": torch.from_numpy(motif_pos.copy()),
    }


def apply_symmetry_ref(X_L: torch.Tensor, sym_meta: dict[str, Any]) -> torch.Tensor:
    sym_ent = sym_meta["sym_entity_id"]
    sym_tid = sym_meta["sym_transform_id"]
    is_asu = sym_meta["is_sym_asu"]
    R = sym_meta["transforms_R"]  # [n_sym, 3, 3]
    T = sym_meta["transforms_t"]  # [n_sym, 3]
    fixed = sym_ent == -1
    X = X_L.clone()
    X[:, ~fixed, :] = X[:, ~fixed, :] - X[:, ~fixed, :].mean(dim=1, keepdim=True)
    out = X.clone()
    for ent in torch.unique(sym_ent):
        if ent.item() == -1:
            continue
        emask = sym_ent == ent
        asu = X[:, is_asu & emask, :]
        for tid in torch.unique(sym_tid[emask]).tolist():
            sub = emask & (sym_tid == tid)
            out[:, sub, :] = torch.einsum("blc,cd->bld", asu, R[tid]) + T[tid]
    return out


def strip_f_ref(f: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in f.items()}
    for k in ("ref_atomwise_rasa", "active_donor", "active_acceptor"):
        out[k] = torch.zeros_like(out[k])
    return out


def write_bin(path: Path, arr: np.ndarray) -> None:
    np.ascontiguousarray(arr).tofile(path)


def save_fixture(
    model: RefRFD3,
    out_dir: Path,
    f: dict[str, torch.Tensor],
    step_ts: list[float],
    rollout_steps: int = 0,
    use_cfg: bool = False,
    cfg_scale: float = 1.5,
    sym_meta: dict[str, Any] | None = None,
    sym_step_frac: float = 0.9,
    seed: int = 42,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    I = int(f["restype"].shape[0])
    L = int(f["atom_to_token_map"].shape[0])

    # Write input feature binaries
    f32_keys = [
        "ref_motif_token_type", "restype", "ref_plddt", "is_non_loopy", "token_bonds",
        "ref_atom_name_chars", "ref_element", "ref_charge", "ref_mask",
        "ref_is_motif_atom_with_fixed_coord", "ref_is_motif_atom_unindexed",
        "has_zero_occupancy", "ref_pos", "ref_atomwise_rasa",
        "active_donor", "active_acceptor", "is_atom_level_hotspot",
        "motif_pos", "coord_to_be_noised",
    ]
    i32_keys = ["asym_id", "entity_id", "residue_index", "token_index", "sym_id", "atom_to_token_map", "ref_space_uid"]
    u8_keys = [
        "unindexing_pair_mask", "is_motif_token_with_fully_fixed_coord", "is_motif_token_unindexed",
        "is_ca", "is_motif_atom_with_fixed_coord", "is_motif_atom_with_fixed_seq", "is_motif_atom_unindexed",
    ]
    for k in f32_keys:
        write_bin(out_dir / f"{k}.bin", f[k].numpy().astype(np.float32))
    for k in i32_keys:
        write_bin(out_dir / f"{k}.bin", f[k].numpy().astype(np.int32))
    for k in u8_keys:
        write_bin(out_dir / f"{k}.bin", f[k].numpy().astype(np.uint8))

    if sym_meta is not None:
        write_bin(out_dir / "sym_transforms_R.bin", sym_meta["transforms_R"].numpy().astype(np.float32))
        write_bin(out_dir / "sym_transforms_t.bin", sym_meta["transforms_t"].numpy().astype(np.float32))
        write_bin(out_dir / "sym_entity_id.bin", sym_meta["sym_entity_id"].numpy().astype(np.int32))
        write_bin(out_dir / "sym_transform_id.bin", sym_meta["sym_transform_id"].numpy().astype(np.int32))
        write_bin(out_dir / "is_sym_asu.bin", sym_meta["is_sym_asu"].numpy().astype(np.uint8))

    meta: dict[str, Any] = {
        "I": I, "L": L, "B": 1, "n_recycle": 2,
        "step_ts": step_ts, "use_cfg": use_cfg, "cfg_scale": cfg_scale,
        "gamma_0": 0.8, "gamma_min": 1.0, "noise_scale": 1.003, "step_scale": 1.5,
        "has_symmetry": sym_meta is not None,
        "symmetry_id": sym_meta["id"] if sym_meta else "",
        "num_sym_transforms": int(sym_meta["transforms_R"].shape[0]) if sym_meta else 0,
        "sym_step_frac": sym_step_frac,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    with torch.no_grad():
        init_out = model.token_initializer(f)
        for k in ("S_I", "Z_II", "Q_L_init", "C_L", "P_LL"):
            write_bin(out_dir / f"ref_init_{k}.bin", init_out[k].numpy().astype(np.float32))

        rng = np.random.default_rng(seed)
        x_noisy = rng.normal(0.0, 12.0, size=(1, L, 3)).astype(np.float32)
        fixed_mask = f["is_motif_atom_with_fixed_coord"].numpy()
        x_noisy[0, fixed_mask] = f["motif_pos"].numpy()[fixed_mask]
        write_bin(out_dir / "step_X_noisy.bin", x_noisy)

        x_noisy_t = torch.from_numpy(x_noisy)
        for ti, t_val in enumerate(step_ts):
            sout = model.diffusion_module(x_noisy_t, torch.tensor([t_val], dtype=torch.float32), f, init_out, n_recycle=2)
            suf = "" if len(step_ts) == 1 else f"_{ti}"
            write_bin(out_dir / f"ref_step_X_out{suf}.bin", sout["X_L"].numpy().astype(np.float32))
            write_bin(out_dir / f"ref_step_seq_logits{suf}.bin", sout["sequence_logits_I"].numpy().astype(np.float32))
            write_bin(out_dir / f"ref_step_seq_indices{suf}.bin", sout["sequence_indices_I"].numpy().astype(np.int32))

        if rollout_steps > 0:
            # Build short AF3 schedule of rollout_steps + 1 points
            t_lin = np.linspace(0.0, 1.0, rollout_steps + 1)
            sched = (16.0 * (160.0 ** (1.0 / 7.0) + t_lin * ((4e-4) ** (1.0 / 7.0) - 160.0 ** (1.0 / 7.0))) ** 7).astype(np.float32)
            init_eps = rng.normal(0.0, 1.0, size=(1, L, 3)).astype(np.float32)
            step_eps = rng.normal(0.0, 1.0, size=(rollout_steps, 1, L, 3)).astype(np.float32)
            write_bin(out_dir / "rollout_schedule.bin", sched)
            write_bin(out_dir / "rollout_init_eps.bin", init_eps)
            write_bin(out_dir / "rollout_step_eps.bin", step_eps)

            f_ref = strip_f_ref(f) if use_cfg else None
            init_ref = model.token_initializer(f_ref) if use_cfg else None

            X_L = f["coord_to_be_noised"].unsqueeze(0).clone()
            eps0 = torch.from_numpy(init_eps) * float(sched[0])
            eps0[:, f["is_motif_atom_with_fixed_coord"], :] = 0.0
            X_L = X_L + eps0
            if sym_meta is not None:
                X_L = apply_symmetry_ref(X_L, sym_meta)

            sym_stop = int(math.floor(rollout_steps * sym_step_frac))
            last_out = None
            for s in range(rollout_steps):
                c_tm1, c_t = float(sched[s]), float(sched[s + 1])
                gamma = 0.8 if c_t > 1.0 else 0.0
                t_hat = c_tm1 * (gamma + 1.0)
                sigma_eps = 1.003 * math.sqrt(max(0.0, t_hat * t_hat - c_tm1 * c_tm1))
                eps = torch.from_numpy(step_eps[s]) * sigma_eps
                eps[:, f["is_motif_atom_with_fixed_coord"], :] = 0.0
                X_noisy = X_L + eps
                if sym_meta is not None and s < sym_stop:
                    X_noisy = apply_symmetry_ref(X_noisy, sym_meta)
                outs = model.diffusion_module(X_noisy, torch.tensor([t_hat], dtype=torch.float32), f, init_out, n_recycle=2)
                delta = (X_noisy - outs["X_L"]) / t_hat
                if use_cfg:
                    outs_ref = model.diffusion_module(X_noisy, torch.tensor([t_hat], dtype=torch.float32), f_ref, init_ref, n_recycle=2)
                    delta_ref = (X_noisy - outs_ref["X_L"]) / t_hat
                    delta = delta + (cfg_scale - 1.0) * (delta - delta_ref)
                X_L = X_noisy + 1.5 * (c_t - t_hat) * delta
                if sym_meta is not None and s < sym_stop:
                    X_L = apply_symmetry_ref(X_L, sym_meta)
                last_out = outs

            write_bin(out_dir / "ref_rollout_X_out.bin", X_L.numpy().astype(np.float32))
            write_bin(out_dir / "ref_rollout_seq_logits.bin", last_out["sequence_logits_I"].numpy().astype(np.float32))
            write_bin(out_dir / "ref_rollout_seq_indices.bin", last_out["sequence_indices_I"].numpy().astype(np.int32))


def generate_all_fixtures(ckpt_path: str, fixture_root: Path) -> None:
    t0 = time.time()
    print(f"[oracle_rfd3] Loading RefRFD3 FP32 from {ckpt_path} ...")
    model = RefRFD3.from_checkpoint(ckpt_path)
    print(f"[oracle_rfd3] Loaded all 808 keys (strict=True) in {time.time() - t0:.1f}s")

    # 1. Unconditional monomer (I=24, L=336 > 128 -> exercises sparse K=128 atom attention!)
    print("[oracle_rfd3] Generating fixture 1: uncond_monomer (I=24, L=336) ...")
    f1 = build_base_feature_dict(
        I=24, atoms_per_tok=[14] * 24,
        asym_id=[0] * 24, entity_id=[0] * 24, residue_index=list(range(24)), sym_id=[0] * 24,
        fixed_tokens=set(), hotspot_tokens=set(), seed=101,
    )
    save_fixture(model, fixture_root / "uncond_monomer", f1, step_ts=[16.0, 1.0], rollout_steps=4, seed=101)

    # 2. Binder + fixed target motif + hotspots + RASA + H-bond + CFG=1.5 (I=24, L=240)
    print("[oracle_rfd3] Generating fixture 2: binder_motif_hotspot (I=24, L=240, CFG=1.5) ...")
    atoms2 = [6] * 12 + [14] * 12
    f2 = build_base_feature_dict(
        I=24, atoms_per_tok=atoms2,
        asym_id=[0] * 12 + [1] * 12,
        entity_id=[0] * 12 + [1] * 12,
        residue_index=list(range(12)) + list(range(12)),
        sym_id=[0] * 24,
        fixed_tokens=set(range(12)),
        hotspot_tokens={2, 5, 8},
        with_rasa_hbond=True,
        seed=202,
    )
    save_fixture(model, fixture_root / "binder_motif_hotspot", f2, step_ts=[16.0], rollout_steps=3, use_cfg=True, cfg_scale=1.5, seed=202)

    # 3. C3 symmetric homotrimer (3 chains x 6 residues = I=18, L=252)
    print("[oracle_rfd3] Generating fixture 3: sym_c3 (I=18, L=252, C3 symmetry) ...")
    f3 = build_base_feature_dict(
        I=18, atoms_per_tok=[14] * 18,
        asym_id=[0] * 6 + [1] * 6 + [2] * 6,
        entity_id=[0] * 18,
        residue_index=list(range(6)) * 3,
        sym_id=[0] * 6 + [1] * 6 + [2] * 6,
        fixed_tokens=set(), hotspot_tokens=set(), seed=303,
    )
    mats = []
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        c, s = math.cos(ang), math.sin(ang)
        mats.append([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    sym_meta = {
        "id": "C3",
        "transforms_R": torch.tensor(mats, dtype=torch.float32),
        "transforms_t": torch.zeros((3, 3), dtype=torch.float32),
        "sym_entity_id": torch.zeros(252, dtype=torch.int32),
        "sym_transform_id": torch.tensor([0] * 84 + [1] * 84 + [2] * 84, dtype=torch.int32),
        "is_sym_asu": torch.tensor([True] * 84 + [False] * 168, dtype=torch.bool),
    }
    save_fixture(model, fixture_root / "sym_c3", f3, step_ts=[16.0], rollout_steps=4, sym_meta=sym_meta, sym_step_frac=1.0, seed=303)

    # 4. Large token count (I=140 > 128, L=140 CA-only) -> exercises LocalTokenTransformer sparse K_tok=128!
    print("[oracle_rfd3] Generating fixture 4: large_tok_local (I=140, L=140, K_tok=128) ...")
    f4 = build_base_feature_dict(
        I=140, atoms_per_tok=[1] * 140,
        asym_id=[0] * 140, entity_id=[0] * 140, residue_index=list(range(140)), sym_id=[0] * 140,
        fixed_tokens=set(), hotspot_tokens=set(), seed=404,
    )
    save_fixture(model, fixture_root / "large_tok_local", f4, step_ts=[16.0], rollout_steps=0, seed=404)
    print(f"[oracle_rfd3] All 4 fixtures generated in {time.time() - t0:.1f}s under {fixture_root}")


# ============================================================================
# GPU Verification Runner
# ============================================================================

def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    d = a.reshape(-1, 3) - b.reshape(-1, 3)
    return float(np.sqrt(np.mean(np.sum(d * d, axis=-1))))


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


def run_verify_fixture(
    binary: str,
    weights: str,
    fix_dir: Path,
    precision_flag: str,
    extra_flags: list[str],
    check_init: bool,
    step_rmsd_tol: float,
    rollout_rmsd_tol: float,
) -> dict[str, Any]:
    meta = json.loads((fix_dir / "meta.json").read_text())
    with tempfile.TemporaryDirectory(prefix="rfd3_v_") as td:
        out_dir = Path(td)
        cmd = [binary, "verify", "--weights", weights, "--fixture-dir", str(fix_dir),
               "--out-dir", str(out_dir), "--mode", "all", precision_flag] + extra_flags
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr}")

        res: dict[str, Any] = {"fixture": fix_dir.name, "flag": precision_flag, "extra": extra_flags, "elapsed_s": elapsed}

        if check_init:
            init_tol = 1e-4
            init_diffs = {}
            for k in ("S_I", "Z_II", "Q_L_init", "C_L", "P_LL"):
                ref = np.fromfile(fix_dir / f"ref_init_{k}.bin", dtype=np.float32)
                got = np.fromfile(out_dir / f"init_{k}.bin", dtype=np.float32)
                d = max_abs(ref, got)
                init_diffs[k] = d
                if d > init_tol:
                    raise AssertionError(f"[{fix_dir.name} {precision_flag}] init {k} max_abs={d:.3e} > {init_tol:.1e}")
            res["init_max_abs"] = init_diffs

        step_ts = meta["step_ts"]
        step_metrics = []
        for ti, tv in enumerate(step_ts):
            suf = "" if len(step_ts) == 1 else f"_{ti}"
            ref_x = np.fromfile(fix_dir / f"ref_step_X_out{suf}.bin", dtype=np.float32)
            got_x = np.fromfile(out_dir / f"step_X_out{suf}.bin", dtype=np.float32)
            ref_l = np.fromfile(fix_dir / f"ref_step_seq_logits{suf}.bin", dtype=np.float32)
            got_l = np.fromfile(out_dir / f"step_seq_logits{suf}.bin", dtype=np.float32)
            ref_i = np.fromfile(fix_dir / f"ref_step_seq_indices{suf}.bin", dtype=np.int32)
            got_i = np.fromfile(out_dir / f"step_seq_indices{suf}.bin", dtype=np.int32)
            r = rmsd(ref_x, got_x)
            c_out = 16.0 * float(tv) / math.sqrt(256.0 + float(tv) * float(tv))
            r_norm = r / max(c_out, 1e-6)
            x_cos = float(np.dot(ref_x.astype(np.float64), got_x.astype(np.float64)) / (
                np.linalg.norm(ref_x.astype(np.float64)) * np.linalg.norm(got_x.astype(np.float64)) + 1e-12
            ))
            lm = max_abs(ref_l, got_l)
            l_rel = lm / max(1.0, float(np.max(np.abs(ref_l))))
            l_cos = float(np.dot(ref_l.astype(np.float64), got_l.astype(np.float64)) / (
                np.linalg.norm(ref_l.astype(np.float64)) * np.linalg.norm(got_l.astype(np.float64)) + 1e-12
            ))
            argmax_acc = float(np.mean(ref_i == got_i))
            step_metrics.append({
                "t": tv, "rmsd_A": r, "r_update_rmsd": r_norm, "x_cos": x_cos,
                "seq_logits_max_abs": lm, "seq_logits_rel": l_rel,
                "seq_logits_cos": l_cos, "seq_argmax_acc": argmax_acc,
            })
            if precision_flag == "--exact":
                if r > step_rmsd_tol:
                    raise AssertionError(f"[{fix_dir.name} {precision_flag}] step t={tv} rmsd={r:.4e} A > {step_rmsd_tol:.1e}")
                if l_rel > 1e-4 or l_cos < 0.999999 or argmax_acc < 1.0:
                    raise AssertionError(
                        f"[{fix_dir.name} {precision_flag}] step t={tv} seq_logits rel={l_rel:.3e} cos={l_cos:.7f} acc={argmax_acc:.3f}"
                    )
            else:
                if r_norm > step_rmsd_tol or x_cos < 0.995:
                    raise AssertionError(
                        f"[{fix_dir.name} {precision_flag}] step t={tv} r_update_rmsd={r_norm:.4e} (rmsd={r:.4e} A) x_cos={x_cos:.6f}"
                    )
        res["steps"] = step_metrics

        if (fix_dir / "ref_rollout_X_out.bin").exists():
            ref_rx = np.fromfile(fix_dir / "ref_rollout_X_out.bin", dtype=np.float32)
            got_rx = np.fromfile(out_dir / "rollout_X_out.bin", dtype=np.float32)
            rr = rmsd(ref_rx, got_rx)
            rcos = float(np.dot(ref_rx.astype(np.float64), got_rx.astype(np.float64)) / (
                np.linalg.norm(ref_rx.astype(np.float64)) * np.linalg.norm(got_rx.astype(np.float64)) + 1e-12
            ))
            res["rollout_rmsd_A"] = rr
            res["rollout_cos"] = rcos
            if precision_flag == "--exact":
                if rr > rollout_rmsd_tol:
                    raise AssertionError(f"[{fix_dir.name} {precision_flag}] rollout rmsd={rr:.4e} A > {rollout_rmsd_tol:.1e}")
            else:
                if rr > rollout_rmsd_tol or rcos < 0.99:
                    raise AssertionError(
                        f"[{fix_dir.name} {precision_flag}] rollout rmsd={rr:.4e} A cos={rcos:.6f} (tol={rollout_rmsd_tol:.1f} A, cos>=0.99)"
                    )

            # Verify C3 symmetry equivariance directly on output coordinates
            if meta.get("has_symmetry") and meta.get("symmetry_id") == "C3":
                x3 = got_rx.reshape(3, -1, 3)
                R1 = np.fromfile(fix_dir / "sym_transforms_R.bin", dtype=np.float32).reshape(3, 3, 3)
                sym_err = max(rmsd(x3[0] @ R1[k], x3[k]) for k in (1, 2))
                res["c3_sym_err_A"] = sym_err
                if sym_err > 1e-4:
                    raise AssertionError(f"[sym_c3] C3 equivariance error {sym_err:.3e} A > 1e-4")

        return res


def test_serve_stdio(binary: str, weights: str) -> dict[str, Any]:
    cmd = [binary, "serve", "--weights", weights, "--fast"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdin and proc.stdout
    try:
        ready = json.loads(proc.stdout.readline())
        assert ready.get("event") == "ready" and ready.get("model") == "vprot-rfd3", f"Bad ready: {ready}"

        def call(req: dict[str, Any]) -> dict[str, Any]:
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"EOF from serve; stderr={proc.stderr.read()}")
            return json.loads(line)

        r_ping = call({"id": "p1", "op": "ping"})
        assert r_ping["ok"] is True

        r_des = call({"id": "d1", "op": "design", "contig": "24", "steps": 5, "n_designs": 1, "seed": 42})
        assert r_des["ok"] is True and len(r_des["pdbs"]) == 1 and "ATOM  " in r_des["pdbs"][0]
        assert len(r_des["cifs"]) == 1 and "_atom_site.Cartn_x" in r_des["cifs"][0]

        r_sym = call({"id": "d2", "op": "design", "contig": "10", "symmetry": "C3", "steps": 5, "n_designs": 1, "seed": 7})
        assert r_sym["ok"] is True and r_sym["n_tokens"] == 30

        r_trim = call({"id": "t1", "op": "trim"})
        assert r_trim["ok"] is True
        if ready.get("vmm_active"):
            assert r_trim["reclaimed_mb"] > 0.0 and r_trim["vmm_mapped_mb"] == 0.0, f"VMM trim failed: {r_trim}"

        r_quit = call({"id": "q1", "op": "quit"})
        assert r_quit["ok"] is True
        proc.wait(timeout=10)
        return {
            "vmm_active": ready.get("vmm_active"),
            "design_elapsed_ms": r_des["elapsed_ms"],
            "c3_elapsed_ms": r_sym["elapsed_ms"],
            "reclaimed_mb": r_trim["reclaimed_mb"],
            "vmm_mapped_after_trim_mb": r_trim["vmm_mapped_mb"],
        }
    finally:
        if proc.poll() is None:
            proc.kill()


def verify_gpu_all(binary: str, weights: str, fixture_root: Path) -> None:
    print(f"[oracle_rfd3] Verifying {binary} with {weights} against {fixture_root}")

    # 1. Strict FP32 --exact parity across all 4 fixtures (both graph & eager on fixture 1)
    for name in ("uncond_monomer", "binder_motif_hotspot", "sym_c3", "large_tok_local"):
        res = run_verify_fixture(
            binary, weights, fixture_root / name,
            precision_flag="--exact", extra_flags=[],
            check_init=True, step_rmsd_tol=1e-3, rollout_rmsd_tol=5e-3,
        )
        print(f"  [PASS --exact] {name}: {json.dumps(res)}")

    # Graph vs eager check on uncond_monomer
    res_eager = run_verify_fixture(
        binary, weights, fixture_root / "uncond_monomer",
        precision_flag="--exact", extra_flags=["--no-graph"],
        check_init=False, step_rmsd_tol=1e-3, rollout_rmsd_tol=5e-3,
    )
    print(f"  [PASS --exact --no-graph] uncond_monomer: {json.dumps(res_eager)}")

    # 2. Default --fast (FP32 one-time init + BF16 Tensor Cores + CUDA Graphs) parity
    # step_rmsd_tol is normalized by EDM c_out(t): r_update_rmsd < 0.03 (e.g. <0.34 A at t=16, <0.03 A at t=1)
    # rollout starting from c0=2560 A gated by rollout_cos >= 0.99 and rmsd < 3.0 A (+ C3 equivariance < 1e-4 A)
    for name in ("uncond_monomer", "binder_motif_hotspot", "sym_c3"):
        res_fast = run_verify_fixture(
            binary, weights, fixture_root / name,
            precision_flag="--fast", extra_flags=[],
            check_init=True, step_rmsd_tol=0.05, rollout_rmsd_tol=3.0,
        )
        print(f"  [PASS --fast]  {name}: {json.dumps(res_fast)}")

    # 3. Live serve stdio daemon test
    serve_res = test_serve_stdio(binary, weights)
    print(f"  [PASS serve]   stdio + VMM trim: {json.dumps(serve_res)}")

    # 4. Benchmark L=100 (1400 atoms, 100 steps) in --fast
    bench_cmd = [binary, "bench", "--weights", weights, "--length", "100", "--steps", "100", "--n-designs", "1", "--fast"]
    bproc = subprocess.run(bench_cmd, capture_output=True, text=True)
    if bproc.returncode != 0:
        raise RuntimeError(f"bench failed: {bproc.stderr}")
    print(f"  [BENCH --fast] {bproc.stdout.strip()}")
    print("[oracle_rfd3] ALL CHECKS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="RFdiffusion3 FP32 oracle & GPU verification suite")
    ap.add_argument("--generate-fixtures", action="store_true")
    ap.add_argument("--verify-gpu", action="store_true")
    ap.add_argument("--ckpt", default="tmp/rfd3_ckpt/rfd3_latest.ckpt")
    ap.add_argument("--fixture-root", default="tmp/rfd3_fixtures")
    ap.add_argument("--binary", default="build/vprot-rfd3")
    ap.add_argument("--weights", default="weights/rfd3/rfd3_latest.cudw")
    args = ap.parse_args()

    if not args.generate_fixtures and not args.verify_gpu:
        ap.error("Specify --generate-fixtures and/or --verify-gpu")

    if args.generate_fixtures:
        generate_all_fixtures(args.ckpt, Path(args.fixture_root))
    if args.verify_gpu:
        verify_gpu_all(args.binary, args.weights, Path(args.fixture_root))


if __name__ == "__main__":
    main()
