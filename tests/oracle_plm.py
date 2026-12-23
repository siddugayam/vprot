#!/usr/bin/env python3
"""Strict FP32 Oracle Parity, BF16 --fast Parity, KV-Cache Decode Parity, and
Resident `--serve` JSON-over-stdio Smoke Test for `vprot-esmc` and `vprot-progen2`.

Implements exact upstream PyTorch FP32 reference forwards matching:
  - Biohub / EvolutionaryScale `EsmcForMaskedLM` (`esm/models/esmc/{model,layers}.py`)
  - HuggingFace / Salesforce `ProGenForCausalLM` (`hugohrban/progen2-small/modeling_progen.py`)

Run on a GPU node (with CUDA 12.9 lib64 on LD_LIBRARY_PATH):
  .venv-oracle/bin/python tests/oracle_plm.py \
      --build-dir build_plm \
      --esmc-ckpt tmp/plm_downloads/esmc_300m/esmc_300m_2024_12_v0.pth \
      --esmc-cudw weights/plm/esmc_300m.cudw \
      --progen2-dir tmp/plm_downloads/progen2_small \
      --progen2-cudw weights/plm/progen2_small.cudw
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================================
# Shared Helpers
# ============================================================================

def load_safetensors_torch(path: Path) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(base + start)
            raw = f.read(end - start)
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                arr = (u16.astype(np.uint32) << 16).view(np.float32).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype} for {k}")
            out[k] = torch.from_numpy(arr)
    return out


def compare_arrays(name: str, ref: np.ndarray, got: np.ndarray) -> dict:
    assert ref.shape == got.shape, f"{name}: shape mismatch {ref.shape} vs {got.shape}"
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    rel_rms = float(np.sqrt(np.mean((ref - got) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-12))
    r_flat = ref.reshape(-1).astype(np.float64)
    g_flat = got.reshape(-1).astype(np.float64)
    cos = float(np.dot(r_flat, g_flat) / ((np.linalg.norm(r_flat) * np.linalg.norm(g_flat)) + 1e-12))
    print(f"  [{name}] max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} rel_rms={rel_rms:.3e} cos={cos:.8f}")
    return {"max_abs": max_abs, "mean_abs": mean_abs, "rel_rms": rel_rms, "cos": cos}


# ============================================================================
# Upstream PyTorch FP32 Oracle: ESM-C
# ============================================================================

ESMC_VOCAB = [
    "<cls>", "<pad>", "<eos>", "<unk>",
    "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
    "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z",
    "O", ".", "-", "|", "<mask>",
]
ESMC_TOK2ID = {tok: i for i, tok in enumerate(ESMC_VOCAB)}


def esmc_encode(seq: str) -> list[int]:
    return [0] + [ESMC_TOK2ID.get(ch, 3) for ch in seq] + [2]


@torch.no_grad()
def esmc_pytorch_oracle(
    sd: Dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    seq_ids: torch.Tensor | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP32 Biohub EsmcForMaskedLM forward pass (no flash/TF32)."""
    device = input_ids.device
    emb_w = sd["embed.weight"].to(device=device, dtype=torch.float32)
    vocab_size, d_model = emb_w.shape
    head_dim = 64
    n_heads = d_model // head_dim
    n_layers = 0
    while f"transformer.blocks.{n_layers}.attn.out_proj.weight" in sd:
        n_layers += 1

    scaling_factor = math.sqrt(n_layers / 36.0)
    T = input_ids.shape[0]

    # NeoX split-half RoPE matching esm/models/esmc/layers.py
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(T, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = torch.cos(freqs).unsqueeze(1).repeat(1, 1, 2)  # [T, 1, D_h]
    sin = torch.sin(freqs).unsqueeze(1).repeat(1, 1, 2)

    def apply_rope(u: torch.Tensor) -> torch.Tensor:
        u4 = u.view(T, n_heads, head_dim)
        u1, u2 = u4.chunk(2, dim=-1)
        rot = torch.cat((-u2, u1), dim=-1)
        return (u4 * cos + rot * sin).view(T, d_model)

    x = emb_w[input_ids]  # [T, D]
    mask = None
    if seq_ids is not None:
        mask = (seq_ids.unsqueeze(-1) == seq_ids.unsqueeze(-2)) & (seq_ids.unsqueeze(-1) >= 0)

    for i in range(n_layers):
        p = f"transformer.blocks.{i}."
        ln_w = sd[p + "attn.layernorm_qkv.0.weight"].to(device=device, dtype=torch.float32)
        ln_b = sd[p + "attn.layernorm_qkv.0.bias"].to(device=device, dtype=torch.float32)
        qkv_w = sd[p + "attn.layernorm_qkv.1.weight"].to(device=device, dtype=torch.float32)
        q_ln_w = sd[p + "attn.q_ln.weight"].to(device=device, dtype=torch.float32)
        k_ln_w = sd[p + "attn.k_ln.weight"].to(device=device, dtype=torch.float32)
        out_w = sd[p + "attn.out_proj.weight"].to(device=device, dtype=torch.float32)

        h = F.layer_norm(x, (d_model,), ln_w, ln_b, eps=1e-5)
        qkv = F.linear(h, qkv_w)
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.layer_norm(q, (d_model,), q_ln_w, None, eps=1e-5)
        k = F.layer_norm(k, (d_model,), k_ln_w, None, eps=1e-5)
        q = apply_rope(q)
        k = apply_rope(k)

        q4 = q.view(T, n_heads, head_dim).transpose(0, 1)  # [H, T, D_h]
        k4 = k.view(T, n_heads, head_dim).transpose(0, 1)
        v4 = v.view(T, n_heads, head_dim).transpose(0, 1)
        scores = torch.matmul(q4, k4.transpose(-2, -1)) * (head_dim ** -0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v4).transpose(0, 1).contiguous().view(T, d_model)
        x = x + F.linear(ctx, out_w) / scaling_factor

        ffn_ln_w = sd[p + "ffn.0.weight"].to(device=device, dtype=torch.float32)
        ffn_ln_b = sd[p + "ffn.0.bias"].to(device=device, dtype=torch.float32)
        fc1_w = sd[p + "ffn.1.weight"].to(device=device, dtype=torch.float32)
        fc2_w = sd[p + "ffn.3.weight"].to(device=device, dtype=torch.float32)
        hf = F.layer_norm(x, (d_model,), ffn_ln_w, ffn_ln_b, eps=1e-5)
        g1, g2 = F.linear(hf, fc1_w).chunk(2, dim=-1)
        x = x + F.linear(F.silu(g1) * g2, fc2_w) / scaling_factor

    norm_w = sd["transformer.norm.weight"].to(device=device, dtype=torch.float32)
    last_hidden = F.layer_norm(x, (d_model,), norm_w, None, eps=1e-5)

    sh0_w = sd["sequence_head.0.weight"].to(device=device, dtype=torch.float32)
    sh0_b = sd["sequence_head.0.bias"].to(device=device, dtype=torch.float32)
    sh2_w = sd["sequence_head.2.weight"].to(device=device, dtype=torch.float32)
    sh2_b = sd["sequence_head.2.bias"].to(device=device, dtype=torch.float32)
    sh3_w = sd["sequence_head.3.weight"].to(device=device, dtype=torch.float32)
    sh3_b = sd["sequence_head.3.bias"].to(device=device, dtype=torch.float32)

    s0 = F.gelu(F.linear(last_hidden, sh0_w, sh0_b))
    s1 = F.layer_norm(s0, (d_model,), sh2_w, sh2_b, eps=1e-5)
    logits = F.linear(s1, sh3_w, sh3_b)

    return last_hidden.cpu().numpy(), logits.cpu().numpy()


# ============================================================================
# Upstream PyTorch FP32 Oracle: ProGen2
# ============================================================================

PROGEN2_VOCAB = {
    "<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2, "1": 3, "2": 4,
    "A": 5, "B": 6, "C": 7, "D": 8, "E": 9, "F": 10, "G": 11, "H": 12,
    "I": 13, "K": 14, "L": 15, "M": 16, "N": 17, "O": 18, "P": 19, "Q": 20,
    "R": 21, "S": 22, "T": 23, "U": 24, "V": 25, "W": 26, "X": 27, "Y": 28, "Z": 29,
}


def progen2_encode(text: str) -> list[int]:
    return [PROGEN2_VOCAB[ch] for ch in text]


def gelu_new_torch(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


@torch.no_grad()
def progen2_pytorch_oracle(
    sd: Dict[str, torch.Tensor],
    cfg: dict,
    input_ids: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP32 HuggingFace ProGenForCausalLM forward pass (modeling_progen.py)."""
    device = input_ids.device
    E = int(cfg.get("embed_dim", cfg.get("n_embd")))
    n_layer = int(cfg["n_layer"])
    n_head = int(cfg["n_head"])
    head_dim = E // n_head
    rotary_dim = int(cfg["rotary_dim"])
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    T = input_ids.shape[0]

    # Interleaved GPT-J RoPE matching modeling_progen.py
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim))
    sinusoid = torch.einsum("i,j->ij", torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    sin = torch.sin(sinusoid).unsqueeze(1).repeat_interleave(2, dim=-1)  # [T, 1, rot]
    cos = torch.cos(sinusoid).unsqueeze(1).repeat_interleave(2, dim=-1)

    def rotate_every_two(u: torch.Tensor) -> torch.Tensor:
        u1 = u[..., ::2]
        u2 = u[..., 1::2]
        return torch.stack((-u2, u1), dim=-1).flatten(-2)

    def apply_partial_rope(u: torch.Tensor) -> torch.Tensor:
        u_rot = u[..., :rotary_dim]
        u_pass = u[..., rotary_dim:]
        u_rot = u_rot * cos + rotate_every_two(u_rot) * sin
        return torch.cat([u_rot, u_pass], dim=-1)

    wte = sd["transformer.wte.weight"].to(device=device, dtype=torch.float32)
    x = wte[input_ids]  # [T, E]
    causal_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device))

    for i in range(n_layer):
        p = f"transformer.h.{i}."
        ln_w = sd[p + "ln_1.weight"].to(device=device, dtype=torch.float32)
        ln_b = sd[p + "ln_1.bias"].to(device=device, dtype=torch.float32)
        qkv_w = sd[p + "attn.qkv_proj.weight"].to(device=device, dtype=torch.float32)
        out_w = sd[p + "attn.out_proj.weight"].to(device=device, dtype=torch.float32)
        fc_in_w = sd[p + "mlp.fc_in.weight"].to(device=device, dtype=torch.float32)
        fc_in_b = sd[p + "mlp.fc_in.bias"].to(device=device, dtype=torch.float32)
        fc_out_w = sd[p + "mlp.fc_out.weight"].to(device=device, dtype=torch.float32)
        fc_out_b = sd[p + "mlp.fc_out.bias"].to(device=device, dtype=torch.float32)

        residual = x
        h = F.layer_norm(x, (E,), ln_w, ln_b, eps=eps)

        # Exact mp_num=8 (Q, V, K) split from modeling_progen.py
        qkv = F.linear(h, qkv_w)
        qkv_split = qkv.reshape(T, 8, -1)
        q, v, k = torch.split(qkv_split, E // 8, dim=-1)
        q = q.reshape(T, n_head, head_dim)
        k = k.reshape(T, n_head, head_dim)
        v = v.reshape(T, n_head, head_dim)

        q = apply_partial_rope(q).transpose(0, 1)  # [H, T, D_h]
        k = apply_partial_rope(k).transpose(0, 1)
        v = v.transpose(0, 1)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
        scores = torch.where(causal_mask.unsqueeze(0), scores, torch.tensor(-1e9, device=device, dtype=torch.float32))
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).transpose(0, 1).contiguous().view(T, E)
        attn_out = F.linear(ctx, out_w)

        mlp_out = F.linear(gelu_new_torch(F.linear(h, fc_in_w, fc_in_b)), fc_out_w, fc_out_b)
        x = attn_out + mlp_out + residual

    ln_f_w = sd["transformer.ln_f.weight"].to(device=device, dtype=torch.float32)
    ln_f_b = sd["transformer.ln_f.bias"].to(device=device, dtype=torch.float32)
    lm_w = sd["lm_head.weight"].to(device=device, dtype=torch.float32)
    lm_b = sd["lm_head.bias"].to(device=device, dtype=torch.float32)

    last_hidden = F.layer_norm(x, (E,), ln_f_w, ln_f_b, eps=eps)
    logits = F.linear(last_hidden, lm_w, lm_b)
    return last_hidden.cpu().numpy(), logits.cpu().numpy()


# ============================================================================
# Daemon Smoke Helpers
# ============================================================================

def run_stdio_session(cmd: list[str], requests: list[dict]) -> Tuple[dict, list[dict]]:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        ready_line = proc.stdout.readline()
        if not ready_line:
            rc = proc.wait(timeout=10)
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Daemon {cmd} exited before ready (rc={rc}): {err}")
        ready = json.loads(ready_line)
        assert ready.get("event") == "ready", f"Bad ready banner: {ready}"
        replies = []
        for req in requests:
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"Daemon EOF on op={req.get('op')}: {err}")
            resp = json.loads(line)
            assert resp.get("ok") is True, f"Daemon error on {req}: {resp}"
            assert resp.get("id") == str(req.get("id", "")), f"ID mismatch: {resp}"
            replies.append(resp)
        rc = proc.wait(timeout=15)
        assert rc == 0, f"Daemon exited with rc={rc}"
        return ready, replies
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# ============================================================================
# Main Verification Suite
# ============================================================================

def verify_esmc(esmc_bin: Path, ckpt_path: Path, cudw_path: Path, work_dir: Path, device: torch.device) -> None:
    print("\n================ ESM-C 300M ORACLE VERIFICATION ================")
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

    seq_a = "MKTLLLTLVVVTIVCLDLGYTLKGSQVDKIVVAVIGKAGSGKSTLLKQL"
    ids_list = esmc_encode(seq_a)
    T = len(ids_list)
    D = 960
    V = 64

    # 1. Single-chain FP32 oracle
    ids_t = torch.tensor(ids_list, dtype=torch.long, device=device)
    ref_hidden, ref_logits = esmc_pytorch_oracle(sd, ids_t, None)

    fix1 = work_dir / "esmc_single"
    fix1.mkdir(parents=True, exist_ok=True)
    np.asarray(ids_list, dtype=np.int32).tofile(fix1 / "input_ids.i32")

    for mode in ("exact", "fast"):
        print(f"\n--- ESM-C 300M single-chain (--{mode}) ---")
        subprocess.run(
            [str(esmc_bin), "verify", "--weights", str(cudw_path), "--fixture-dir", str(fix1), f"--{mode}"],
            check=True,
        )
        cu_h = np.fromfile(fix1 / f"cu_{mode}_hidden.f32", dtype=np.float32).reshape(T, D)
        cu_l = np.fromfile(fix1 / f"cu_{mode}_logits.f32", dtype=np.float32).reshape(T, V)
        mh = compare_arrays(f"esmc_{mode}_hidden", ref_hidden, cu_h)
        ml = compare_arrays(f"esmc_{mode}_logits", ref_logits, cu_l)
        argmax_match = float(np.mean(ref_logits.argmax(axis=-1) == cu_l.argmax(axis=-1)))
        print(f"  [esmc_{mode}_argmax] match={argmax_match * 100:.2f}% ({int(round(argmax_match * T))}/{T})")
        if mode == "exact":
            assert mh["max_abs"] < 1e-3, f"ESM-C exact hidden max_abs too high: {mh['max_abs']}"
            assert mh["cos"] > 0.99999, f"ESM-C exact hidden cos too low: {mh['cos']}"
            assert ml["max_abs"] < 5e-3, f"ESM-C exact logits max_abs too high: {ml['max_abs']}"
            assert argmax_match == 1.0, f"ESM-C exact argmax mismatch: {argmax_match}"
        else:
            assert mh["cos"] > 0.999, f"ESM-C fast hidden cos too low: {mh['cos']}"
            assert ml["cos"] > 0.999, f"ESM-C fast logits cos too low: {ml['cos']}"

    # 2. Multi-chain chain-masked attention check (--exact)
    print("\n--- ESM-C 300M multi-chain seq_id mask (--exact) ---")
    ids_mc = esmc_encode("MKTLLLT") + esmc_encode("GAVILMFW")
    seq_ids_mc = [0] * 9 + [1] * 10
    T_mc = len(ids_mc)
    ref_h_mc, ref_l_mc = esmc_pytorch_oracle(
        sd,
        torch.tensor(ids_mc, dtype=torch.long, device=device),
        torch.tensor(seq_ids_mc, dtype=torch.long, device=device),
    )
    fix2 = work_dir / "esmc_multichain"
    fix2.mkdir(parents=True, exist_ok=True)
    np.asarray(ids_mc, dtype=np.int32).tofile(fix2 / "input_ids.i32")
    np.asarray(seq_ids_mc, dtype=np.int32).tofile(fix2 / "seq_ids.i32")
    subprocess.run(
        [str(esmc_bin), "verify", "--weights", str(cudw_path), "--fixture-dir", str(fix2), "--exact"],
        check=True,
    )
    cu_h_mc = np.fromfile(fix2 / "cu_exact_hidden.f32", dtype=np.float32).reshape(T_mc, D)
    cu_l_mc = np.fromfile(fix2 / "cu_exact_logits.f32", dtype=np.float32).reshape(T_mc, V)
    mh_mc = compare_arrays("esmc_mc_exact_hidden", ref_h_mc, cu_h_mc)
    ml_mc = compare_arrays("esmc_mc_exact_logits", ref_l_mc, cu_l_mc)
    assert mh_mc["max_abs"] < 1e-3 and ml_mc["max_abs"] < 5e-3

    # 3. Benchmark & CUDA Graph replay check
    print("\n--- ESM-C 300M bench (--fast) ---")
    subprocess.run(
        [str(esmc_bin), "bench", "--weights", str(cudw_path), "--L", "256", "--iters", "10", "--fast"],
        check=True,
    )

    # 4. Resident `serve` stdio smoke test + score check against PyTorch oracle
    print("\n--- ESM-C 300M `serve` stdio smoke test (--exact) ---")
    ref_log_probs = F.log_softmax(torch.from_numpy(ref_logits), dim=-1).numpy()
    ref_res_lps = [float(ref_log_probs[i + 1, ids_list[i + 1]]) for i in range(len(seq_a))]
    ref_mean_lp = float(np.mean(ref_res_lps))

    ready, replies = run_stdio_session(
        [str(esmc_bin), "serve", "--weights", str(cudw_path), "--exact"],
        [
            {"id": "p1", "op": "ping"},
            {"id": "e1", "op": "embed", "sequence": seq_a, "pool": "mean"},
            {"id": "e2", "op": "embed", "sequences": [seq_a, "MKTLLL"], "pool": "cls", "layer": -1},
            {"id": "s1", "op": "score", "sequence": seq_a, "masked": False},
            {"id": "s2", "op": "score", "sequence": "MKTLLL", "masked": True},
            {"id": "t1", "op": "trim"},
            {"id": "q1", "op": "quit"},
        ],
    )
    print(f"  ready={ready}")
    got_mean_emb = np.asarray(replies[1]["embedding"], dtype=np.float32)
    ref_mean_emb = ref_hidden[1:-1].mean(axis=0)
    me = compare_arrays("esmc_serve_mean_emb", ref_mean_emb, got_mean_emb)
    assert me["max_abs"] < 1e-3
    got_mean_lp = float(replies[3]["scores"][0]["mean_log_prob"])
    lp_err = abs(got_mean_lp - ref_mean_lp)
    print(f"  [esmc_serve_score] ref_mean_lp={ref_mean_lp:.6f} got={got_mean_lp:.6f} diff={lp_err:.3e}")
    assert lp_err < 1e-3
    assert len(replies[4]["scores"][0]["per_position_log_probs"]) == 6
    print("  ESM-C 300M ALL CHECKS PASSED!")


def verify_progen2(pg_bin: Path, model_dir: Path, cudw_path: Path, work_dir: Path, device: torch.device) -> None:
    print("\n================ PROGEN2-SMALL ORACLE VERIFICATION ================")
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    sd = load_safetensors_torch(model_dir / "model.safetensors")

    text = "1MEVVIVTGMSGAGKTVAAQSFEDLGYFCVDNLPPQLLP2"
    ids_list = progen2_encode(text)
    T = len(ids_list)
    E = int(cfg["embed_dim"])
    V = int(cfg["vocab_size"])

    ids_t = torch.tensor(ids_list, dtype=torch.long, device=device)
    ref_hidden, ref_logits = progen2_pytorch_oracle(sd, cfg, ids_t)

    # Also compute 8-step greedy reference using full-prefill PyTorch oracle to verify KV cache!
    kv_prompt_text = "1MEVVIVTGMSGAGK"
    kv_prompt_ids = progen2_encode(kv_prompt_text)
    kv_steps = 8
    cur_ids = list(kv_prompt_ids)
    ref_kv_ids = []
    ref_kv_logits = []
    for _ in range(kv_steps):
        _, l_step = progen2_pytorch_oracle(sd, cfg, torch.tensor(cur_ids, dtype=torch.long, device=device))
        last_l = l_step[-1]
        ref_kv_logits.append(last_l)
        nxt = int(np.argmax(last_l))
        ref_kv_ids.append(nxt)
        cur_ids.append(nxt)
    ref_kv_logits_arr = np.stack(ref_kv_logits, axis=0)

    fix = work_dir / "progen2_small"
    fix.mkdir(parents=True, exist_ok=True)
    np.asarray(ids_list, dtype=np.int32).tofile(fix / "input_ids.i32")
    np.asarray(kv_prompt_ids, dtype=np.int32).tofile(fix / "kv_prompt_ids.i32")
    np.asarray([kv_steps], dtype=np.int32).tofile(fix / "kv_steps.i32")

    for mode in ("exact", "fast"):
        print(f"\n--- ProGen2-small prefill & KV-cache (--{mode}) ---")
        subprocess.run(
            [str(pg_bin), "verify", "--weights", str(cudw_path), "--fixture-dir", str(fix), f"--{mode}"],
            check=True,
        )
        cu_h = np.fromfile(fix / f"cu_{mode}_hidden.f32", dtype=np.float32).reshape(T, E)
        cu_l = np.fromfile(fix / f"cu_{mode}_logits.f32", dtype=np.float32).reshape(T, V)
        mh = compare_arrays(f"progen2_{mode}_hidden", ref_hidden, cu_h)
        ml = compare_arrays(f"progen2_{mode}_logits", ref_logits, cu_l)
        argmax_match = float(np.mean(ref_logits.argmax(axis=-1) == cu_l.argmax(axis=-1)))
        print(f"  [progen2_{mode}_argmax] match={argmax_match * 100:.2f}% ({int(round(argmax_match * T))}/{T})")

        cu_kv_ids = np.fromfile(fix / f"cu_{mode}_kv_ids.i32", dtype=np.int32).tolist()
        cu_kv_logits = np.fromfile(fix / f"cu_{mode}_kv_logits.f32", dtype=np.float32).reshape(kv_steps, V)
        kv_tok_match = sum(a == b for a, b in zip(ref_kv_ids, cu_kv_ids))
        mkv = compare_arrays(f"progen2_{mode}_kv_logits", ref_kv_logits_arr, cu_kv_logits)
        print(f"  [progen2_{mode}_kv_greedy] token_match={kv_tok_match}/{kv_steps} ref={ref_kv_ids} got={cu_kv_ids}")

        if mode == "exact":
            assert mh["max_abs"] < 1e-3, f"ProGen2 exact hidden max_abs too high: {mh['max_abs']}"
            assert mh["cos"] > 0.99999, f"ProGen2 exact hidden cos too low: {mh['cos']}"
            assert ml["max_abs"] < 2e-3, f"ProGen2 exact logits max_abs too high: {ml['max_abs']}"
            assert argmax_match == 1.0, f"ProGen2 exact argmax mismatch: {argmax_match}"
            assert kv_tok_match == kv_steps, f"ProGen2 KV-cache exact greedy mismatch: {ref_kv_ids} vs {cu_kv_ids}"
            assert mkv["max_abs"] < 2e-3, f"ProGen2 KV-cache exact logits max_abs too high: {mkv['max_abs']}"
        else:
            assert mh["cos"] > 0.999, f"ProGen2 fast hidden cos too low: {mh['cos']}"
            assert ml["cos"] > 0.999, f"ProGen2 fast logits cos too low: {ml['cos']}"

    # Benchmark
    print("\n--- ProGen2-small bench (--fast) ---")
    subprocess.run(
        [str(pg_bin), "bench", "--weights", str(cudw_path), "--L", "256", "--gen-tokens", "64", "--iters", "10", "--fast"],
        check=True,
    )

    # Resident `serve` stdio smoke test
    print("\n--- ProGen2-small `serve` stdio smoke test (--exact) ---")
    ref_log_probs = F.log_softmax(torch.from_numpy(ref_logits), dim=-1).numpy()
    ref_step_lps = [float(ref_log_probs[t, ids_list[t + 1]]) for t in range(T - 1)]
    ref_mean_lp = float(np.mean(ref_step_lps))

    core_seq = text[1:-1]
    ready, replies = run_stdio_session(
        [str(pg_bin), "serve", "--weights", str(cudw_path), "--exact"],
        [
            {"id": "p1", "op": "ping"},
            {"id": "e1", "op": "embed", "sequence": core_seq, "pool": "mean"},
            {"id": "s1", "op": "score", "sequence": core_seq, "bidirectional": False},
            {"id": "s2", "op": "score", "sequence": core_seq, "bidirectional": True},
            {"id": "g1", "op": "generate", "prompt": kv_prompt_text, "max_new_tokens": 16, "greedy": True},
            {"id": "g2", "op": "generate", "prompt": "1MKT", "max_new_tokens": 16, "num_samples": 2, "temperature": 0.9, "top_p": 0.95, "seed": 7},
            {"id": "t1", "op": "trim"},
            {"id": "q1", "op": "quit"},
        ],
    )
    print(f"  ready={ready}")
    got_mean_emb = np.asarray(replies[1]["embedding"], dtype=np.float32)
    ref_mean_emb = ref_hidden[1:-1].mean(axis=0)
    me = compare_arrays("progen2_serve_mean_emb", ref_mean_emb, got_mean_emb)
    assert me["max_abs"] < 1e-3
    got_mean_lp = float(replies[2]["scores"][0]["mean_log_prob"])
    lp_err = abs(got_mean_lp - ref_mean_lp)
    print(f"  [progen2_serve_score] ref_mean_lp={ref_mean_lp:.6f} got={got_mean_lp:.6f} diff={lp_err:.3e}")
    assert lp_err < 1e-3
    gen_greedy = replies[4]["samples"][0]
    print(f"  [progen2_serve_generate] greedy raw_text={gen_greedy['raw_text']} ppl={gen_greedy['perplexity']:.3f}")
    assert len(replies[5]["samples"]) == 2
    print("  PROGEN2-SMALL ALL CHECKS PASSED!")


def main() -> None:
    p = argparse.ArgumentParser(description="Strict FP32/BF16 oracle parity & serve verification for vprot-esmc and vprot-progen2.")
    p.add_argument("--build-dir", type=Path, default=Path("build"))
    p.add_argument("--esmc-ckpt", type=Path, default=Path("tmp/plm_downloads/esmc_300m/esmc_300m_2024_12_v0.pth"))
    p.add_argument("--esmc-cudw", type=Path, default=Path("weights/plm/esmc_300m.cudw"))
    p.add_argument("--progen2-dir", type=Path, default=Path("tmp/plm_downloads/progen2_small"))
    p.add_argument("--progen2-cudw", type=Path, default=Path("weights/plm/progen2_small.cudw"))
    p.add_argument("--only", choices=["all", "esmc", "progen2"], default="all")
    args = p.parse_args()

    # Disable TF32 for strict IEEE FP32 PyTorch oracle
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[oracle_plm] PyTorch {torch.__version__} on {device} (TF32 disabled)")

    tmp_root = Path(os.environ.get("TMPDIR", str(Path(__file__).resolve().parents[1] / "tmp")))
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="oracle_plm_", dir=str(tmp_root)) as td:
        work_dir = Path(td)
        if args.only in ("all", "esmc"):
            verify_esmc(args.build_dir / "vprot-esmc", args.esmc_ckpt, args.esmc_cudw, work_dir, device)
        if args.only in ("all", "progen2"):
            verify_progen2(args.build_dir / "vprot-progen2", args.progen2_dir, args.progen2_cudw, work_dir, device)

    print("\nALL PLM ORACLE & SERVE CHECKS PASSED!")


if __name__ == "__main__":
    main()
