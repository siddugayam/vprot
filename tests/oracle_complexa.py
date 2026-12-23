#!/usr/bin/env python3
"""FP32 & BF16 Oracle Parity + Resident Serve Verification for `vprot-complexa`.

Executes the exact official NVIDIA Proteina-Complexa weights (`complexa.ckpt` 14L
`LocalLatentsTransformer` + `complexa_ae.ckpt` 12L `DecoderTransformer`) in strict IEEE FP32
PyTorch and verifies `vprot-complexa` across:
  1. Single-step denoiser with target concat conditioning + hotspots + self-conditioning
     (`B=2, N_binder=24, N_target=20`) at `(t_ca=0.4, t_lat=0.25)` AND step 0 (`has_sc=False`).
  2. Frozen 12L `DecoderTransformer` decoding `(ca_nm, z_lat)` -> Atom37 `coors_nm` + 20-AA `seq_logits`.
  3. 10-step deterministic product-space ODE rollout (`sampling_mode="vf"`, `self_cond=True`).
  4. Both `--exact` FP32 (`CUBLAS_PEDANTIC_MATH`) and `--fast --graph` BF16 TC + CUDA Graphs.
  5. Resident `vprot-complexa serve` JSON-over-stdio daemon (`ready`, `ping`, `design`, `decode`, `trim`, `quit`).

Usage:
  # Generate fixture & FP32 PyTorch reference on CPU:
  .venv-oracle/bin/python tests/oracle_complexa.py --generate-only \\
      --ckpt tmp/complexa_ckpt/complexa.ckpt \\
      --ae-ckpt tmp/complexa_ckpt/complexa_ae.ckpt \\
      --work-dir tmp/complexa_oracle

  # Run full verification on GPU:
  .venv-oracle/bin/python tests/oracle_complexa.py --skip-generate \\
      --ckpt tmp/complexa_ckpt/complexa.ckpt \\
      --ae-ckpt tmp/complexa_ckpt/complexa_ae.ckpt \\
      --weights weights/complexa/complexa_binder.cudw \\
      --ae-weights weights/complexa/complexa_ae.cudw \\
      --binary build_complexa/vprot-complexa \\
      --work-dir tmp/complexa_oracle
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _install_stubs() -> None:
    class _Dummy(dict):
        def __setstate__(self, st):
            if isinstance(st, dict):
                self.update(st)
        def __getattr__(self, k):
            return self.get(k)

    for m in (
        "omegaconf", "omegaconf.dictconfig", "omegaconf.listconfig",
        "omegaconf.base", "omegaconf.nodes", "omegaconf.basecontainer",
        "lightning", "pytorch_lightning",
    ):
        if m not in sys.modules:
            try:
                __import__(m)
            except Exception:
                mod = types.ModuleType(m)
                for c in ("DictConfig", "ListConfig", "ContainerMetadata", "Metadata",
                          "AnyNode", "StringNode", "IntegerNode", "FloatNode", "BooleanNode"):
                    setattr(mod, c, _Dummy)
                sys.modules[m] = mod


# ============================================================================
# Exact Pure-PyTorch FP32 Reference of Proteina-Complexa Denoiser & AE Decoder
# ============================================================================

def _ln(x: torch.Tensor, w: torch.Tensor | None, b: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight=w, bias=b, eps=eps)


def _lin(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    return F.linear(x, w, b)


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    a, g = x.chunk(2, dim=-1)
    return F.silu(g) * a


def _transition(sd: dict[str, torch.Tensor], pfx: str, x: torch.Tensor) -> torch.Tensor:
    h = _swiglu(_lin(x, sd[f"{pfx}swish_linear.0.weight"]))
    return _lin(h, sd[f"{pfx}linear_out.weight"])


def _adaln(sd: dict[str, torch.Tensor], pfx: str, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    xn = _ln(x, None, None)
    cn = _ln(cond, sd[f"{pfx}norm_cond.weight"], sd[f"{pfx}norm_cond.bias"])
    gamma = torch.sigmoid(_lin(cn, sd[f"{pfx}to_gamma.0.weight"], sd[f"{pfx}to_gamma.0.bias"]))
    beta = _lin(cn, sd[f"{pfx}to_beta.weight"])
    return xn * gamma + beta


def _scale_out(sd: dict[str, torch.Tensor], pfx: str, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    g = torch.sigmoid(_lin(cond, sd[f"{pfx}to_adaln_zero_gamma.0.weight"], sd[f"{pfx}to_adaln_zero_gamma.0.bias"]))
    return x * g


def _time_emb(t_val: float, edim: int = 256, max_pos: int = 2000) -> torch.Tensor:
    half = edim // 2
    step = math.log(max_pos) / (half - 1)
    freqs = torch.exp(torch.arange(half, dtype=torch.float32) * -step)
    ang = (t_val * max_pos) * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [256]


def _idx_emb(n: int, edim: int = 256, max_len: int = 2056) -> torch.Tensor:
    inds = torch.arange(1, n + 1, dtype=torch.float32)
    k = torch.arange(edim // 2, dtype=torch.float32)
    denom = max_len ** (2.0 * k / edim)
    ang = inds[:, None] * math.pi / denom[None, :]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [n, 256]


def _bin_one_hot(x: torch.Tensor, lo: float, hi: float, dim: int) -> torch.Tensor:
    limits = torch.linspace(lo, hi, dim - 1, dtype=torch.float32)
    idx = torch.bucketize(x, limits)
    return F.one_hot(idx, dim).float()


def _transformer_block(
    sd: dict[str, torch.Tensor], pfx: str,
    x: torch.Tensor, pair: torch.Tensor, cond: torch.Tensor, nheads: int,
) -> torch.Tensor:
    B, N, D = x.shape
    hd = D // nheads
    m = f"{pfx}mhba."
    xa = _adaln(sd, f"{m}adaln.", x, cond)
    xn = _ln(xa, sd[f"{m}mha.node_norm.weight"], sd[f"{m}mha.node_norm.bias"])
    pn = _ln(pair, sd[f"{m}mha.pair_norm.weight"], sd[f"{m}mha.pair_norm.bias"])

    q, k, v = _lin(xn, sd[f"{m}mha.to_qkv.weight"], sd[f"{m}mha.to_qkv.bias"]).chunk(3, dim=-1)
    q = _ln(q, sd[f"{m}mha.q_layer_norm.weight"], sd[f"{m}mha.q_layer_norm.bias"])
    k = _ln(k, sd[f"{m}mha.k_layer_norm.weight"], sd[f"{m}mha.k_layer_norm.bias"])
    g = _lin(xn, sd[f"{m}mha.to_g.weight"], sd[f"{m}mha.to_g.bias"])
    b = _lin(pn, sd[f"{m}mha.to_bias.weight"]).permute(0, 3, 1, 2)  # [B, H, N, N]

    qh = q.view(B, N, nheads, hd).permute(0, 2, 1, 3)
    kh = k.view(B, N, nheads, hd).permute(0, 2, 1, 3)
    vh = v.view(B, N, nheads, hd).permute(0, 2, 1, 3)
    gh = g.view(B, N, nheads, hd).permute(0, 2, 1, 3)

    sim = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(hd)
    attn = torch.softmax(sim + b, dim=-1)
    out = torch.matmul(attn, vh) * torch.sigmoid(gh)
    out = out.permute(0, 2, 1, 3).reshape(B, N, D)
    out = _lin(out, sd[f"{m}mha.to_out_node.weight"], sd[f"{m}mha.to_out_node.bias"])
    x = x + _scale_out(sd, f"{m}scale_output.", out, cond)

    t = f"{pfx}transition."
    xt = _adaln(sd, f"{t}adaln.", x, cond)
    xt = _transition(sd, f"{t}transition.", xt)
    x = x + _scale_out(sd, f"{t}scale_output.", xt, cond)
    return x


@torch.no_grad()
def run_denoiser_ref(
    sd: dict[str, torch.Tensor],
    xt_ca: torch.Tensor, xt_lat: torch.Tensor,
    xsc_ca: torch.Tensor | None, xsc_lat: torch.Tensor | None,
    t_ca: float, t_lat: float,
    target_dict: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N_b, _ = xt_ca.shape
    N_t = target_dict["x_target"].shape[0]
    N_ext = N_b + N_t

    t512 = torch.cat([_time_emb(t_ca, 256), _time_emb(t_lat, 256)], dim=-1)  # [512]
    c_b = _lin(t512, sd["cond_factory.linear_out.weight"])
    c_b = _transition(sd, "transition_c_2.", _transition(sd, "transition_c_1.", c_b))
    cond = torch.zeros((B, N_ext, 256), dtype=torch.float32)
    cond[:, :N_b, :] = c_b[None, None, :]

    # Binder seq feats [B, N_b, 302]
    z_sc_ca = torch.zeros_like(xt_ca) if xsc_ca is None else xsc_ca
    z_sc_lat = torch.zeros_like(xt_lat) if xsc_lat is None else xsc_lat
    idx_e = _idx_emb(N_b, 256)[None, :, :].expand(B, -1, -1)
    seq_in = torch.cat([
        xt_ca, xt_lat, z_sc_ca, z_sc_lat,
        torch.zeros((B, N_b, 24), dtype=torch.float32),
        idx_e,
    ], dim=-1)
    s_b = _lin(seq_in, sd["init_repr_factory.linear_out.weight"])

    # Target concat seq feats [N_t, 505]
    s_t = _lin(target_dict["target_concat_feats"], sd["concat_factory.linear_out.weight"])
    seqs = torch.cat([s_b, s_t[None, :, :].expand(B, -1, -1)], dim=1)

    # Binder-binder pair [B, N_b, N_b, 219]
    inds = torch.arange(1, N_b + 1, dtype=torch.float32)
    sep = _bin_one_hot(inds[:, None] - inds[None, :], -(127 / 2.0 - 1), 127 / 2.0 - 1, 127)[None].expand(B, -1, -1, -1)
    d_xt = _bin_one_hot(torch.norm(xt_ca[:, :, None, :] - xt_ca[:, None, :, :], dim=-1), 0.1, 3.0, 30)
    if xsc_ca is not None:
        d_sc = _bin_one_hot(torch.norm(xsc_ca[:, :, None, :] - xsc_ca[:, None, :, :], dim=-1), 0.1, 3.0, 30)
    else:
        d_sc = torch.zeros((B, N_b, N_b, 30), dtype=torch.float32)
    pair_raw = torch.cat([sep, d_xt, d_sc, torch.zeros((B, N_b, N_b, 32), dtype=torch.float32)], dim=-1)
    ul = _ln(
        _lin(pair_raw, sd["pair_repr_builder.init_repr_factory.linear_out.weight"]),
        sd["pair_repr_builder.init_repr_factory.ln_out.weight"],
        sd["pair_repr_builder.init_repr_factory.ln_out.bias"],
    )
    pc = _ln(
        _lin(t512, sd["pair_repr_builder.cond_factory.linear_out.weight"]),
        sd["pair_repr_builder.cond_factory.ln_out.weight"],
        sd["pair_repr_builder.cond_factory.ln_out.bias"],
    )
    ul = _adaln(sd, "pair_repr_builder.adaln.", ul, pc[None, None, None, :].expand(B, N_b, N_b, -1))

    # Cross-sequence pair: upper_right [B, N_b, N_t, 213] and lower_right [N_t, N_t, 213]
    xtgt = target_dict["x_target"]           # [N_t, 37, 3]
    has_cb = target_dict["target_mask"][:, 3].float()
    tgt_hs = target_dict["target_hotspot_mask"]
    tgt_ch = target_dict["target_chains"]
    tgt_idx = target_dict["target_pdb_idx"].float()

    def _bb4_dists(ca1: torch.Tensor) -> torch.Tensor:
        # ca1: [B, N1, 3] vs xtgt [N_t, 4, 3]
        parts = []
        for a in range(4):
            d = torch.linalg.norm(ca1[:, :, None, :] - xtgt[None, None, :, a, :], dim=-1)
            if a == 3:
                d = d * has_cb[None, None, :]
            parts.append(_bin_one_hot(d, 0.1, 2.0, 21))
        return torch.cat(parts, dim=-1)

    ur_raw = torch.cat([
        torch.zeros((B, N_b, N_t, 127), dtype=torch.float32),
        _bb4_dists(xt_ca),
        torch.ones((B, N_b, N_t, 1), dtype=torch.float32),
        tgt_hs[None, None, :, None].expand(B, N_b, -1, -1),
    ], dim=-1)
    ur = _lin(ur_raw, sd["concat_pair_factory.linear_out.weight"])
    ll = ur.transpose(1, 2)

    lr_sep = _bin_one_hot(tgt_idx[:, None] - tgt_idx[None, :], -(127 / 2.0 - 1), 127 / 2.0 - 1, 127)[None]
    lr_dist = _bb4_dists(xtgt[None, :, 1, :])
    lr_ch = (tgt_ch[:, None] != tgt_ch[None, :]).float()[None, :, :, None]
    lr_hs = (tgt_hs[:, None] + tgt_hs[None, :]).float()[None, :, :, None]
    lr = _lin(torch.cat([lr_sep, lr_dist, lr_ch, lr_hs], dim=-1), sd["concat_pair_factory.linear_out.weight"])
    lr = lr.expand(B, -1, -1, -1)

    top = torch.cat([ul, ur], dim=2)
    bot = torch.cat([ll, lr], dim=2)
    pair = torch.cat([top, bot], dim=1)

    for l in range(14):
        seqs = _transformer_block(sd, f"transformer_layers.{l}.", seqs, pair, cond, nheads=12)

    sb = seqs[:, :N_b, :]
    v_ca = _lin(_ln(sb, sd["ca_linear.0.weight"], sd["ca_linear.0.bias"]), sd["ca_linear.1.weight"])
    v_lat = _lin(_ln(sb, sd["local_latents_linear.0.weight"], sd["local_latents_linear.0.bias"]),
                 sd["local_latents_linear.1.weight"])
    return v_ca, v_lat


@torch.no_grad()
def run_decoder_ref(
    sd: dict[str, torch.Tensor], ca_nm: torch.Tensor, z_lat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N, _ = ca_nm.shape
    cond = torch.zeros((B, N, 128), dtype=torch.float32)
    seqs = _lin(torch.cat([ca_nm, z_lat], dim=-1), sd["init_repr_factory.linear_out.weight"])
    inds = torch.arange(1, N + 1, dtype=torch.float32)
    sep = _bin_one_hot(inds[:, None] - inds[None, :], -(127 / 2.0 - 1), 127 / 2.0 - 1, 127)[None].expand(B, -1, -1, -1)
    dists = _bin_one_hot(torch.norm(ca_nm[:, :, None, :] - ca_nm[:, None, :, :], dim=-1), 0.1, 3.0, 30)
    pair = _lin(torch.cat([sep, dists], dim=-1), sd["pair_rep_factory.linear_out.weight"])
    for l in range(12):
        seqs = _transformer_block(sd, f"transformer_layers.{l}.", seqs, pair, cond, nheads=12)
    logits = _lin(_ln(seqs, sd["logit_linear.0.weight"], sd["logit_linear.0.bias"]), sd["logit_linear.1.weight"])
    coors = _lin(_ln(seqs, sd["struct_linear.0.weight"], sd["struct_linear.0.bias"]), sd["struct_linear.1.weight"])
    coors = coors.view(B, N, 37, 3)
    coors[:, :, 1, :] = 0.0
    coors = coors + ca_nm[:, :, None, :]
    return coors, logits


def make_fixture(n_binder: int = 24, n_target: int = 20, batch_size: int = 2, seed: int = 77):
    rng = np.random.default_rng(seed)
    x_target = np.zeros((n_target, 37, 3), dtype=np.float32)
    target_mask = np.zeros((n_target, 37), dtype=np.uint8)
    seq_target = (np.arange(n_target) % 20).astype(np.int32)
    target_chains = np.ones((n_target,), dtype=np.int32)
    target_pdb_idx = np.arange(1, n_target + 1, dtype=np.int32)
    target_hs = np.zeros((n_target,), dtype=np.float32)
    target_hs[[3, 7, 11, 15]] = 1.0

    # Synthetic helical target backbone in nanometers (N, CA, C, CB, O)
    for i in range(n_target):
        ca = np.array([0.23 * math.cos(i * 1.74), 0.23 * math.sin(i * 1.74), 0.15 * i - 1.5], dtype=np.float32)
        x_target[i, 0] = ca + np.array([-0.145, 0.01, -0.02], dtype=np.float32)
        x_target[i, 1] = ca
        x_target[i, 2] = ca + np.array([0.053, 0.142, 0.01], dtype=np.float32)
        x_target[i, 4] = ca + np.array([0.172, 0.165, -0.01], dtype=np.float32)
        target_mask[i, [0, 1, 2, 4]] = 1
        if seq_target[i] != 7:  # non-GLY gets CB
            x_target[i, 3] = ca + np.array([-0.05, -0.14, 0.04], dtype=np.float32)
            target_mask[i, 3] = 1

    # Synthetic precomputed target_concat_feats [n_target, 505] (also tests exact concat path)
    target_concat = rng.normal(0.0, 0.5, size=(n_target, 505)).astype(np.float32)
    xt_ca = rng.normal(0.0, 1.0, size=(batch_size, n_binder, 3)).astype(np.float32)
    xt_lat = rng.normal(0.0, 1.0, size=(batch_size, n_binder, 8)).astype(np.float32)
    xsc_ca = rng.normal(0.0, 0.8, size=(batch_size, n_binder, 3)).astype(np.float32)
    xsc_lat = rng.normal(0.0, 0.8, size=(batch_size, n_binder, 8)).astype(np.float32)
    dec_ca = rng.normal(0.0, 0.8, size=(batch_size, n_binder, 3)).astype(np.float32)
    dec_lat = rng.normal(0.0, 1.0, size=(batch_size, n_binder, 8)).astype(np.float32)

    return {
        "N_binder": n_binder, "N_target": n_target, "B": batch_size,
        "x_target": x_target, "target_mask": target_mask, "seq_target": seq_target,
        "target_chains": target_chains, "target_pdb_idx": target_pdb_idx,
        "target_hotspot_mask": target_hs, "target_concat_feats": target_concat,
        "xt_ca": xt_ca, "xt_lat": xt_lat, "xsc_ca": xsc_ca, "xsc_lat": xsc_lat,
        "dec_ca": dec_ca, "dec_lat": dec_lat,
    }


def compare_arr(name: str, ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float]:
    r = ref.astype(np.float64, copy=False).ravel()
    g = got.astype(np.float64, copy=False).ravel()
    max_abs = float(np.abs(r - g).max())
    rmse = float(np.sqrt(np.mean((r - g) ** 2)))
    denom = float(np.linalg.norm(r) * np.linalg.norm(g))
    cos = float(np.dot(r, g) / denom) if denom > 0.0 else 1.0
    print(f"  {name:16s}: max_abs={max_abs:.6e}  rmse={rmse:.6e}  cos={cos:.8f}")
    return max_abs, rmse, cos


def test_serve_stdio(binary: Path, weights: Path, ae_weights: Path, fix_dir: Path, work_dir: Path, pdb_path: Path) -> None:
    cmd = [str(binary), "serve", "--weights", str(weights), "--ae", str(ae_weights), "--fast"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready_line = proc.stdout.readline()
        assert ready_line, f"No ready banner; stderr={proc.stderr.read()}"
        ready = json.loads(ready_line)
        assert ready.get("event") == "ready" and ready.get("model") == "complexa", ready
        if sys.platform != "darwin":
            assert ready.get("vmm_active") is True, f"Expected vmm_active=True: {ready}"
        print(f"  [serve] ready: vmm_active={ready.get('vmm_active')} mode={ready['mode']}")

        def rpc(obj: dict) -> dict:
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, f"EOF on RPC {obj}"
            return json.loads(line)

        r_ping = rpc({"id": "p1", "op": "ping"})
        assert r_ping.get("ok") is True and r_ping.get("model") == "complexa", r_ping

        serve_out = work_dir / "serve_designs"
        r_des = rpc({
            "id": "d1",
            "op": "design",
            "target_pdb": str(pdb_path),
            "hotspots": "A:56,A:115",
            "binder_length": 32,
            "out_dir": str(serve_out),
            "n_designs": 2,
            "batch_size": 2,
            "steps": 5,
            "seed": 11,
        })
        assert r_des.get("ok") is True and len(r_des.get("pdbs", [])) == 2, r_des
        assert len(r_des.get("sequences", [])) == 2 and len(r_des["sequences"][0]) == 32, r_des
        for p in r_des["pdbs"]:
            assert Path(p).is_file() and Path(p).stat().st_size > 500, f"Bad PDB: {p}"
        print(f"  [serve] design ok: n_b={r_des['n_binder']} n_t={r_des['n_target']} elapsed={r_des['elapsed_ms']}ms seq0={r_des['sequences'][0][:16]}...")

        dec_out = work_dir / "serve_decode"
        r_dec = rpc({
            "id": "dec1",
            "op": "decode",
            "ca_nm_file": str(fix_dir / "dec_ca.f32"),
            "z_latent_file": str(fix_dir / "dec_lat.f32"),
            "n_res": 24,
            "batch_size": 2,
            "out_dir": str(dec_out),
        })
        assert r_dec.get("ok") is True and len(r_dec.get("pdbs", [])) == 2, r_dec
        print(f"  [serve] decode ok: elapsed={r_dec['elapsed_ms']}ms seq0={r_dec['sequences'][0]}")

        r_trim = rpc({"id": "t1", "op": "trim"})
        assert r_trim.get("ok") is True, r_trim
        print(f"  [serve] trim ok: reclaimed_mb={r_trim.get('reclaimed_mb')}")

        r_quit = rpc({"id": "q1", "op": "quit"})
        assert r_quit.get("ok") is True, r_quit
        proc.wait(timeout=15)
        assert proc.returncode == 0, f"serve rc={proc.returncode}: {proc.stderr.read()}"
    finally:
        if proc.poll() is None:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Proteina-Complexa FP32/BF16 oracle parity & serve verification")
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--ae-ckpt", required=True, type=Path)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--ae-weights", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--target-pdb", type=Path,
                    default=Path("tmp/wave2_research/Proteina-Complexa/assets/target_data/alpha_proteo_targets/4zxb_cropped.pdb"))
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    args = ap.parse_args()

    fix_dir = args.work_dir / "fixture"
    ref_dir = args.work_dir / "ref_fp32"
    fix_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_generate:
        _install_stubs()
        print("[oracle] Generating binder+target fixture (B=2, N_b=24, N_t=20)...")
        fx = make_fixture(24, 20, 2, seed=77)
        (fix_dir / "meta.txt").write_text(f"N_binder {fx['N_binder']}\nN_target {fx['N_target']}\nB {fx['B']}\n")
        for k in ("x_target", "target_hotspot_mask", "target_concat_feats",
                  "xt_ca", "xt_lat", "xsc_ca", "xsc_lat", "dec_ca", "dec_lat"):
            np.ascontiguousarray(fx[k], dtype=np.float32).tofile(fix_dir / f"{k}.f32")
        for k in ("seq_target", "target_chains", "target_pdb_idx"):
            np.ascontiguousarray(fx[k], dtype=np.int32).tofile(fix_dir / f"{k}.i32")
        np.ascontiguousarray(fx["target_mask"], dtype=np.uint8).tofile(fix_dir / "target_mask.u8")

        print(f"[oracle] Loading {args.ckpt} in FP32...")
        raw_dn = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)["state_dict"]
        sd_dn = {k[3:]: v.detach().to(torch.float32) for k, v in raw_dn.items() if k.startswith("nn.")}
        del raw_dn

        tgt_t = {
            "x_target": torch.from_numpy(fx["x_target"]),
            "target_mask": torch.from_numpy(fx["target_mask"]),
            "seq_target": torch.from_numpy(fx["seq_target"]),
            "target_chains": torch.from_numpy(fx["target_chains"]),
            "target_pdb_idx": torch.from_numpy(fx["target_pdb_idx"]),
            "target_hotspot_mask": torch.from_numpy(fx["target_hotspot_mask"]),
            "target_concat_feats": torch.from_numpy(fx["target_concat_feats"]),
        }
        xt_ca_t = torch.from_numpy(fx["xt_ca"])
        xt_lat_t = torch.from_numpy(fx["xt_lat"])
        xsc_ca_t = torch.from_numpy(fx["xsc_ca"])
        xsc_lat_t = torch.from_numpy(fx["xsc_lat"])

        print("[oracle] Running FP32 denoiser ref (self-cond & no-self-cond)...")
        v_ca_sc, v_lat_sc = run_denoiser_ref(sd_dn, xt_ca_t, xt_lat_t, xsc_ca_t, xsc_lat_t, 0.4, 0.25, tgt_t)
        v_ca_nosc, v_lat_nosc = run_denoiser_ref(sd_dn, xt_ca_t, xt_lat_t, None, None, 0.0, 0.0, tgt_t)

        print("[oracle] Running 10-step deterministic ODE rollout...")
        ts_ca = 1.0 - torch.logspace(-2.0, 0.0, 11).flip(0)
        ts_ca = (ts_ca - ts_ca.min()) / (ts_ca - ts_ca.min()).max()
        ts_lat = torch.linspace(0.0, 1.0, 11) ** 2.0
        cur_ca, cur_lat = xt_ca_t.clone(), xt_lat_t.clone()
        sc_ca, sc_lat = None, None
        for step in range(10):
            vc, vl = run_denoiser_ref(sd_dn, cur_ca, cur_lat, sc_ca, sc_lat,
                                      float(ts_ca[step]), float(ts_lat[step]), tgt_t)
            sc_ca = cur_ca + (1.0 - float(ts_ca[step])) * vc
            sc_lat = cur_lat + (1.0 - float(ts_lat[step])) * vl
            cur_ca = cur_ca + vc * float(ts_ca[step + 1] - ts_ca[step])
            cur_lat = cur_lat + vl * float(ts_lat[step + 1] - ts_lat[step])
        del sd_dn

        print(f"[oracle] Loading {args.ae_ckpt} in FP32 & running decoder ref...")
        raw_ae = torch.load(str(args.ae_ckpt), map_location="cpu", weights_only=False)["state_dict"]
        sd_dec = {k[8:]: v.detach().to(torch.float32) for k, v in raw_ae.items() if k.startswith("decoder.")}
        del raw_ae
        dec_coors, dec_logits = run_decoder_ref(sd_dec, torch.from_numpy(fx["dec_ca"]), torch.from_numpy(fx["dec_lat"]))

        for name, ten in [
            ("v_ca_sc", v_ca_sc), ("v_lat_sc", v_lat_sc),
            ("v_ca_nosc", v_ca_nosc), ("v_lat_nosc", v_lat_nosc),
            ("dec_coors_nm", dec_coors), ("dec_logits", dec_logits),
            ("ode10_ca", cur_ca), ("ode10_lat", cur_lat),
        ]:
            np.ascontiguousarray(ten.cpu().numpy(), dtype=np.float32).tofile(ref_dir / f"{name}.f32")
        print(f"[oracle] Reference generation complete -> {ref_dir}")

    if args.generate_only:
        return 0

    if not args.weights or not args.ae_weights or not args.binary:
        print("ERROR: --weights, --ae-weights, and --binary required", file=sys.stderr)
        return 2

    all_ok = True
    for mode_name, flags, is_exact in [
        ("exact-fp32", ["--exact"], True),
        ("fast-bf16-graph", ["--fast", "--graph"], False),
    ]:
        print(f"\n=== Checking mode: {mode_name} ===")
        out_dir = args.work_dir / f"cuda_{mode_name}"
        subprocess.run([
            str(args.binary), "verify",
            "--weights", str(args.weights),
            "--ae", str(args.ae_weights),
            "--fixture", str(fix_dir),
            "--out", str(out_dir),
            *flags,
        ], check=True)

        for k in ("v_ca_sc", "v_lat_sc", "v_ca_nosc", "v_lat_nosc", "dec_coors_nm", "dec_logits", "ode10_ca", "ode10_lat"):
            ref = np.fromfile(ref_dir / f"{k}.f32", dtype=np.float32)
            got = np.fromfile(out_dir / f"{k}.f32", dtype=np.float32)
            assert ref.shape == got.shape, f"Shape mismatch {k}: {ref.shape} vs {got.shape}"
            max_abs, rmse, cos = compare_arr(k, ref, got)

            if k == "dec_coors_nm":
                rmsd_ang = float(np.sqrt(np.mean(np.sum(((ref - got).reshape(-1, 3) * 10.0) ** 2, axis=-1))))
                print(f"  {'dec_atom37_rmsd':16s}: {rmsd_ang:.6e} A")
                if rmsd_ang > (2e-3 if is_exact else 5e-2):
                    all_ok = False
            elif k == "dec_logits":
                aa_ref = ref.reshape(-1, 20).argmax(axis=-1)
                aa_got = got.reshape(-1, 20).argmax(axis=-1)
                match = float(np.mean(aa_ref == aa_got))
                print(f"  {'dec_aa_match':16s}: {match * 100.0:.2f}% ({int((aa_ref == aa_got).sum())}/{len(aa_ref)})")
                if match < (1.0 if is_exact else 0.95):
                    all_ok = False
            elif k == "ode10_ca":
                rmsd_ang = float(np.sqrt(np.mean(np.sum(((ref - got).reshape(-1, 3) * 10.0) ** 2, axis=-1))))
                print(f"  {'ode10_ca_rmsd':16s}: {rmsd_ang:.6e} A")
                if rmsd_ang > (1e-2 if is_exact else 5e-1):
                    all_ok = False
            elif is_exact:
                if max_abs > 2e-4 or cos < 0.9999999:
                    all_ok = False
            else:
                if cos < 0.995:
                    all_ok = False

    print("\n=== Checking resident `vprot-complexa serve` JSON-over-stdio daemon ===")
    test_serve_stdio(args.binary, args.weights, args.ae_weights, fix_dir, args.work_dir, args.target_pdb)

    if not all_ok:
        print("\n[oracle] FAILED tolerance gate!", file=sys.stderr)
        return 1
    print("\n[oracle] ALL PARITY & SERVE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
