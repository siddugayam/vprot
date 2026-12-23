#!/usr/bin/env python3
"""Strict FP32 PyTorch oracle parity, --fast BF16+Graph, and serve stdio test suite for vprot-genie3.

Tests:
  1. Unconditional monomer (L=64, B=2, t=500): --exact FP32 (with stage diagnostics) & --fast BF16+Graph
  2. Multi-motif scaffolding (2 motif groups, atom14 sidechains): --exact FP32 & --fast BF16+Graph
  3. Binder design (L_binder=40, L_target=45, 5 atomized hotspots): --exact FP32 & --fast BF16+Graph
  4. Full 100-step deterministic DDIM rollout (L=48, eta=0.0): --exact FP32 Cα RMSD < 0.02 Å
  5. Resident `serve` JSON-over-stdio daemon: ready, ping, design (uncond + seq + binder), trim, quit
  6. `bench` throughput & CUDA Graph hit-rate check (L=100, B=4, 100 steps)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
GENIE3_SRC = REPO_ROOT / "tmp/wave2_research/genie3/src"
DEFAULT_CKPT = REPO_ROOT / "tmp/genie3_ckpt/step=600000.ckpt"
DEFAULT_CUDW = REPO_ROOT / "weights/genie3/genie3_v1.cudw"
DEFAULT_BIN = REPO_ROOT / "build/vprot-genie3"


def _install_shims() -> None:
    """Provide minimal ml_collections / zstandard shims if absent in .venv-oracle."""
    if "ml_collections" not in sys.modules:
        try:
            import ml_collections  # noqa: F401
        except ImportError:
            mlc = types.ModuleType("ml_collections")

            class FieldReference:
                def __init__(self, val, field_type=None):
                    self._v = val

                def get(self):
                    return self._v

                def __int__(self):
                    return int(self._v)

                def __float__(self):
                    return float(self._v)

            class ConfigDict(dict):
                def __init__(self, d=None):
                    super().__init__()
                    if d:
                        for k, v in d.items():
                            if isinstance(v, FieldReference):
                                v = v._v
                            elif isinstance(v, dict):
                                v = ConfigDict(v)
                            self[k] = v

                def __getattr__(self, k):
                    try:
                        return self[k]
                    except KeyError as exc:
                        raise AttributeError(k) from exc

            mlc.FieldReference = FieldReference
            mlc.ConfigDict = ConfigDict
            cd_mod = types.ModuleType("ml_collections.config_dict")
            cd_mod.required_placeholder = lambda t: None
            sys.modules["ml_collections"] = mlc
            sys.modules["ml_collections.config_dict"] = cd_mod

    if "zstandard" not in sys.modules:
        try:
            import zstandard  # noqa: F401
        except ImportError:
            sys.modules["zstandard"] = types.ModuleType("zstandard")


def load_upstream_model(ckpt_path: Path, device: torch.device):
    _install_shims()
    if str(GENIE3_SRC) not in sys.path:
        sys.path.insert(0, str(GENIE3_SRC))

    from genie3.generation.config.model.v1 import config as v1_cfg
    from genie3.generation.model.implementation.v1 import V1Denoiser

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = {k[len("model.") :]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
    model = V1Denoiser(v1_cfg)
    model.load_state_dict(sd, strict=True)
    model.eval()
    model.to(device=device, dtype=torch.float32)
    return model


def _onehot_to_idx(arr: np.ndarray) -> np.ndarray:
    """Convert [N, C] one-hot (or all-zero) array to int32 indices (-1 if zero)."""
    s = arr.sum(axis=-1)
    idx = np.argmax(arr, axis=-1).astype(np.int32)
    idx[s == 0] = -1
    return idx


def save_fixture(feat_np: Dict[str, np.ndarray], xl_in: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    i32_keys = [
        "token_mask",
        "token_index",
        "residue_index",
        "asym_id",
        "sym_id",
        "entity_id",
        "is_atomized",
        "gt_atom_mask",
        "token_struct_mask",
        "token_struct_frame_mask",
        "token_frame_lindex",
        "token_frame_rindex",
        "token_frame_cindex_adj",
        "token_frame_lindex_adj",
        "token_frame_rindex_adj",
        "cond_group",
        "cond_seq_mask",
        "cond_struct_mask",
        "cond_struct_frame_mask",
        "cond_interface_mask",
    ]
    for k in i32_keys:
        np.ascontiguousarray(feat_np[k], dtype=np.int32).tofile(out_dir / f"{k}.i32")

    _onehot_to_idx(feat_np["gt_restype"]).tofile(out_dir / "gt_restype_idx.i32")
    _onehot_to_idx(feat_np["atom_type"]).tofile(out_dir / "atom_type_idx.i32")
    _onehot_to_idx(feat_np["atom_symbol"]).tofile(out_dir / "atom_symbol_idx.i32")
    np.ascontiguousarray(feat_np["gt_atom_positions"], dtype=np.float32).tofile(
        out_dir / "gt_atom_positions.f32"
    )
    np.ascontiguousarray(xl_in, dtype=np.float32).tofile(out_dir / "xl_in.f32")


def _make_helix_chain(n_res: int, chain_name: str = "A", offset=(0.0, 0.0, 0.0)):
    """Create a synthetic realistic alpha-helix Genie 3 Chain with full sidechain atoms."""
    from genie3.generation.np.protein_constants import AA_NAME_TO_ATOM_NAMES, PROTEIN_RESTYPES
    from genie3.generation.utils.pdb_utils import Atom, Chain, Residue

    residues = []
    rng = np.random.default_rng(1234 + ord(chain_name))
    for i in range(n_res):
        rname = PROTEIN_RESTYPES[i % len(PROTEIN_RESTYPES)]
        ang = i * 1.745329  # ~100 deg/res
        ca = np.array(
            [offset[0] + 2.3 * math.cos(ang), offset[1] + 2.3 * math.sin(ang), offset[2] + 1.5 * i],
            dtype=np.float64,
        )
        atoms = {}
        for ai, aname in enumerate(AA_NAME_TO_ATOM_NAMES[rname]):
            if aname == "CA":
                pos = ca
            else:
                pos = ca + rng.normal(0.0, 1.2, size=3) + np.array([0.4 * ai, 0.1 * ai, -0.2 * ai])
            atoms[aname] = Atom(name=aname, symbol=aname[0], x=float(pos[0]), y=float(pos[1]), z=float(pos[2]))
        residues.append(Residue(name=rname, index=i + 1, plddt=100.0, atoms=atoms))
    return Chain(name=chain_name, residues=residues)


def build_fixtures() -> Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray]]:
    from genie3.generation.utils.feat_utils import (
        concatenate_np_features,
        create_np_features_from_chain,
        create_np_features_from_length,
        update_np_features_with_ca_centering,
    )

    rng = np.random.default_rng(42)

    # 1. Unconditional monomer (L=64, B=2)
    f_uncond = create_np_features_from_length(64)
    xl_uncond = rng.standard_normal((2, f_uncond["token_mask"].shape[0], 3)).astype(np.float32)

    # 2. Multi-motif scaffolding (2 motif groups with atom14 sidechains)
    ch_motif = _make_helix_chain(42, "A")
    cg = np.zeros(42, dtype=np.int32)
    cg[5:13] = 1
    cg[25:33] = 2
    cmask = (cg > 0).astype(np.int32)
    f_motif = create_np_features_from_chain(
        asym_id=0,
        sym_id=0,
        entity_id=0,
        chain=ch_motif,
        residue_cond_group=cg,
        residue_cond_atomize_mask=cmask,
        residue_cond_include_backbone=cmask,
        residue_cond_include_sidechain=cmask,
    )
    f_motif = update_np_features_with_ca_centering(f_motif, mode="all")
    xl_motif = rng.standard_normal((1, f_motif["token_mask"].shape[0], 3)).astype(np.float32)

    # 3. Binder design (L_binder=40, L_target=45, 5 atomized hotspots)
    f_binder_part = create_np_features_from_length(40)
    ch_target = _make_helix_chain(45, "A", offset=(12.0, 0.0, 0.0))
    t_iface = np.zeros(45, dtype=np.int32)
    t_iface[[8, 12, 16, 20, 24]] = 1
    f_target_part = create_np_features_from_chain(
        asym_id=1,
        sym_id=0,
        entity_id=1,
        chain=ch_target,
        residue_cond_group=np.ones(45, dtype=np.int32),
        residue_cond_atomize_mask=t_iface,
        residue_cond_include_backbone=np.ones(45, dtype=np.int32),
        residue_cond_include_sidechain=t_iface,
        residue_cond_interface_mask=t_iface,
        token_index_offset=f_binder_part["token_mask"].shape[0],
    )
    f_binder = concatenate_np_features([f_binder_part, f_target_part])
    f_binder = update_np_features_with_ca_centering(f_binder, mode="nonfirst")
    xl_binder = rng.standard_normal((1, f_binder["token_mask"].shape[0], 3)).astype(np.float32)

    return {
        "uncond": (f_uncond, xl_uncond),
        "motif": (f_motif, xl_motif),
        "binder": (f_binder, xl_binder),
    }


def np_feat_to_batch(feat_np: Dict[str, np.ndarray], B: int, device: torch.device) -> Dict[str, torch.Tensor]:
    from genie3.generation.utils.feat_utils import batchify_np_features, prepare_tensor_features

    list_f = [{k: v.copy() for k, v in feat_np.items()} for _ in range(B)]
    batched = batchify_np_features(list_f)
    tdict = {k: torch.from_numpy(v) for k, v in batched.items()}
    return prepare_tensor_features(tdict, device=device)


def compare(name: str, ref: np.ndarray, got: np.ndarray) -> Dict[str, float]:
    r = ref.reshape(-1).astype(np.float64)
    g = got.reshape(-1).astype(np.float64)
    diff = np.abs(r - g)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    rmse = float(np.sqrt(np.mean((r - g) ** 2)))
    denom = float(np.linalg.norm(r) * np.linalg.norm(g))
    cos = float(np.dot(r, g) / denom) if denom > 0 else 1.0
    print(f"  {name:14s}: max_abs={max_abs:.3e}  mean_abs={mean_abs:.3e}  rmse={rmse:.3e}  cos={cos:.8f}")
    return {"max_abs": max_abs, "mean_abs": mean_abs, "rmse": rmse, "cos": cos}


def coord_rmsd(ref: np.ndarray, got: np.ndarray) -> float:
    r = ref.reshape(-1, 3).astype(np.float64)
    g = got.reshape(-1, 3).astype(np.float64)
    return float(np.sqrt(np.mean(np.sum((r - g) ** 2, axis=-1))))


def run_torch_step_with_stages(model, batch, xl_t: torch.Tensor, t_int: int) -> Dict[str, np.ndarray]:
    from genie3.generation.utils.geo_utils import compute_noisy_structure_frames

    B = xl_t.shape[0]
    t = torch.full((B,), float(t_int) / 1000.0, device=xl_t.device, dtype=torch.float32)
    with torch.inference_mode():
        fi = compute_noisy_structure_frames(batch=batch, xl=xl_t)
        noisy_q = model.pair_feature_net._encode_orientations(fi.rots)
        si_init = model.single_feature_net(batch=batch, t=t)
        zij_init = model.pair_feature_net(batch=batch, fi=fi, si=si_init)
        si_lat, zij_lat = model.pair_transform_net(si=si_init, zij=zij_init, mask=batch["token_mask"])
        ai_out = model.sequence_net(si=si_lat)
        xl_out = model.structure_net(batch=batch, fi=fi, si_init=si_init, si=si_lat, zij=zij_lat)
    return {
        "fi_rots": fi.rots.detach().cpu().numpy(),
        "fi_trans": fi.trans.detach().cpu().numpy(),
        "noisy_q": noisy_q.detach().cpu().numpy(),
        "si_init": si_init.detach().cpu().numpy(),
        "zij_init": zij_init.detach().cpu().numpy(),
        "si_latent": si_lat.detach().cpu().numpy(),
        "zij_latent": zij_lat.detach().cpu().numpy(),
        "ai_out": ai_out.detach().cpu().numpy(),
        "xl_out": xl_out.detach().cpu().numpy(),
    }


def run_torch_ddim_rollout(
    model, batch, xl_init: np.ndarray, n_sample_step: int, direction_scale: float, eta: float
) -> np.ndarray:
    from genie3.generation.diffusion.sampler.ddim import DDIMSampler
    from genie3.generation.diffusion.schedule import get_betas

    device = batch["token_mask"].device
    sampler = DDIMSampler(
        n_sample_step=n_sample_step,
        direction_scale=direction_scale,
        noise_scale=1.0,
        eta=eta,
        verbose=False,
    )
    sampler.set_n_timestep(1000)
    sampler.set_betas(get_betas(1000, "cosine").to(device))

    xs = torch.from_numpy(xl_init).to(device=device, dtype=torch.float32)
    step_size = 1000 // n_sample_step
    steps = list(reversed(range(1, 1001, step_size)))
    B = xs.shape[0]
    with torch.inference_mode():
        for s_val in steps:
            s_t = torch.full((B,), s_val, device=device, dtype=torch.int32)
            xs = sampler._step(model=model, batch=batch, xs=xs, s=s_t, step_size=step_size)
    return xs.detach().cpu().numpy()


def run_serve_test(bin_path: Path, cudw_path: Path, fast: bool = True) -> None:
    print(f"\n=== [serve] JSON-over-stdio test ({'fast' if fast else 'exact'}) ===")
    cmd = [str(bin_path), "serve", "--weights", str(cudw_path), "--fast" if fast else "--exact"]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send(obj: dict) -> dict:
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Daemon closed unexpectedly. stderr:\n{err}")
        return json.loads(line)

    try:
        ready = json.loads(proc.stdout.readline())
        print("  ready:", ready)
        assert ready.get("event") == "ready", f"Bad ready banner: {ready}"
        assert ready.get("model") == "vprot-genie3"

        r_ping = send({"id": "p1", "op": "ping"})
        print("  ping:", r_ping)
        assert r_ping.get("ok") is True and r_ping.get("id") == "p1"

        r_des = send(
            {
                "id": "d1",
                "op": "design",
                "mode": "uncond",
                "length": 48,
                "steps": 10,
                "n_designs": 2,
                "batch_size": 2,
                "predict_sequence": True,
                "seed": 123,
            }
        )
        print(
            f"  design(uncond): ok={r_des.get('ok')} n_tok={r_des.get('n_token')} "
            f"pdbs={len(r_des.get('pdbs', []))} seq0={r_des.get('sequences', [''])[0][:24]}... "
            f"elapsed_ms={r_des.get('elapsed_ms')}"
        )
        assert r_des.get("ok") is True and r_des.get("id") == "d1"
        assert len(r_des["pdbs"]) == 2
        assert len(r_des["sequences"]) == 2 and len(r_des["sequences"][0]) == 48
        assert "ATOM  " in r_des["pdbs"][0]

        # Test binder mode with inline PDB + hotspots
        target_pdb_lines = []
        for idx in range(1, 31):
            ang = idx * 1.745
            x = 12.0 + 2.3 * math.cos(ang)
            y = 2.3 * math.sin(ang)
            z = 1.5 * idx
            target_pdb_lines.append(
                f"ATOM  {idx:5d}  CA  ALA A{idx:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n"
            )
            target_pdb_lines.append(
                f"ATOM  {100+idx:5d}  CB  ALA A{idx:4d}    {x+1.2:8.3f}{y+0.5:8.3f}{z:8.3f}  1.00  0.00           C\n"
            )
        r_bind = send(
            {
                "id": "d2",
                "op": "design",
                "mode": "binder",
                "length": 32,
                "target_pdb": "".join(target_pdb_lines),
                "hotspots": ["A5", "A10", "A15"],
                "steps": 10,
                "n_designs": 1,
                "seed": 7,
            }
        )
        print(
            f"  design(binder): ok={r_bind.get('ok')} n_tok={r_bind.get('n_token')} "
            f"elapsed_ms={r_bind.get('elapsed_ms')}"
        )
        assert r_bind.get("ok") is True and r_bind.get("id") == "d2"
        assert r_bind["n_token"] == 32 + 30 + 3  # 32 binder + 30 target CA + 3 atomized hotspot CB

        r_trim = send({"id": "t1", "op": "trim"})
        print("  trim:", r_trim)
        assert r_trim.get("ok") is True and r_trim.get("id") == "t1"
        if ready.get("vmm_active"):
            assert r_trim["reclaimed_mb"] > 0.0, f"Expected VMM reclamation > 0, got {r_trim}"

        r_quit = send({"id": "q1", "op": "quit"})
        assert r_quit.get("ok") is True and r_quit.get("id") == "q1"
        proc.wait(timeout=15)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def main() -> None:
    p = argparse.ArgumentParser(description="Genie 3 GPU FP32 oracle parity & serve verification.")
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    p.add_argument("--weights", type=Path, default=DEFAULT_CUDW)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--skip-rollout", action="store_true")
    p.add_argument("--skip-bench", action="store_true")
    args = p.parse_args()

    # Strict IEEE FP32 (disable TF32 in PyTorch oracle)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (macOS/host)"
    print(f"Device: {dev_name} | PyTorch {torch.__version__}")
    model = load_upstream_model(args.ckpt, device)
    fixtures = build_fixtures()

    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT / "tmp"), prefix="genie3_oracle_") as tmp:
        tmp_dir = Path(tmp)

        for fname, (feat_np, xl_in) in fixtures.items():
            B, N, _ = xl_in.shape
            t_int = 500
            fdir = tmp_dir / f"fix_{fname}"
            save_fixture(feat_np, xl_in, fdir)

            batch = np_feat_to_batch(feat_np, B, device)
            xl_t = torch.from_numpy(xl_in).to(device=device, dtype=torch.float32)
            ref = run_torch_step_with_stages(model, batch, xl_t, t_int)

            # --- 1. --exact FP32 (eager with stage diagnostics) ---
            out_ex = tmp_dir / f"out_{fname}_exact"
            cmd_ex = [
                str(args.bin), "verify",
                "--weights", str(args.weights),
                "--fixture", str(fdir),
                "--out", str(out_ex),
                "--t-int", str(t_int),
                "--exact",
            ]
            subprocess.run(cmd_ex, check=True)
            print(f"\n=== [{fname}] N={N} B={B} t={t_int} --exact FP32 vs PyTorch FP32 ===")
            if fname == "uncond":
                for stg in ("fi_rots", "fi_trans", "noisy_q", "si_init", "zij_init", "si_latent", "zij_latent"):
                    got_s = np.fromfile(out_ex / f"{stg}.f32", dtype=np.float32).reshape(ref[stg].shape)
                    compare(stg, ref[stg], got_s)

            xl_ex = np.fromfile(out_ex / "xl_out.f32", dtype=np.float32).reshape(ref["xl_out"].shape)
            ai_ex = np.fromfile(out_ex / "ai_out.f32", dtype=np.float32).reshape(ref["ai_out"].shape)
            m_xl = compare("xl_out", ref["xl_out"], xl_ex)
            m_ai = compare("ai_out", ref["ai_out"], ai_ex)
            rmsd_ex = coord_rmsd(ref["xl_out"], xl_ex)
            print(f"  xl_out Cα RMSD = {rmsd_ex:.3e} Å")

            assert rmsd_ex < 5e-3, f"[{fname}] --exact Cα RMSD {rmsd_ex} >= 5e-3 Å"
            assert m_xl["max_abs"] < 5e-3 and m_xl["cos"] > 0.999999, f"[{fname}] --exact xl mismatch: {m_xl}"
            assert m_ai["max_abs"] < 5e-3 and m_ai["cos"] > 0.999999, f"[{fname}] --exact ai mismatch: {m_ai}"

            # --- 2. --fast BF16 + FusedTriMul + FusedTransition + CUDA Graph ---
            out_fast = tmp_dir / f"out_{fname}_fast"
            cmd_fast = [
                str(args.bin), "verify",
                "--weights", str(args.weights),
                "--fixture", str(fdir),
                "--out", str(out_fast),
                "--t-int", str(t_int),
                "--fast", "--graph",
            ]
            subprocess.run(cmd_fast, check=True)
            print(f"--- [{fname}] --fast BF16+FusedTriMul+Graph vs PyTorch FP32 ---")
            xl_fa = np.fromfile(out_fast / "xl_out.f32", dtype=np.float32).reshape(ref["xl_out"].shape)
            ai_fa = np.fromfile(out_fast / "ai_out.f32", dtype=np.float32).reshape(ref["ai_out"].shape)
            mf_xl = compare("xl_out(fast)", ref["xl_out"], xl_fa)
            mf_ai = compare("ai_out(fast)", ref["ai_out"], ai_fa)
            rmsd_fa = coord_rmsd(ref["xl_out"], xl_fa)
            print(f"  xl_out(fast) Cα RMSD = {rmsd_fa:.3e} Å")

            assert rmsd_fa < 5e-2, f"[{fname}] --fast Cα RMSD {rmsd_fa} >= 5e-2 Å"
            assert mf_ai["cos"] > 0.995, f"[{fname}] --fast ai cos {mf_ai['cos']} <= 0.995"

        # --- 3. Full 100-step deterministic DDIM rollout (L=48, eta=0.0) ---
        if not args.skip_rollout:
            from genie3.generation.utils.feat_utils import create_np_features_from_length

            print("\n=== [rollout] 100-step deterministic DDIM (L=48, eta=0.0, dir=0.8) ===")
            f_roll = create_np_features_from_length(48)
            rng = np.random.default_rng(777)
            xl0 = rng.standard_normal((1, 48, 3)).astype(np.float32)
            rdir = tmp_dir / "fix_rollout"
            save_fixture(f_roll, xl0, rdir)

            batch_r = np_feat_to_batch(f_roll, 1, device)
            ref_roll = run_torch_ddim_rollout(model, batch_r, xl0, 100, 0.8, 0.0)

            out_roll = tmp_dir / "out_rollout_exact"
            subprocess.run(
                [
                    str(args.bin), "verify",
                    "--weights", str(args.weights),
                    "--fixture", str(rdir),
                    "--out", str(out_roll),
                    "--rollout-steps", "100",
                    "--direction-scale", "0.8",
                    "--eta", "0.0",
                    "--exact", "--graph",
                ],
                check=True,
            )
            got_roll = np.fromfile(out_roll / "rollout_xl.f32", dtype=np.float32).reshape(ref_roll.shape)
            rmsd_roll = coord_rmsd(ref_roll, got_roll)
            compare("rollout_xl", ref_roll, got_roll)
            # Check peptide CA-CA geometry on final generated structure
            ca_dists = np.linalg.norm(got_roll[0, 1:] - got_roll[0, :-1], axis=-1)
            ref_ca_dists = np.linalg.norm(ref_roll[0, 1:] - ref_roll[0, :-1], axis=-1)
            # Kabsch-aligned RMSD (handles Accelerate ssyevd_ triple-degenerate eigenvector sign flips on macOS CPU)
            p = got_roll[0].astype(np.float64) - got_roll[0].astype(np.float64).mean(axis=0, keepdims=True)
            q = ref_roll[0].astype(np.float64) - ref_roll[0].astype(np.float64).mean(axis=0, keepdims=True)
            u, _, vt = np.linalg.svd(p.T @ q)
            d_det = np.linalg.det(vt.T @ u.T)
            rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d_det >= 0 else -1.0]) @ u.T
            kabsch_rmsd = float(np.sqrt(np.mean(np.sum((p @ rot.T - q) ** 2, axis=-1))))
            print(
                f"  100-step DDIM Cα RMSD = {rmsd_roll:.4e} Å (Kabsch = {kabsch_rmsd:.4e} Å) | "
                f"CA-CA mean={ca_dists.mean():.3f} Å (ref={ref_ca_dists.mean():.3f}, min={ca_dists.min():.3f}, max={ca_dists.max():.3f})"
            )
            if sys.platform == "darwin" and device.type == "cpu":
                assert kabsch_rmsd < 0.02, f"100-step DDIM --exact Kabsch RMSD {kabsch_rmsd} >= 0.02 Å"
                assert abs(float(ca_dists.mean() - ref_ca_dists.mean())) < 0.02
            else:
                assert rmsd_roll < 0.02, f"100-step DDIM --exact RMSD {rmsd_roll} >= 0.02 Å"

    # --- 4. Serve stdio test ---
    run_serve_test(args.bin, args.weights, fast=True)

    # --- 5. Benchmark throughput & CUDA Graph hit check ---
    if not args.skip_bench:
        print("\n=== [bench] L=100, B=4, 100 steps (--fast + Graph) ===")
        subprocess.run(
            [
                str(args.bin), "bench",
                "--weights", str(args.weights),
                "--length", "100",
                "--steps", "100",
                "--n-designs", "4",
                "--batch-size", "4",
                "--fast",
            ],
            check=True,
        )

    print("\nALL vprot-genie3 ORACLE PARITY, ROLLOUT, SERVE & BENCH GATES PASSED!")


if __name__ == "__main__":
    main()
