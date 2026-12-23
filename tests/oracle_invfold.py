#!/usr/bin/env python3
"""Strict IEEE FP32 (--exact) + BF16 (--fast) + JSON stdio (--serve) oracle parity suite
for native CUDA `vprot-esm-if1` and `vprot-caliby` against upstream PyTorch references.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VPROT_ROOT = Path(__file__).resolve().parents[1]
TMP_ROOT = VPROT_ROOT / "tmp"
os.environ.setdefault("TMPDIR", str(TMP_ROOT))
os.environ.setdefault("HF_HOME", str(TMP_ROOT / "hf"))
os.environ.setdefault("TORCH_HOME", str(TMP_ROOT / "torch"))

ESM_SRC = TMP_ROOT / "invfold_upstream" / "esm"
CALIBY_SRC = TMP_ROOT / "invfold_upstream" / "caliby"
ESM_CKPT = TMP_ROOT / "invfold_ckpt" / "esm_if1_gvp4_t16_142M_UR50.pt"
CALIBY_CKPT = TMP_ROOT / "invfold_ckpt" / "caliby.ckpt"
ESM_CUDW = VPROT_ROOT / "weights" / "invfold" / "esm_if1.cudw"
CALIBY_CUDW = VPROT_ROOT / "weights" / "invfold" / "caliby.cudw"
DEFAULT_PDB = ESM_SRC / "examples" / "inverse_folding" / "data" / "5YH2.pdb"
DEFAULT_BIN_DIR = VPROT_ROOT / "build"


# ============================================================================
# Shared Helpers
# ============================================================================


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(af, bf) / (na * nb))


def parse_pdb_backbone(pdb_path: Path, chain: str | None = None):
    """Minimal PDB backbone (N, CA, C, O) parser matching pdb_quiver.hpp."""
    aa3_to_1 = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
        "UNK": "X", "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
    }
    residues: dict[tuple[str, int, str], dict[str, Any]] = {}
    order: list[tuple[str, int, str]] = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if len(line) < 54 or not line.startswith("ATOM"):
                continue
            alt = line[16]
            if alt not in (" ", "A", "1"):
                continue
            aname = line[12:16].strip()
            if aname not in ("N", "CA", "C", "O"):
                continue
            ch = line[21]
            if chain is not None and ch != chain:
                continue
            resno = int(line[22:26])
            icode = line[26]
            aa3 = line[17:20].strip()
            key = (ch, resno, icode)
            if key not in residues:
                residues[key] = {
                    "chain": ch,
                    "resno": resno,
                    "aa1": aa3_to_1.get(aa3, "X"),
                    "atoms": np.full((4, 3), np.nan, dtype=np.float32),
                }
                order.append(key)
            aidx = {"N": 0, "CA": 1, "C": 2, "O": 3}[aname]
            residues[key]["atoms"][aidx] = [
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ]
    coords4 = np.stack([residues[k]["atoms"] for k in order], axis=0)  # [L, 4, 3]
    seq = "".join(residues[k]["aa1"] for k in order)
    chains = [residues[k]["chain"] for k in order]
    return coords4, seq, chains


def run_serve_smoke(bin_path: Path, cudw_path: Path, model_name: str, pdb_path: Path, mode: str, extra_design: dict[str, Any]):
    cmd = [str(bin_path), "serve", "--weights", str(cudw_path), f"--{mode}", "--model-name", model_name]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        ready_line = proc.stdout.readline().strip()
        assert ready_line, f"{model_name} emitted empty startup banner. stderr={proc.stderr.read() if proc.stderr else ''}"
        ready = json.loads(ready_line)
        assert ready.get("event") == "ready", f"Unexpected ready banner: {ready}"
        assert ready.get("precision") == mode, f"Unexpected precision in banner: {ready}"

        def rpc(payload: dict[str, Any]) -> dict[str, Any]:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            resp_line = proc.stdout.readline().strip()
            assert resp_line, f"{model_name} died on op={payload.get('op')}. stderr={proc.stderr.read() if proc.stderr else ''}"
            resp = json.loads(resp_line)
            assert resp.get("ok") is True, f"{model_name} op={payload.get('op')} failed: {resp}"
            return resp

        ping_r = rpc({"id": "p1", "op": "ping"})
        score_r = rpc({"id": "s1", "op": "score", "pdb_path": str(pdb_path), **{k: v for k, v in extra_design.items() if k in ("chain",)} })
        design_r = rpc({"id": "d1", "op": "design", "pdb_path": str(pdb_path), "num_seqs": 4, "seed": 42, **extra_design})
        assert len(design_r["sequences"]) == 4
        trim_r = rpc({"id": "t1", "op": "trim"})
        bye_r = rpc({"id": "q1", "op": "quit"})
        assert bye_r.get("event") == "bye"
        rc = proc.wait(timeout=10)
        assert rc == 0, f"{model_name} serve exited with rc={rc}"
        return {"ready": ready, "ping": ping_r, "score": score_r, "design": design_r, "trim": trim_r}
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# ============================================================================
# ESM-IF1 Upstream PyTorch Oracle & Parity Verification
# ============================================================================


def _install_pyg_shim() -> None:
    """Minimal exact shim for torch_geometric.nn.MessagePassing (aggr='mean', source_to_target)
    and biotite>=1.0 filter_backbone alias."""
    import biotite.structure as _bs
    if not hasattr(_bs, "filter_backbone") and hasattr(_bs, "filter_peptide_backbone"):
        _bs.filter_backbone = _bs.filter_peptide_backbone  # type: ignore[attr-defined]
    if "torch_geometric.nn" in sys.modules:
        return

    class MessagePassing(nn.Module):
        def __init__(self, aggr: str = "add"):
            super().__init__()
            self.aggr = aggr

        def propagate(self, edge_index: torch.Tensor, **kwargs):
            src, dst = edge_index[0], edge_index[1]
            s = kwargs["s"]
            v = kwargs["v"]
            edge_attr = kwargs["edge_attr"]
            num_nodes = s.shape[0]
            msg = self.message(
                s_i=s[dst], v_i=v[dst],
                s_j=s[src], v_j=v[src],
                edge_attr=edge_attr,
            )
            out = msg.new_zeros((num_nodes, msg.shape[1]))
            out.index_add_(0, dst, msg)
            if self.aggr == "mean":
                deg = msg.new_zeros((num_nodes,))
                deg.index_add_(0, dst, torch.ones(dst.shape[0], dtype=msg.dtype, device=msg.device))
                out = out / deg.clamp(min=1.0).unsqueeze(-1)
            return out

    tg = types.ModuleType("torch_geometric")
    tg_nn = types.ModuleType("torch_geometric.nn")
    tg_nn.MessagePassing = MessagePassing  # type: ignore[attr-defined]
    tg.nn = tg_nn  # type: ignore[attr-defined]
    sys.modules["torch_geometric"] = tg
    sys.modules["torch_geometric.nn"] = tg_nn


def run_esm_if1_oracle(pdb_path: Path, chain: str, bin_dir: Path, work_dir: Path, device: str, cpu_oracle_only: bool) -> dict[str, Any]:
    print("\n================ ESM-IF1 ORACLE PARITY ================")
    _install_pyg_shim()
    if str(ESM_SRC) not in sys.path:
        sys.path.insert(0, str(ESM_SRC))
    import esm
    import esm.inverse_folding.util as esm_util

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model_data = torch.load(str(ESM_CKPT), map_location="cpu", weights_only=False)
    model, alphabet = esm.pretrained.load_model_and_alphabet_core("esm_if1_gvp4_t16_142M_UR50", model_data)
    model = model.eval().to(device)

    coords4, seq, _ = parse_pdb_backbone(pdb_path, chain=chain)
    coords3 = coords4[:, :3, :].astype(np.float32)  # [L, 3, 3] (N, CA, C)
    L = len(seq)
    print(f"PDB={pdb_path.name} chain={chain} L={L} seq[:20]={seq[:20]}")

    batch_converter = esm_util.CoordBatchConverter(alphabet)
    batch_coords, confidence, _, tokens, padding_mask = batch_converter([(coords3, None, seq)], device=device)
    prev_output_tokens = tokens[:, :-1]
    target = tokens[:, 1:]

    with torch.no_grad():
        enc_out_dict = model.encoder(batch_coords, padding_mask, confidence)
        # [L+2, 1, 512] -> [L+2, 512]
        ref_enc_out = enc_out_dict["encoder_out"][0][:, 0, :].cpu().numpy().astype(np.float32)
        logits_bct, _ = model.decoder(prev_output_tokens, encoder_out=enc_out_dict)
        # [1, 35, L] -> [L, 35]
        ref_logits = logits_bct[0].transpose(0, 1).cpu().numpy().astype(np.float32)
        ref_nll = F.cross_entropy(logits_bct, target, reduction="none")[0].cpu().numpy().astype(np.float32)
        ref_ll = float(-np.mean(ref_nll))

        # Greedy autoregressive sampling using exact incremental_state
        sampled_tokens = torch.full((1, 1 + L), alphabet.get_idx("<mask>"), dtype=torch.long, device=device)
        sampled_tokens[0, 0] = alphabet.get_idx("<cath>")
        inc_state: dict[str, Any] = {}
        for i in range(1, L + 1):
            step_logits, _ = model.decoder(sampled_tokens[:, :i], enc_out_dict, incremental_state=inc_state)
            next_tok = step_logits[0, :, 0].argmax(dim=-1)
            sampled_tokens[0, i] = next_tok
        ref_greedy = sampled_tokens[0, 1:].cpu().numpy().astype(np.int32)

    print(f"PyTorch ESM-IF1 oracle: ll={ref_ll:.6f}, greedy[:20]={''.join(alphabet.get_tok(int(t)) for t in ref_greedy[:20])}")

    fix_dir = work_dir / "esm_if1"
    fix_dir.mkdir(parents=True, exist_ok=True)
    coords3.tofile(fix_dir / "coords.f32")
    target[0].cpu().numpy().astype(np.int32).tofile(fix_dir / "target_tokens.i32")

    if cpu_oracle_only:
        return {"status": "cpu_oracle_ok", "L": L, "ref_ll": ref_ll}

    bin_path = bin_dir / "vprot-esm-if1"
    results: dict[str, Any] = {"L": L, "ref_ll": ref_ll}
    for mode in ("exact", "fast"):
        cmd = [
            str(bin_path), "verify",
            "--weights", str(ESM_CUDW),
            "--fixture-dir", str(fix_dir),
            "--L", str(L),
            f"--{mode}",
            "--greedy",
        ]
        out = subprocess.check_output(cmd, text=True)
        print(f"  [{mode}] {out.strip()}")

        cu_enc = np.fromfile(fix_dir / "cu_encoder_out.f32", dtype=np.float32).reshape(L + 2, 512)
        cu_logits = np.fromfile(fix_dir / "cu_logits.f32", dtype=np.float32).reshape(L, 35)
        cu_nll = np.fromfile(fix_dir / "cu_nll.f32", dtype=np.float32).reshape(L)
        cu_greedy = np.fromfile(fix_dir / "cu_greedy_tokens.i32", dtype=np.int32).reshape(L)

        enc_diff = np.abs(cu_enc - ref_enc_out)
        log_diff = np.abs(cu_logits - ref_logits)
        enc_max_err = float(np.max(enc_diff))
        enc_p99_err = float(np.percentile(enc_diff, 99))
        enc_mean_err = float(np.mean(enc_diff))
        enc_cos = cosine_sim(cu_enc, ref_enc_out)
        log_max_err = float(np.max(log_diff))
        log_p99_err = float(np.percentile(log_diff, 99))
        log_mean_err = float(np.mean(log_diff))
        log_cos = cosine_sim(cu_logits, ref_logits)
        nll_max_err = float(np.max(np.abs(cu_nll - ref_nll)))
        ll_diff = float(abs(float(-np.mean(cu_nll)) - ref_ll))
        argmax_match = float(np.mean(cu_logits.argmax(-1) == ref_logits.argmax(-1)))
        greedy_match = float(np.mean(cu_greedy == ref_greedy))

        print(
            f"  [{mode}] enc_max={enc_max_err:.3e} p99={enc_p99_err:.3e} mean={enc_mean_err:.3e} cos={enc_cos:.7f} | "
            f"logits_max={log_max_err:.3e} p99={log_p99_err:.3e} cos={log_cos:.7f} argmax={argmax_match*100:.2f}% | "
            f"ll_diff={ll_diff:.3e} nll_max={nll_max_err:.3e} | greedy_match={greedy_match*100:.2f}%"
        )
        results[mode] = {
            "enc_max_err": enc_max_err,
            "enc_p99_err": enc_p99_err,
            "enc_mean_err": enc_mean_err,
            "enc_cos": enc_cos,
            "logits_max_err": log_max_err,
            "logits_p99_err": log_p99_err,
            "logits_mean_err": log_mean_err,
            "logits_cos": log_cos,
            "ll_diff": ll_diff,
            "nll_max_err": nll_max_err,
            "argmax_match": argmax_match,
            "greedy_match": greedy_match,
        }
        if mode == "exact":
            # Note: trans-peptide omega~+-pi has |d(acos)/dx| ~ 2000 so even 1 ULP in PyTorch produces ~4e-3 max_err
            assert enc_p99_err < 5e-4 and enc_mean_err < 1e-4, f"ESM-IF1 --exact encoder p99/mean err too high: {enc_p99_err}/{enc_mean_err}"
            assert enc_max_err < 5e-3, f"ESM-IF1 --exact encoder max abs err too high: {enc_max_err}"
            assert log_p99_err < 2e-3 and ll_diff < 1e-4, f"ESM-IF1 --exact logits p99/ll_diff too high: {log_p99_err}/{ll_diff}"
            assert enc_cos > 0.999999 and log_cos > 0.999999
            assert argmax_match == 1.0 and greedy_match == 1.0, f"ESM-IF1 --exact argmax/greedy mismatch: {argmax_match}/{greedy_match}"
        else:
            assert log_cos > 0.999, f"ESM-IF1 --fast cosine sim too low: {log_cos}"

    # Serve stdio smoke test
    serve_res = run_serve_smoke(bin_path, ESM_CUDW, "vprot-esm-if1", pdb_path, "fast", {"chain": chain, "temp": 0.1})
    print(f"  [serve] score_ll={serve_res['score']['ll']}, design[0]={serve_res['design']['sequences'][0]['seq'][:24]}... ({serve_res['design']['elapsed_ms']} ms)")
    results["serve_ok"] = True
    return results


# ============================================================================
# Caliby Upstream PyTorch Oracle & Parity Verification
# ============================================================================


def _install_caliby_shims() -> None:
    """Install lightweight pure-PyTorch shims for caliby.data.const and chroma.layers.graph."""
    if str(CALIBY_SRC) not in sys.path:
        sys.path.insert(0, str(CALIBY_SRC))
    # Load chroma.layers.graph directly from cloned caliby repo
    chroma_path = CALIBY_SRC / "chroma"
    if chroma_path.is_dir() and str(CALIBY_SRC) not in sys.path:
        sys.path.insert(0, str(CALIBY_SRC))

    # Build minimal caliby.data.const shim without requiring atomworks
    if "caliby.data.const" not in sys.modules:
        std_aa = (
            "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        )
        af3_tokens = (*std_aa, "UNK", "A", "G", "C", "U", "N", "DA", "DG", "DC", "DT", "DN", "<G>")
        potts_tokens = (*std_aa, "UNK", "<G>")

        class _AF3Enc:
            tokens = af3_tokens
            n_tokens = len(af3_tokens)
            token_to_idx = {t: i for i, t in enumerate(af3_tokens)}
            idx_to_token = np.array(af3_tokens)

            def encode(self, res_names):
                return [self.token_to_idx.get(x, self.token_to_idx["UNK"]) for x in res_names]

        const_mod = types.ModuleType("caliby.data.const")
        const_mod.AF3_TOKENS = af3_tokens  # type: ignore[attr-defined]
        const_mod.AF3_ENCODING = _AF3Enc()  # type: ignore[attr-defined]
        const_mod.MAX_NUM_ATOMS = 23  # type: ignore[attr-defined]
        const_mod.UNKNOWN_AA = "UNK"  # type: ignore[attr-defined]
        const_mod.POTTS_TOKENS = potts_tokens  # type: ignore[attr-defined]
        potts_af3_idx = np.array([const_mod.AF3_ENCODING.token_to_idx[t] for t in potts_tokens], dtype=np.int64)
        af3_to_potts = np.full(len(af3_tokens), -1, dtype=np.int64)
        af3_to_potts[potts_af3_idx] = np.arange(len(potts_tokens), dtype=np.int64)
        const_mod.POTTS_AF3_TOKEN_IDXS = potts_af3_idx  # type: ignore[attr-defined]
        const_mod.AF3_TO_POTTS_TOKEN_IDX = af3_to_potts  # type: ignore[attr-defined]

        # Ensure parent package modules exist without executing caliby/__init__.py
        for pkg_name, pkg_dir in [
            ("caliby", CALIBY_SRC / "caliby"),
            ("caliby.data", CALIBY_SRC / "caliby" / "data"),
            ("caliby.model", CALIBY_SRC / "caliby" / "model"),
            ("caliby.model.seq_denoiser", CALIBY_SRC / "caliby" / "model" / "seq_denoiser"),
            ("caliby.model.seq_denoiser.denoisers", CALIBY_SRC / "caliby" / "model" / "seq_denoiser" / "denoisers"),
            ("caliby.model.seq_denoiser.denoisers.seq_design", CALIBY_SRC / "caliby" / "model" / "seq_denoiser" / "denoisers" / "seq_design"),
            ("chroma", CALIBY_SRC / "chroma"),
            ("chroma.layers", CALIBY_SRC / "chroma" / "layers"),
        ]:
            if pkg_name not in sys.modules:
                m = types.ModuleType(pkg_name)
                m.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
                sys.modules[pkg_name] = m
        sys.modules["caliby.data.const"] = const_mod

        # Minimal caliby.data.data shim (only batched_gather needed by atom_mpnn import)
        data_mod = types.ModuleType("caliby.data.data")
        data_mod.batched_gather = lambda *a, **kw: None  # type: ignore[attr-defined]
        sys.modules["caliby.data.data"] = data_mod


def run_caliby_oracle(pdb_path: Path, chain: str, bin_dir: Path, work_dir: Path, device: str, cpu_oracle_only: bool) -> dict[str, Any]:
    print("\n================ CALIBY ORACLE PARITY ================")
    _install_caliby_shims()
    from omegaconf import OmegaConf
    from caliby.model.seq_denoiser.denoisers.seq_design.atom_mpnn import CalibyMPNN
    from caliby.model.seq_denoiser.denoisers.seq_design.potts import compute_potts_energy
    from caliby.model.seq_denoiser.denoisers.seq_design.potts_state_space import slice_potts_params

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ckpt = torch.load(str(CALIBY_CKPT), map_location="cpu", weights_only=False)
    hp_cfg = OmegaConf.create(ckpt["hyper_parameters"]["cfg"])
    mpnn_cfg = hp_cfg.model.denoiser.mpnn
    OmegaConf.set_struct(mpnn_cfg, False)
    mpnn_cfg.task = "seq_des"
    mpnn_cfg.token_features.k_neighbors = mpnn_cfg.k_neighbors
    mpnn_cfg.token_features.edge_n_channel = mpnn_cfg.n_channel
    model_version = int(hp_cfg.model.denoiser.get("model_version", 0))

    mpnn = CalibyMPNN(mpnn_cfg, model_version=model_version)
    sd = {}
    for k, v in ckpt["state_dict"].items():
        nk = k.replace("_orig_mod.", "")
        if nk.startswith("model."):
            nk = nk[len("model."):]
        for pfx in ("denoiser.atom_mpnn.", "denoiser.mpnn."):
            if nk.startswith(pfx):
                sd[nk[len(pfx):]] = v
                break
    missing, unexpected = mpnn.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    mpnn = mpnn.eval().to(device)

    coords4, seq, chains = parse_pdb_backbone(pdb_path, chain=chain)
    L = len(seq)
    aa20 = "ARNDCQEGHILKMFPSTWYV"
    restype_idx = np.array([aa20.index(c) if c in aa20 else 20 for c in seq], dtype=np.int32)
    atom14_coords = np.zeros((L, 14, 3), dtype=np.float32)
    atom14_cond_mask = np.zeros((L, 14), dtype=np.float32)
    token_exists = np.zeros((L,), dtype=np.float32)
    for i in range(L):
        ca_ok = np.all(np.isfinite(coords4[i, 1]))
        token_exists[i] = 1.0 if ca_ok else 0.0
        for a in range(4):
            if np.all(np.isfinite(coords4[i, a])):
                atom14_coords[i, a] = coords4[i, a]
                atom14_cond_mask[i, a] = 1.0 if ca_ok else 0.0
    seq_cond_mask = np.zeros((L,), dtype=np.float32)
    residue_index = np.arange(L, dtype=np.int32)
    asym_id = np.zeros((L,), dtype=np.int32)

    batch = {
        "atom14_coords": torch.from_numpy(atom14_coords)[None].to(device),
        "atom14_cond_mask": torch.from_numpy(atom14_cond_mask)[None].to(device),
        "noise": torch.zeros((1, L, 14, 3), dtype=torch.float32, device=device),
        "restype": F.one_hot(torch.from_numpy(restype_idx).long()[None], num_classes=32).float().to(device),
        "seq_cond_mask": torch.from_numpy(seq_cond_mask)[None].to(device),
        "token_exists_mask": torch.from_numpy(token_exists)[None].to(device),
        "residue_index": torch.from_numpy(residue_index).long()[None].to(device),
        "asym_id": torch.from_numpy(asym_id).long()[None].to(device),
        "token_bonds": torch.zeros((1, L, L), dtype=torch.float32, device=device),
        "is_ligand": torch.zeros((1, L), dtype=torch.bool, device=device),
    }

    with torch.no_grad():
        ref_logits_t, feats = mpnn(batch)
        paux = feats["potts_decoder_aux"]
        h_red, J_red = slice_potts_params(paux["h"], paux["J"])
        S_af3 = torch.from_numpy(restype_idx).long()[None].to(device)
        ref_U_t, ref_Ui_t = compute_potts_energy(
            S=S_af3, h=h_red, J=J_red,
            edge_idx=paux["edge_idx"], mask_i=paux["mask_i"], mask_ij=paux["mask_ij"],
        )

        ref_h = h_red[0].cpu().numpy().astype(np.float32)
        ref_J = J_red[0].cpu().numpy().astype(np.float32)
        ref_eidx = paux["edge_idx"][0].cpu().numpy().astype(np.int32)
        ref_logits = ref_logits_t[0].cpu().numpy().astype(np.float32)
        ref_Ui = ref_Ui_t[0].cpu().numpy().astype(np.float32)
        ref_U = float(ref_U_t[0].item())

    K_p = int(ref_eidx.shape[1])
    print(f"PyTorch Caliby oracle: L={L}, K={K_p}, U={ref_U:.6f}")

    fix_dir = work_dir / "caliby"
    fix_dir.mkdir(parents=True, exist_ok=True)
    atom14_coords.tofile(fix_dir / "atom14_coords.f32")
    atom14_cond_mask.tofile(fix_dir / "atom14_cond_mask.f32")
    restype_idx.tofile(fix_dir / "restype.i32")
    seq_cond_mask.tofile(fix_dir / "seq_cond_mask.f32")
    token_exists.tofile(fix_dir / "token_exists_mask.f32")
    residue_index.tofile(fix_dir / "residue_index.i32")
    asym_id.tofile(fix_dir / "asym_id.i32")

    if cpu_oracle_only:
        return {"status": "cpu_oracle_ok", "L": L, "K": K_p, "ref_U": ref_U}

    bin_path = bin_dir / "vprot-caliby"
    results: dict[str, Any] = {"L": L, "K": K_p, "ref_U": ref_U}
    for mode in ("exact", "fast"):
        cmd = [
            str(bin_path), "verify",
            "--weights", str(CALIBY_CUDW),
            "--fixture-dir", str(fix_dir),
            "--L", str(L),
            f"--{mode}",
        ]
        out = subprocess.check_output(cmd, text=True)
        print(f"  [{mode}] {out.strip()}")

        cu_h = np.fromfile(fix_dir / "cu_h.f32", dtype=np.float32).reshape(L, 22)
        cu_J = np.fromfile(fix_dir / "cu_J.f32", dtype=np.float32).reshape(L, K_p, 22, 22)
        cu_eidx = np.fromfile(fix_dir / "cu_edge_idx.i32", dtype=np.int32).reshape(L, K_p)
        cu_logits = np.fromfile(fix_dir / "cu_logits.f32", dtype=np.float32).reshape(L, 32)
        cu_Ui = np.fromfile(fix_dir / "cu_U_i.f32", dtype=np.float32).reshape(L, 22)

        eidx_match = float(np.mean(cu_eidx == ref_eidx))
        h_err = float(np.max(np.abs(cu_h - ref_h)))
        h_cos = cosine_sim(cu_h, ref_h)
        J_err = float(np.max(np.abs(cu_J - ref_J)))
        J_cos = cosine_sim(cu_J, ref_J)
        log_err = float(np.max(np.abs(cu_logits - ref_logits)))
        log_cos = cosine_sim(cu_logits, ref_logits)
        Ui_err = float(np.max(np.abs(cu_Ui - ref_Ui)))

        print(
            f"  [{mode}] eidx={eidx_match*100:.2f}% | "
            f"h_err={h_err:.3e} cos={h_cos:.7f} | "
            f"J_err={J_err:.3e} cos={J_cos:.7f} | "
            f"logits_err={log_err:.3e} cos={log_cos:.7f} | Ui_err={Ui_err:.3e}"
        )
        results[mode] = {
            "eidx_match": eidx_match,
            "h_err": h_err,
            "h_cos": h_cos,
            "J_err": J_err,
            "J_cos": J_cos,
            "logits_err": log_err,
            "logits_cos": log_cos,
            "Ui_err": Ui_err,
        }
        if mode == "exact":
            assert eidx_match == 1.0, f"Caliby edge_idx mismatch: {eidx_match}"
            assert h_err < 5e-4, f"Caliby --exact h max abs err too high: {h_err}"
            assert J_err < 5e-4, f"Caliby --exact J max abs err too high: {J_err}"
            assert log_err < 5e-4, f"Caliby --exact logits max abs err too high: {log_err}"
            assert h_cos > 0.999999 and J_cos > 0.999999
        else:
            assert h_cos > 0.999 and J_cos > 0.999

    # Serve stdio smoke test (single + ensemble)
    serve_res = run_serve_smoke(bin_path, CALIBY_CUDW, "vprot-caliby", pdb_path, "fast", {"temp": 0.01, "sweeps": 100})
    print(f"  [serve] score_U={serve_res['score']['energy']}, design[0]={serve_res['design']['sequences'][0]['seq'][:24]}... ({serve_res['design']['elapsed_ms']} ms)")
    results["serve_ok"] = True
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU oracle parity tests for vprot-esm-if1 and vprot-caliby.")
    ap.add_argument("--pdb", type=Path, default=DEFAULT_PDB)
    ap.add_argument("--chain", type=str, default="C")
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR)
    ap.add_argument("--work-dir", type=Path, default=TMP_ROOT / "oracle_invfold_run")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cpu-oracle-only", action="store_true")
    ap.add_argument("--only", choices=["all", "esm_if1", "caliby"], default="all")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    if args.only in ("all", "esm_if1"):
        report["esm_if1"] = run_esm_if1_oracle(args.pdb, args.chain, args.bin_dir, args.work_dir, args.device, args.cpu_oracle_only)
    if args.only in ("all", "caliby"):
        report["caliby"] = run_caliby_oracle(args.pdb, args.chain, args.bin_dir, args.work_dir, args.device, args.cpu_oracle_only)

    print("\n================ SUMMARY ================")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
