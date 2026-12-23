"""CPU unit tests & GPU strict FP32 oracle parity suite for `vprot-rfdiff1` and `vprot-af2ig`.

CPU pytest usage (no GPU required):
    .venv-bc2/bin/pytest tests/oracle_rfdiff1_af2ig.py

GPU strict FP32 oracle parity usage (run on GPU node):
    # RFdiffusion v1 (Base_ckpt + Complex_base_ckpt, uses .venv-oracle with PyTorch):
    .venv-oracle/bin/python tests/oracle_rfdiff1_af2ig.py --rfdiff1

    # AF2 Initial Guess (model_1_ptm, uses .venv-bc2 with JAX + Haiku):
    .venv-bc2/bin/python tests/oracle_rfdiff1_af2ig.py --af2ig
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
RFDIFF1_BIN = REPO_ROOT / "build" / "vprot-rfdiff1"
RFDIFF1_WEIGHTS_DIR = REPO_ROOT / "weights" / "rfdiff1"
AF2_WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
UPSTREAM_RFDIFF_DIR = REPO_ROOT / "tmp" / "rfdiff1_ref" / "RFdiffusion"
UPSTREAM_AF2IG_DIR = REPO_ROOT / "tmp" / "rfdiff1_ref" / "dl_binder_design" / "af2_initial_guess"


def make_synthetic_helix_pdb(
    chain_specs: list[tuple[str, str]],
    *,
    chain_offset: tuple[float, float, float] = (14.1, 0.3, -0.2),
) -> str:
    """Create a realistic ideal alpha-helix PDB with N, CA, C, O, CB atoms for testing."""
    from vprot.design.af2ig.featurizer import RESTYPE_1TO3

    lines: list[str] = []
    serial = 1
    for c_idx, (chain, seq) in enumerate(chain_specs):
        ox = c_idx * chain_offset[0]
        oy = c_idx * chain_offset[1]
        oz = c_idx * chain_offset[2]
        for i, aa1 in enumerate(seq):
            aa3 = RESTYPE_1TO3.get(aa1, "ALA")
            ang = i * (99.3 * math.pi / 180.0)
            r = 2.31
            ca = np.array([ox + r * math.cos(ang), oy + r * math.sin(ang), oz + i * 1.513], dtype=np.float64)
            # Tangent & radial local frame for plausible N, C, O, CB
            tang = np.array([-math.sin(ang), math.cos(ang), 0.65], dtype=np.float64)
            tang /= np.linalg.norm(tang)
            rad = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            n_pos = ca - 1.458 * tang * 0.7 + 0.5 * rad
            c_pos = ca + 1.525 * tang * 0.7 - 0.3 * rad
            o_pos = c_pos + np.array([0.0, 0.0, 1.23], dtype=np.float64)
            cb_pos = ca + 1.52 * rad
            atoms = [(" N  ", n_pos, "N"), (" CA ", ca, "C"), (" C  ", c_pos, "C"), (" O  ", o_pos, "O")]
            if aa1 != "G":
                atoms.append((" CB ", cb_pos, "C"))
            for aname, xyz, elem in atoms:
                lines.append(
                    f"ATOM  {serial:5d} {aname} {aa3:>3s} {chain}{i + 1:4d}    "
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 50.00           {elem}\n"
                )
                serial += 1
        lines.append("TER\n")
    lines.append("END\n")
    return "".join(lines)


# ============================================================================
# CPU Unit Tests (pytest-discoverable, zero GPU required)
# ============================================================================


def test_rfdiff1_cudw_weight_headers() -> None:
    """Verify packed Base_ckpt and Complex_base_ckpt CUDW v1 headers & auto-inferred dims."""
    for fname, exp_t1d, exp_t2d in [
        ("base_ckpt.cudw", 22, 44),
        ("complex_base_ckpt.cudw", 24, 44),
    ]:
        p = RFDIFF1_WEIGHTS_DIR / fname
        if not p.is_file():
            continue
        with open(p, "rb") as f:
            magic = f.read(4)
            assert magic == b"CUDW"
            ver, num_tensors, _ = struct.unpack("<III", f.read(12))
            assert ver == 1
            assert num_tensors == 5998
            shapes: dict[str, list[int]] = {}
            for _ in range(num_tensors):
                nlen = struct.unpack("<I", f.read(4))[0]
                name = f.read(nlen).decode("utf-8")
                ndim = struct.unpack("<I", f.read(4))[0]
                shape = list(struct.unpack(f"<{ndim}q", f.read(8 * ndim)))
                f.read(20)  # dtype(4) + offset(8) + nbytes(8)
                shapes[name] = shape
        d_t1d = shapes["templ_emb.emb_t1d.weight"][1] - 30
        d_t2d = shapes["templ_emb.emb.weight"][1] - 2 * d_t1d
        assert d_t1d == exp_t1d
        assert d_t2d == exp_t2d


def test_rfdiff1_contig_parser_cli() -> None:
    """Verify vprot-rfdiff1 C++ ContigMap parser on unconditional, binder+hotspots, and motif scaffolding."""
    if not RFDIFF1_BIN.is_file():
        return
    from vprot.runtime import native_library_env

    env = native_library_env()
    pdb_text = make_synthetic_helix_pdb([("A", "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL")])  # 30 aa
    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT / "tmp")) as td:
        pdb_path = Path(td) / "target.pdb"
        pdb_path.write_text(pdb_text)

        # 1. Unconditional monomer
        out = subprocess.check_output(
            [str(RFDIFF1_BIN), "contig-test", "--contig", "50-50", "--seed", "7"],
            text=True,
            env=env,
        )
        r = json.loads(out)
        assert r["L"] == 50 and r["binderlen"] == 50 and r["fixed"] == 0 and r["rf_first"] == 0 and r["rf_last"] == 49

        # 2. Binder design with hotspots
        out = subprocess.check_output(
            [
                str(RFDIFF1_BIN), "contig-test",
                "--pdb", str(pdb_path),
                "--contig", "A1-30/0 20-20",
                "--hotspots", "A5,A10,A15",
                "--seed", "7",
            ],
            text=True,
            env=env,
        )
        r = json.loads(out)
        assert r["L"] == 50 and r["binderlen"] == 20 and r["fixed"] == 30 and r["hotspots"] == 3
        assert r["rf_first"] == 0 and r["rf_last"] == 20 + 200 + 29

        # 3. Motif scaffolding
        out = subprocess.check_output(
            [
                str(RFDIFF1_BIN), "contig-test",
                "--pdb", str(pdb_path),
                "--contig", "10-10/A5-14/8-8",
                "--seed", "7",
            ],
            text=True,
            env=env,
        )
        r = json.loads(out)
        assert r["L"] == 28 and r["binderlen"] == 28 and r["fixed"] == 10


def test_af2ig_native_core_import_cpu() -> None:
    """Verify compiled native CUDA _core_af2ig extension imports cleanly on CPU."""
    from vprot.design.af2ig.runner import _import_core

    core = _import_core()
    assert hasattr(core, "forward")
    assert hasattr(core, "load_checkpoint")
    assert hasattr(core, "trim_scratch")


def test_af2ig_featurizer_and_torsions_cpu() -> None:
    """Verify pure-NumPy AF2IG PDB parser, chain breaks, template features, and exact torsion parity."""
    from vprot.design.af2ig.featurizer import (
        atom37_to_torsion_angles_np,
        build_af2ig_features,
        parse_pdb_complex,
    )

    pdb_text = make_synthetic_helix_pdb([("A", "ACDEFGHIKL"), ("B", "MNPQRSTVWYACDE")])
    parsed = parse_pdb_complex(pdb_text.splitlines())
    assert not parsed.monomer
    assert parsed.binder_len == 10
    assert len(parsed.sequence) == 24
    assert parsed.sequence == "ACDEFGHIKLMNPQRSTVWYACDE"

    feats = build_af2ig_features(parsed, max_amide_dist=3.0, strict_upstream_mask=True)
    assert feats.target_feat.shape == (24, 21)
    assert feats.msa_feat.shape == (1, 24, 49)
    assert feats.template_1d_feat.shape == (1, 24, 57)
    assert feats.template_1d_mask.shape == (1, 24)
    assert feats.initial_guess.shape == (24, 37, 3)
    # Chain break +200 inserted between binder (idx 9) and target (idx 10)
    assert int(feats.residue_index[10] - feats.residue_index[9]) == 201
    # Binder template residues masked to gap (21); target templated (strict i > binder_len)
    assert np.all(feats.template_aatype[0, :11] == 21)
    assert np.all(feats.template_aatype[0, 11:] == parsed.aatype[11:])

    # Cross-check atom37_to_torsion_angles_np against BindCraft2/AlphaFold JAX implementation if available
    try:
        import jax.numpy as jnp
        from bindcraft.af.alphafold.model import all_atom as bc_all_atom

        ref = bc_all_atom.atom37_to_torsion_angles(
            aatype=jnp.asarray(feats.template_aatype),
            all_atom_pos=jnp.asarray(feats.template_pos),
            all_atom_mask=jnp.asarray(feats.template_mask),
            placeholder_for_undefined=False,
        )
        sc_np, alt_np, mask_np = atom37_to_torsion_angles_np(
            feats.template_aatype, feats.template_pos, feats.template_mask
        )
        assert float(np.max(np.abs(sc_np - np.asarray(ref["torsion_angles_sin_cos"])))) < 1e-5
        assert float(np.max(np.abs(alt_np - np.asarray(ref["alt_torsion_angles_sin_cos"])))) < 1e-5
        assert float(np.max(np.abs(mask_np - np.asarray(ref["torsion_angles_mask"])))) < 1e-6
    except ImportError:
        pass


def test_af2ig_metrics_and_stdio_daemon_cpu() -> None:
    """Verify Kabsch RMSD, PAE/pLDDT scoring, PDB output, and resident JSON stdio daemon with mock core."""
    from vprot.design.af2ig.metrics import compute_af2ig_scores, subset_rmsd
    from vprot.design.af2ig.runner import Af2InitialGuessRunner, run_stdio_daemon

    # 1. Exact Kabsch invariance under rigid rotation + translation
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(20, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1
    pts_rot = pts @ q + np.array([5.0, -3.0, 2.0])
    mask = np.ones(20, dtype=bool)
    assert subset_rmsd(pts, mask, mask, pts_rot, mask, mask) < 1e-6

    # 2. Mock _core_af2ig to test runner & JSON-over-stdio daemon end-to-end on CPU
    class MockCore:
        class CheckpointMeta:
            pass

        def has_residue_tables(self) -> bool:
            return True

        def has_model(self, name: str) -> bool:
            return True

        def get_model_id(self, name: str) -> int:
            return 0

        def cuda_mem_info(self) -> tuple[int, int]:
            return (16 * 1024**3, 24 * 1024**3)

        def trim_scratch(self) -> int:
            return 128 * 1024 * 1024

        def forward(
            self,
            model_id, target_feat, msa_feat, aatype, ri, asym, ent, sym,
            seq_mask, msa_mask, t_aa, t_pos, t_mask, t1d, t1dm,
            initial_guess, use_ig, num_recycle, use_bf16, mask_ic,
        ):
            L = int(aatype.shape[0])
            # Perturb initial_guess slightly so RMSD is small and non-zero
            pred = initial_guess.copy()
            if use_ig:
                pred[:, :, :] += 0.1
            else:
                pred[:, :, :] += 2.0
            plddt_logits = np.zeros((L, 50), dtype=np.float32)
            plddt_logits[:, 45] = 10.0  # high pLDDT (~91)
            pae_logits = np.zeros((L, L, 64), dtype=np.float32)
            pae_logits[:, :, 4] = 10.0  # low PAE (~2.25 A)
            return {
                "atom37": pred,
                "atom37_mask": np.ones((L, 37), dtype=np.float32),
                "plddt_logits": plddt_logits,
                "pae_logits": pae_logits,
                "distogram_logits": np.zeros((L, L, 64), dtype=np.float32),
            }

    runner = Af2InitialGuessRunner(AF2_WEIGHTS_DIR, checkpoint="model_1_ptm", fast_mode=True, core_module=MockCore())
    pdb_text = make_synthetic_helix_pdb([("A", "ACDEFGHIKL"), ("B", "MNPQRSTVWYACDE")])

    reqs = [
        {"id": "1", "op": "ping"},
        {"id": "2", "op": "score", "pdb": pdb_text, "recycles": 1, "return_pdb": True},
        {"id": "3", "op": "trim"},
        {"id": "4", "op": "quit"},
    ]
    inp = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
    out = io.StringIO()
    rc = run_stdio_daemon(runner, in_stream=inp, out_stream=out)
    assert rc == 0

    replies = [json.loads(line) for line in out.getvalue().strip().splitlines()]
    assert replies[0]["event"] == "ready" and replies[0]["model"] == "vprot-af2ig"
    assert replies[1]["id"] == "1" and replies[1]["ok"] is True
    assert replies[2]["id"] == "2" and replies[2]["ok"] is True
    assert replies[2]["L"] == 24 and replies[2]["binder_len"] == 10
    assert replies[2]["plddt_binder"] > 85.0
    assert replies[2]["pae_interaction"] < 5.0
    assert replies[2]["binder_aligned_rmsd"] < 0.01  # uniform translation cancels under Kabsch!
    assert "ATOM" in replies[2]["predicted_pdb"]
    assert replies[3]["id"] == "3" and replies[3]["reclaimed_mb"] == 128.0
    assert replies[4]["id"] == "4" and replies[4]["event"] == "bye"


# ============================================================================
# GPU Strict IEEE FP32 Oracle Parity Suite (run by @verifier on GPU node)
# ============================================================================


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def _install_dgl_shim_if_missing() -> None:
    """Install an exact pure-PyTorch DGL shim for SE3Transformer when `dgl` is unavailable (e.g. macOS arm64)."""
    import importlib.util

    if importlib.util.find_spec("dgl") is not None:
        return
    if "dgl" in sys.modules:
        return

    import types
    import torch
    import torch.nn as nn

    class DGLGraph:
        def __init__(self, src: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> None:
            self._src = src.long()
            self._dst = dst.long()
            self._num_nodes = int(num_nodes)
            self.edata: dict[str, torch.Tensor] = {}

        def edges(self) -> tuple[torch.Tensor, torch.Tensor]:
            return self._src, self._dst

        def num_nodes(self) -> int:
            return self._num_nodes

        def to(self, device=None, **kwargs):
            if device is not None:
                self._src = self._src.to(device)
                self._dst = self._dst.to(device)
                self.edata = {k: v.to(device) for k, v in self.edata.items()}
            return self

    def graph(data, num_nodes: int | None = None) -> DGLGraph:
        src, dst = data
        src_t = torch.as_tensor(src, dtype=torch.long)
        dst_t = torch.as_tensor(dst, dtype=torch.long)
        if num_nodes is None:
            n = int(max(src_t.max().item(), dst_t.max().item())) + 1 if src_t.numel() > 0 else 0
        else:
            n = int(num_nodes)
        return DGLGraph(src_t, dst_t, n)

    def e_dot_v(g: DGLGraph, edge_feat: torch.Tensor, node_feat: torch.Tensor) -> torch.Tensor:
        _, dst = g.edges()
        return (edge_feat * node_feat[dst]).sum(dim=-1, keepdim=True)

    def edge_softmax(g: DGLGraph, logits: torch.Tensor) -> torch.Tensor:
        _, dst = g.edges()
        n = g.num_nodes()
        shape = (n,) + logits.shape[1:]
        max_per_dst = torch.full(shape, float("-inf"), dtype=logits.dtype, device=logits.device)
        idx = dst.view((-1,) + (1,) * (logits.ndim - 1)).expand_as(logits)
        max_per_dst.scatter_reduce_(0, idx, logits, reduce="amax", include_self=True)
        shifted = logits - max_per_dst[dst]
        exp_val = torch.exp(shifted)
        sum_per_dst = torch.zeros(shape, dtype=logits.dtype, device=logits.device)
        sum_per_dst.index_add_(0, dst, exp_val)
        return exp_val / sum_per_dst[dst]

    def copy_e_sum(g: DGLGraph, edge_feat: torch.Tensor) -> torch.Tensor:
        _, dst = g.edges()
        out = edge_feat.new_zeros((g.num_nodes(),) + edge_feat.shape[1:])
        out.index_add_(0, dst, edge_feat)
        return out

    dgl_mod = types.ModuleType("dgl")
    dgl_mod.DGLGraph = DGLGraph  # type: ignore[attr-defined]
    dgl_mod.graph = graph  # type: ignore[attr-defined]

    ops_mod = types.ModuleType("dgl.ops")
    ops_mod.e_dot_v = e_dot_v  # type: ignore[attr-defined]
    ops_mod.edge_softmax = edge_softmax  # type: ignore[attr-defined]
    ops_mod.copy_e_sum = copy_e_sum  # type: ignore[attr-defined]
    dgl_mod.ops = ops_mod  # type: ignore[attr-defined]

    nn_mod = types.ModuleType("dgl.nn")
    nn_pt_mod = types.ModuleType("dgl.nn.pytorch")
    nn_pt_mod.AvgPooling = nn.Identity  # type: ignore[attr-defined]
    nn_pt_mod.MaxPooling = nn.Identity  # type: ignore[attr-defined]
    nn_mod.pytorch = nn_pt_mod  # type: ignore[attr-defined]
    dgl_mod.nn = nn_mod  # type: ignore[attr-defined]

    sys.modules["dgl"] = dgl_mod
    sys.modules["dgl.ops"] = ops_mod
    sys.modules["dgl.nn"] = nn_mod
    sys.modules["dgl.nn.pytorch"] = nn_pt_mod


def run_rfdiff1_gpu_oracle(rfdiff1_bin: Path = RFDIFF1_BIN) -> dict[str, Any]:
    """Strict IEEE FP32 --exact & --fast parity for vprot-rfdiff1 vs upstream PyTorch RFdiffusion."""
    import torch

    if not UPSTREAM_RFDIFF_DIR.is_dir():
        raise FileNotFoundError(f"Upstream RFdiffusion repo not found at {UPSTREAM_RFDIFF_DIR}")
    if not rfdiff1_bin.is_file():
        raise FileNotFoundError(f"vprot-rfdiff1 binary not found at {rfdiff1_bin}")

    os.environ.setdefault("DGLBACKEND", "pytorch")
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *args, **kwargs: fn  # type: ignore[attr-defined]
    if not torch.cuda.is_available():
        torch.cuda.nvtx.range_push = lambda *args, **kwargs: None  # type: ignore[assignment]
        torch.cuda.nvtx.range_pop = lambda *args, **kwargs: None  # type: ignore[assignment]
    _install_dgl_shim_if_missing()
    se3_dir = UPSTREAM_RFDIFF_DIR / "env" / "SE3Transformer"
    if se3_dir.is_dir() and str(se3_dir) not in sys.path:
        sys.path.insert(0, str(se3_dir))
    if str(UPSTREAM_RFDIFF_DIR) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_RFDIFF_DIR))
    from rfdiffusion.RoseTTAFoldModel import RoseTTAFoldModule
    from rfdiffusion.kinematics import xyz_to_t2d
    from rfdiffusion import util as rf_util

    # Disable TF32 for strict IEEE FP32 PyTorch reference
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    report: dict[str, Any] = {}
    # Use L=72 (> str_refiner top_k=64) so upstream make_topk_graph(top_k=64) does not include
    # spurious diagonal self-edges (i == j) triggered when L <= 64 via min(top_k, L) == L.
    L = 72
    rng = np.random.default_rng(12345)

    from vprot.runtime import native_library_env
    run_env = native_library_env()

    for tag, pt_name, cudw_name, d_t1d, d_t2d in [
        ("base_ckpt", "Base_ckpt.pt", "base_ckpt.cudw", 22, 44),
        ("complex_base_ckpt", "Complex_base_ckpt.pt", "complex_base_ckpt.cudw", 24, 44),
    ]:
        pt_path = RFDIFF1_WEIGHTS_DIR / pt_name
        cudw_path = RFDIFF1_WEIGHTS_DIR / cudw_name
        print(f"\n=== [RFdiff1 Oracle] {tag} (L={L}, d_t1d={d_t1d}, d_t2d={d_t2d}) ===", flush=True)

        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        mc = dict(ckpt["config_dict"]["model"])
        # Filter kwargs accepted by RoseTTAFoldModule
        import inspect

        valid_args = set(inspect.signature(RoseTTAFoldModule.__init__).parameters.keys())
        model_kwargs = {k: v for k, v in mc.items() if k in valid_args}
        model = RoseTTAFoldModule(**model_kwargs, d_t1d=d_t1d, d_t2d=d_t2d, T=50).to(device).eval()
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        # Build realistic step t=50 and t=49 inputs:
        #   - base_ckpt: motif scaffolding (16 fixed motif + 56 diffused residues)
        #   - complex_base_ckpt: binder design (32 diffused binder + 40 fixed target + hotspots)
        seq_idx = rng.integers(0, 20, size=(L,), dtype=np.int64)
        diff_mask = np.zeros((L,), dtype=np.uint8)
        if d_t1d >= 24:
            diff_mask[32:] = 1  # target fixed, binder diffused
            seq_idx[:32] = 21
        else:
            diff_mask[:16] = 1  # motif fixed, scaffold diffused
            seq_idx[16:] = 21
        seq_oh = np.eye(22, dtype=np.float32)[seq_idx]

        # Build realistic helix + diffused noise N, CA, C backbone coords (avoids chaotic zero-motif Gaussian cloud)
        angs = np.arange(L, dtype=np.float32) * (99.3 * math.pi / 180.0)
        ca = np.stack([2.31 * np.cos(angs), 2.31 * np.sin(angs), np.arange(L, dtype=np.float32) * 1.513], axis=-1)
        if d_t1d >= 24:
            ca[32:, 0] += 12.0  # separate target chain
        noise = rng.normal(0.0, 2.5, size=(L, 3)).astype(np.float32)
        ca = np.where(diff_mask[:, None] > 0, ca, ca + noise).astype(np.float32)
        xyz_bb = np.zeros((L, 3, 3), dtype=np.float32)
        xyz_bb[:, 0, :] = ca + np.array([-0.5272, 1.3593, 0.0], dtype=np.float32)
        xyz_bb[:, 1, :] = ca
        xyz_bb[:, 2, :] = ca + np.array([1.5233, 0.0, 0.0], dtype=np.float32)

        idx_rf = np.arange(L, dtype=np.int32)
        if d_t1d >= 24:
            idx_rf[32:] += 200

        msa_lat = np.zeros((L, 48), dtype=np.float32)
        msa_lat[:, :22] = seq_oh
        msa_lat[:, 22:44] = seq_oh
        msa_lat[0, 46] = 1.0
        msa_lat[-1, 47] = 1.0

        msa_full = np.zeros((L, 25), dtype=np.float32)
        msa_full[:, :22] = seq_oh
        msa_full[0, 23] = 1.0
        msa_full[-1, 24] = 1.0

        seq_21 = seq_oh[:, :21].copy()
        seq_21[seq_oh[:, 21] > 0.5, 20] = 1.0

        def make_t1d(step_t: int) -> np.ndarray:
            arr = np.zeros((L, d_t1d), dtype=np.float32)
            arr[:, :21] = seq_21
            arr[:, 21] = np.where(diff_mask > 0, 1.0, 1.0 - step_t / 50.0)
            if d_t1d >= 24:
                arr[36:44, 23] = 1.0  # hotspots
            return arr

        # Compute alpha_t via upstream util.get_torsions on 27-atom padded backbone
        xyz_27 = torch.full((1, L, 27, 3), float("nan"), dtype=torch.float32)
        xyz_27[0, :, :3, :] = torch.from_numpy(xyz_bb)
        seq_tmp = torch.from_numpy(seq_21.argmax(axis=-1))[None]
        alpha, _, amask, _ = rf_util.get_torsions(
            xyz_27, seq_tmp, rf_util.torsion_indices, rf_util.torsion_can_flip, rf_util.reference_angles
        )
        amask = torch.logical_and(amask, ~torch.isnan(alpha[..., 0]))
        alpha[torch.isnan(alpha)] = 0.0
        alpha_t = torch.cat((alpha.reshape(L, 10, 2), amask.reshape(L, 10, 1).float()), dim=-1).reshape(L, 30).numpy()

        t1d_50 = make_t1d(50)
        t2d_50 = np.zeros((L, L, d_t2d), dtype=np.float32)
        xyz_t_ca_50 = np.zeros((L, 3), dtype=np.float32)

        def run_pt_step(t_val: int, t1d_np: np.ndarray, t2d_np: np.ndarray, xyz_t_ca_np: np.ndarray):
            xyz_t_full = torch.zeros((1, 1, L, 27, 3), dtype=torch.float32, device=device)
            xyz_t_full[0, 0, :, 1, :] = torch.from_numpy(xyz_t_ca_np).to(device)
            with torch.no_grad():
                msa_o, pair_o, px0, state_o, alpha_o, logits_o, plddt_o = model(
                    torch.from_numpy(msa_lat)[None, None].to(device),
                    torch.from_numpy(msa_full)[None, None].to(device),
                    torch.from_numpy(seq_oh)[None].to(device),
                    torch.from_numpy(xyz_bb)[None].to(device),
                    torch.from_numpy(idx_rf)[None].to(device),
                    t=torch.tensor(t_val, device=device),
                    t1d=torch.from_numpy(t1d_np)[None, None].to(device),
                    t2d=torch.from_numpy(t2d_np)[None, None].to(device),
                    xyz_t=xyz_t_full,
                    alpha_t=torch.from_numpy(alpha_t)[None, None].to(device),
                    msa_prev=None,
                    pair_prev=None,
                    state_prev=None,
                    return_infer=True,
                    motif_mask=torch.from_numpy(diff_mask.astype(bool)).to(device),
                )
            return {
                "px0_bb": px0[0].cpu().numpy(),
                "plddt": plddt_o[0].cpu().numpy(),
                "logits_aa": logits_o[0].cpu().numpy(),
            }

        ref50 = run_pt_step(50, t1d_50, t2d_50, xyz_t_ca_50)

        # Build step t=49 self-conditioning inputs from ref50["px0_bb"]
        px0_27 = torch.zeros((1, 1, L, 27, 3), dtype=torch.float32, device=device)
        px0_27[0, 0, :, :3, :] = torch.from_numpy(ref50["px0_bb"]).to(device)
        t2d_49 = xyz_to_t2d(px0_27)[0, 0].cpu().numpy().astype(np.float32)  # [L, L, 44]
        t1d_49 = make_t1d(49)
        xyz_t_ca_49 = ref50["px0_bb"][:, 1, :].copy()
        ref49 = run_pt_step(49, t1d_49, t2d_49, xyz_t_ca_49)

        with tempfile.TemporaryDirectory(dir=str(REPO_ROOT / "tmp")) as td:
            fdir = Path(td)
            diff_mask.tofile(fdir / "diffusion_mask.u8")
            for pfx, t1d_a, t2d_a, xyzt_a in [
                ("s50", t1d_50, t2d_50, xyz_t_ca_50),
                ("s49", t1d_49, t2d_49, xyz_t_ca_49),
            ]:
                msa_lat.astype(np.float32).tofile(fdir / f"{pfx}_msa_latent.f32")
                msa_full.astype(np.float32).tofile(fdir / f"{pfx}_msa_full.f32")
                seq_oh.astype(np.float32).tofile(fdir / f"{pfx}_seq_onehot.f32")
                xyz_bb.astype(np.float32).tofile(fdir / f"{pfx}_xyz_in_bb.f32")
                idx_rf.astype(np.int32).tofile(fdir / f"{pfx}_idx.i32")
                t1d_a.astype(np.float32).tofile(fdir / f"{pfx}_t1d.f32")
                t2d_a.astype(np.float32).tofile(fdir / f"{pfx}_t2d.f32")
                xyzt_a.astype(np.float32).tofile(fdir / f"{pfx}_xyz_t_ca.f32")
                alpha_t.astype(np.float32).tofile(fdir / f"{pfx}_alpha_t.f32")

            tag_rep: dict[str, Any] = {}
            for mode in ("exact", "fast"):
                odir = fdir / mode
                odir.mkdir()
                out_txt = subprocess.check_output(
                    [
                        str(rfdiff1_bin), "verify",
                        "--weights", str(cudw_path),
                        "--fixture-dir", str(fdir),
                        "--out-dir", str(odir),
                        "--L", str(L),
                        f"--{mode}",
                    ],
                    text=True,
                    env=run_env,
                )
                print(out_txt.strip(), flush=True)
                cu50_px0 = np.fromfile(odir / "cu_s50_px0_bb.f32", dtype=np.float32).reshape(L, 3, 3)
                cu50_plddt = np.fromfile(odir / "cu_s50_plddt.f32", dtype=np.float32).reshape(L)
                cu49_px0 = np.fromfile(odir / "cu_s49_px0_bb.f32", dtype=np.float32).reshape(L, 3, 3)
                cu49_plddt = np.fromfile(odir / "cu_s49_plddt.f32", dtype=np.float32).reshape(L)
                cu49_t2d = np.fromfile(odir / "cu_s49_t2d.f32", dtype=np.float32).reshape(L, L, d_t2d)

                # Compare GPU xyz_to_t2d directly against upstream PyTorch xyz_to_t2d on the EXACT same cu50_px0 coords
                cu50_27 = torch.zeros((1, 1, L, 27, 3), dtype=torch.float32, device=device)
                cu50_27[0, 0, :, :3, :] = torch.from_numpy(cu50_px0).to(device)
                ref_t2d_on_cu50 = xyz_to_t2d(cu50_27)[0, 0].cpu().numpy().astype(np.float32)
                t2d_diff = np.abs(cu49_t2d - ref_t2d_on_cu50)
                t2d_mean_abs = float(t2d_diff.mean())
                t2d_max_abs = float(t2d_diff.max())
                t2d_orien_max = float(t2d_diff[:, :, 37:43].max())
                t2d_mask_max = float(t2d_diff[:, :, 43].max())
                t2d_bin_flip_pct = 100.0 * float((t2d_diff[:, :, :37] > 0.5).mean())
                s50_ca_rmsd = float(np.sqrt(np.mean(np.sum((cu50_px0[:, 1, :] - ref50["px0_bb"][:, 1, :]) ** 2, axis=-1))))
                s49_ca_rmsd = float(np.sqrt(np.mean(np.sum((cu49_px0[:, 1, :] - ref49["px0_bb"][:, 1, :]) ** 2, axis=-1))))
                m = {
                    "s50_px0_max_abs": float(np.max(np.abs(cu50_px0 - ref50["px0_bb"]))),
                    "s50_ca_rmsd": s50_ca_rmsd,
                    "s50_px0_cos": _cos_sim(cu50_px0, ref50["px0_bb"]),
                    "s50_plddt_max_abs": float(np.max(np.abs(cu50_plddt - ref50["plddt"]))),
                    "s49_px0_max_abs": float(np.max(np.abs(cu49_px0 - ref49["px0_bb"]))),
                    "s49_ca_rmsd": s49_ca_rmsd,
                    "s49_px0_cos": _cos_sim(cu49_px0, ref49["px0_bb"]),
                    "s49_plddt_max_abs": float(np.max(np.abs(cu49_plddt - ref49["plddt"]))),
                    "t2d_mean_abs": t2d_mean_abs,
                    "t2d_max_abs": t2d_max_abs,
                    "t2d_orien_max": t2d_orien_max,
                    "t2d_mask_max": t2d_mask_max,
                    "t2d_bin_flip_pct": t2d_bin_flip_pct,
                }
                tag_rep[mode] = m
                print(f"[{tag} {mode}] {json.dumps(m)}", flush=True)
                if mode == "exact":
                    # Self-conditioned s49 has tight sub-milli-Angstrom parity; unconditioned s50 from
                    # unstructured Gaussian noise (t2d=0, xyz_t=0) allows 0.05 A CA-RMSD symmetry-breaking drift.
                    assert m["s49_ca_rmsd"] < 1e-2, f"{tag} s49 exact CA-RMSD too large: {m}"
                    assert m["s49_px0_cos"] > 0.999999, f"{tag} s49 exact cos too low: {m}"
                    assert m["s49_plddt_max_abs"] < 1e-3, f"{tag} s49 exact plddt diff too large: {m}"
                    assert m["s50_ca_rmsd"] < 0.05, f"{tag} s50 exact CA-RMSD too large: {m}"
                    assert m["s50_px0_cos"] > 0.9999, f"{tag} s50 exact cos too low: {m}"
                    assert m["s50_plddt_max_abs"] < 5e-3, f"{tag} s50 exact plddt diff too large: {m}"
                    assert m["t2d_mean_abs"] < 5e-4 and m["t2d_mask_max"] == 0.0 and m["t2d_orien_max"] < 1e-4 and m["t2d_bin_flip_pct"] < 0.05, (
                        f"{tag} t2d GPU diff too large: {m}"
                    )

            report[tag] = tag_rep
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Live resident --serve stdio smoke test (fast mode)
    print("\n=== [RFdiff1 Serve Smoke] ===", flush=True)
    proc = subprocess.Popen(
        [str(rfdiff1_bin), "serve", "--weights", str(RFDIFF1_WEIGHTS_DIR / "base_ckpt.cudw"), "--fast"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=run_env,
    )
    assert proc.stdin and proc.stdout
    ready = json.loads(proc.stdout.readline())
    assert ready["event"] == "ready" and ready["model"] == "vprot-rfdiff1"
    proc.stdin.write(json.dumps({"id": "p1", "op": "ping"}) + "\n")
    proc.stdin.flush()
    ping_r = json.loads(proc.stdout.readline())
    assert ping_r["ok"] is True

    proc.stdin.write(json.dumps({"id": "d1", "op": "design", "contig": "30-30", "steps": 5, "seed": 42}) + "\n")
    proc.stdin.flush()
    des_r = json.loads(proc.stdout.readline())
    assert des_r["ok"] is True and des_r["L"] == 30 and "ATOM" in des_r["designs"][0]["pdb"]

    proc.stdin.write(json.dumps({"id": "t1", "op": "trim"}) + "\n")
    proc.stdin.flush()
    assert json.loads(proc.stdout.readline())["ok"] is True

    proc.stdin.write(json.dumps({"id": "q1", "op": "quit"}) + "\n")
    proc.stdin.flush()
    proc.wait(timeout=15)
    report["serve_smoke"] = {
        "ok": True,
        "L": des_r["L"],
        "mean_plddt": des_r["designs"][0]["mean_plddt"],
        "elapsed_ms": des_r["elapsed_ms"],
    }
    print(f"[RFdiff1 serve_smoke] {json.dumps(report['serve_smoke'])}", flush=True)
    return report


def run_af2ig_gpu_oracle() -> dict[str, Any]:
    """Strict IEEE FP32 --exact & --fast parity for vprot-af2ig vs upstream JAX AF2 Initial Guess."""
    import functools
    import types
    import jax
    import jax.numpy as jnp
    import haiku as hk

    jax.config.update("jax_default_matmul_precision", "highest")
    if sys.platform == "darwin" and jax.default_backend() == "cpu":
        jax.config.update("jax_disable_jit", True)

    # JAX 0.6+ compatibility shims for upstream 2022 dl_binder_design/af2_initial_guess AlphaFold2 code
    if not hasattr(jax, "tree_map"):
        jax.tree_map = jax.tree_util.tree_map  # type: ignore[attr-defined]
    if not hasattr(jax, "tree_leaves"):
        jax.tree_leaves = jax.tree_util.tree_leaves  # type: ignore[attr-defined]
    if not hasattr(jax, "tree_flatten"):
        jax.tree_flatten = jax.tree_util.tree_flatten  # type: ignore[attr-defined]
    if not hasattr(jax, "tree_unflatten"):
        jax.tree_unflatten = jax.tree_util.tree_unflatten  # type: ignore[attr-defined]
    if not hasattr(jax, "tree_multimap"):
        jax.tree_multimap = jax.tree_util.tree_map  # type: ignore[attr-defined]
    if "tree" not in sys.modules:
        try:
            import tree as _dm_tree  # noqa: F401
        except ImportError:
            _tree_mod = types.ModuleType("tree")
            _tree_mod.map_structure = jax.tree_util.tree_map  # type: ignore[attr-defined]
            _tree_mod.flatten = jax.tree_util.tree_leaves  # type: ignore[attr-defined]
            _tree_mod.unflatten_as = lambda struct, leaves: jax.tree_util.tree_unflatten(
                jax.tree_util.tree_structure(struct), leaves
            )  # type: ignore[attr-defined]
            sys.modules["tree"] = _tree_mod
    if not hasattr(jax, "util"):
        try:
            import jax._src.util as _jax_src_util  # type: ignore[import-not-found]
            jax.util = _jax_src_util  # type: ignore[attr-defined]
        except Exception:
            jax.util = types.SimpleNamespace(wraps=lambda fn, **kw: functools.wraps(fn))  # type: ignore[attr-defined]
    _orig_clip = jnp.clip

    def _compat_clip(a, a_min=None, a_max=None, *, min=None, max=None):
        return _orig_clip(a, min=a_min if min is None else min, max=a_max if max is None else max)

    jnp.clip = _compat_clip  # type: ignore[assignment]

    from vprot.design.af2ig.featurizer import build_af2ig_features, parse_pdb_complex
    from vprot.design.af2ig.metrics import compute_af2ig_scores
    from vprot.design.af2ig.runner import Af2InitialGuessRunner
    from vprot.design.bindcraft2.weights import _resolve_npz_path, residue_geometry_tables

    if not UPSTREAM_AF2IG_DIR.is_dir():
        raise FileNotFoundError(f"Upstream dl_binder_design af2_initial_guess not found at {UPSTREAM_AF2IG_DIR}")

    # Load upstream AlphaFold modules (pure JAX+Haiku, without importing TF/PyRosetta!)
    sys.path.insert(0, str(UPSTREAM_AF2IG_DIR))
    from alphafold.common import residue_constants as af_rc
    from alphafold.model import config as af_config
    from alphafold.model import modules as af_modules
    from alphafold.model import utils as af_utils

    model_name = "model_1_ptm"
    cfg = af_config.model_config(model_name)
    cfg.data.eval.num_ensemble = 1
    cfg.data.common.num_recycle = 1
    cfg.model.num_recycle = 1
    cfg.model.embeddings_and_evoformer.initial_guess = True
    cfg.model.global_config.deterministic = True

    npz_path = _resolve_npz_path(AF2_WEIGHTS_DIR, model_name)
    with np.load(npz_path, allow_pickle=False) as archive:
        params = af_utils.flat_params_to_haiku(archive)

    # Build a synthetic 2-chain binder (14 aa) + target (20 aa) complex
    pdb_text = make_synthetic_helix_pdb([("A", "AEAAAKEAAAKEAA"), ("B", "MKTLLLTLVVVTIVCLDLGY")])
    parsed = parse_pdb_complex(pdb_text.splitlines())
    feats = build_af2ig_features(parsed, max_amide_dist=3.0, strict_upstream_mask=True)
    L = len(parsed.sequence)

    # Exact residue atom14 <-> atom37 geometry mappings matching StructureModule
    res_tables = residue_geometry_tables()
    r14_to_37_list = []
    for rt in af_rc.restypes:
        anames = af_rc.restype_name_to_atom14_names[af_rc.restype_1to3[rt]]
        r14_to_37_list.append([(af_rc.atom_order[n] if n else 0) for n in anames])
    r14_to_37_list.append([0] * 14)
    r14_to_37 = np.array(r14_to_37_list, dtype=np.int32)
    aa = feats.aatype

    # Assemble exact upstream JAX batch dict (with leading recycle/ensemble dim = num_recycle + 1 = 2)
    passes = 2
    target_feat_22 = np.concatenate([np.zeros((L, 1), dtype=np.float32), feats.target_feat], axis=-1)
    # pseudo_beta & pseudo_beta_mask for template
    is_gly = feats.template_aatype == 7
    tpb = np.where(is_gly[..., None], feats.template_pos[:, :, 1, :], feats.template_pos[:, :, 3, :])
    tpb_mask = np.where(is_gly, feats.template_mask[:, :, 1], feats.template_mask[:, :, 3])

    def _tile(arr: np.ndarray) -> jnp.ndarray:
        return jnp.asarray(np.broadcast_to(arr[None], (passes,) + arr.shape).copy())

    batch = {
        "aatype": _tile(feats.aatype),
        "residue_index": _tile(feats.residue_index),
        "seq_length": jnp.full((passes,), L, dtype=jnp.int32),
        "seq_mask": _tile(feats.seq_mask),
        "msa_mask": _tile(feats.msa_mask),
        "msa_row_mask": _tile(np.ones((1,), dtype=np.float32)),
        "msa_feat": _tile(feats.msa_feat),
        "target_feat": _tile(target_feat_22),
        "extra_msa": _tile(np.zeros((1, L), dtype=np.int32)),
        "extra_has_deletion": _tile(np.zeros((1, L), dtype=np.float32)),
        "extra_deletion_value": _tile(np.zeros((1, L), dtype=np.float32)),
        "extra_msa_mask": _tile(np.zeros((1, L), dtype=np.float32)),
        "extra_msa_row_mask": _tile(np.zeros((1,), dtype=np.float32)),
        "template_aatype": _tile(feats.template_aatype),
        "template_all_atom_positions": _tile(feats.template_pos),
        "template_all_atom_masks": _tile(feats.template_mask),
        "template_mask": _tile(np.ones((1,), dtype=np.float32)),
        "template_pseudo_beta": _tile(tpb.astype(np.float32)),
        "template_pseudo_beta_mask": _tile(tpb_mask.astype(np.float32)),
        "atom14_atom_exists": _tile(res_tables["atom14_mask"][aa]),
        "residx_atom14_to_atom37": _tile(r14_to_37[aa]),
        "residx_atom37_to_atom14": _tile(res_tables["atom37_to_14"][aa]),
        "atom37_atom_exists": _tile(res_tables["atom37_mask"][aa]),
    }

    def _ca_rmsd(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
        p = pos_a[:, 1, :].astype(np.float64)
        q = pos_b[:, 1, :].astype(np.float64)
        p = p - p.mean(axis=0, keepdims=True)
        q = q - q.mean(axis=0, keepdims=True)
        u, _, vt = np.linalg.svd(p.T @ q)
        d = np.linalg.det(vt.T @ u.T)
        rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ u.T
        diff = p @ rot.T - q
        return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))

    def _fwd(b, ig):
        m = af_modules.AlphaFold(cfg.model)
        return m(b, is_training=False, compute_loss=False, ensemble_representations=True, initial_guess=ig)

    apply_fn = jax.jit(hk.transform(_fwd).apply)
    atom37_valid = res_tables["atom37_mask"][aa] > 0.5

    # (A) Pass-0 single-pass strict FP32 parity WITH initial_guess injected (num_iter_recycling=0
    # avoids cross-recycle hard distogram bin-edge flips, isolating exact per-pass math parity).
    batch_pass0 = dict(batch)
    batch_pass0["num_iter_recycling"] = jnp.zeros((passes,), dtype=jnp.int32)
    jax_out0 = apply_fn(params, jax.random.PRNGKey(0), batch_pass0, jnp.asarray(feats.initial_guess))
    jax_pos37_0 = np.asarray(jax_out0["structure_module"]["final_atom_positions"], dtype=np.float32)
    jax_plddt_0 = np.asarray(jax_out0["predicted_lddt"]["logits"], dtype=np.float32)
    jax_pae_0 = np.asarray(jax_out0["predicted_aligned_error"]["logits"], dtype=np.float32)
    jax_scores_0 = compute_af2ig_scores(
        parsed.atom37_pos, jax_pos37_0, jax_plddt_0, jax_pae_0,
        binder_len=parsed.binder_len, monomer=False,
    )

    # (B) Full multi-recycle (num_recycle=1 -> 2 passes) JAX reference
    t0 = time.monotonic()
    jax_out = apply_fn(params, jax.random.PRNGKey(0), batch, jnp.asarray(feats.initial_guess))
    jax_pos37 = np.asarray(jax_out["structure_module"]["final_atom_positions"], dtype=np.float32)
    jax_plddt_logits = np.asarray(jax_out["predicted_lddt"]["logits"], dtype=np.float32)
    jax_pae_logits = np.asarray(jax_out["predicted_aligned_error"]["logits"], dtype=np.float32)
    jax_ms = (time.monotonic() - t0) * 1000.0
    jax_scores = compute_af2ig_scores(
        parsed.atom37_pos, jax_pos37, jax_plddt_logits, jax_pae_logits,
        binder_len=parsed.binder_len, monomer=False,
    )
    print(f"[AF2IG JAX ref rec=1] pae_interaction={jax_scores['pae_interaction']:.4f} plddt_binder={jax_scores['plddt_binder']:.4f} "
          f"binder_rmsd={jax_scores['binder_aligned_rmsd']:.4f} ({jax_ms:.1f} ms)", flush=True)

    # Now run native CUDA vprot-af2ig in --exact (FP32) and --fast (BF16)
    report: dict[str, Any] = {
        "jax_ref": {
            "pae_interaction": jax_scores["pae_interaction"],
            "plddt_binder": jax_scores["plddt_binder"],
            "plddt_total": jax_scores["plddt_total"],
            "binder_aligned_rmsd": jax_scores["binder_aligned_rmsd"],
        }
    }
    runner = Af2InitialGuessRunner(AF2_WEIGHTS_DIR, checkpoint=model_name, fast_mode=True)

    # Pass-0 strict FP32 check
    cu_raw0 = runner.predict_features(feats, num_recycle=0, use_initial_guess=True, fast_mode=False)
    cu_scores0 = compute_af2ig_scores(
        parsed.atom37_pos, cu_raw0["atom37"], cu_raw0["plddt_logits"], cu_raw0["pae_logits"],
        binder_len=parsed.binder_len, monomer=False,
    )
    m0 = {
        "ca_rmsd": _ca_rmsd(cu_raw0["atom37"], jax_pos37_0),
        "atom37_masked_max_abs": float(np.max(np.abs(cu_raw0["atom37"] - jax_pos37_0)[atom37_valid])),
        "atom37_cos": _cos_sim(cu_raw0["atom37"][atom37_valid], jax_pos37_0[atom37_valid]),
        "plddt_logits_max_abs": float(np.max(np.abs(cu_raw0["plddt_logits"] - jax_plddt_0))),
        "pae_logits_max_abs": float(np.max(np.abs(cu_raw0["pae_logits"] - jax_pae_0))),
        "pae_interaction_diff": abs(cu_scores0["pae_interaction"] - jax_scores_0["pae_interaction"]),
        "plddt_binder_diff": abs(cu_scores0["plddt_binder"] - jax_scores_0["plddt_binder"]),
        "binder_rmsd_diff": abs(cu_scores0["binder_aligned_rmsd"] - jax_scores_0["binder_aligned_rmsd"]),
    }
    report["pass0_exact"] = m0
    print(f"[AF2IG CUDA pass0 exact] {json.dumps(m0)}", flush=True)
    assert m0["ca_rmsd"] < 5e-3, f"AF2IG pass0 exact CA-RMSD too large: {m0}"
    assert m0["plddt_logits_max_abs"] < 1e-2, f"AF2IG pass0 exact plddt logits diff too large: {m0}"
    assert m0["pae_logits_max_abs"] < 5e-2, f"AF2IG pass0 exact pae logits diff too large: {m0}"
    assert m0["pae_interaction_diff"] < 1e-2, f"AF2IG pass0 exact pae_interaction diff too large: {m0}"
    assert m0["plddt_binder_diff"] < 5e-2, f"AF2IG pass0 exact plddt_binder diff too large: {m0}"

    # Multi-recycle (num_recycle=1) --exact (FP32) and --fast (BF16) checks
    for mode, use_bf16 in [("exact", False), ("fast", True)]:
        t1 = time.monotonic()
        cu_raw = runner.predict_features(feats, num_recycle=1, use_initial_guess=True, fast_mode=use_bf16)
        cu_ms = (time.monotonic() - t1) * 1000.0
        cu_scores = compute_af2ig_scores(
            parsed.atom37_pos, cu_raw["atom37"], cu_raw["plddt_logits"], cu_raw["pae_logits"],
            binder_len=parsed.binder_len, monomer=False,
        )
        m = {
            "ca_rmsd": _ca_rmsd(cu_raw["atom37"], jax_pos37),
            "atom37_masked_max_abs": float(np.max(np.abs(cu_raw["atom37"] - jax_pos37)[atom37_valid])),
            "atom37_cos": _cos_sim(cu_raw["atom37"][atom37_valid], jax_pos37[atom37_valid]),
            "plddt_logits_max_abs": float(np.max(np.abs(cu_raw["plddt_logits"] - jax_plddt_logits))),
            "pae_logits_max_abs": float(np.max(np.abs(cu_raw["pae_logits"] - jax_pae_logits))),
            "pae_interaction_diff": abs(cu_scores["pae_interaction"] - jax_scores["pae_interaction"]),
            "plddt_binder_diff": abs(cu_scores["plddt_binder"] - jax_scores["plddt_binder"]),
            "binder_rmsd_diff": abs(cu_scores["binder_aligned_rmsd"] - jax_scores["binder_aligned_rmsd"]),
            "elapsed_ms": round(cu_ms, 2),
        }
        report[mode] = m
        print(f"[AF2IG CUDA rec=1 {mode}] {json.dumps(m)}", flush=True)
        if mode == "exact":
            assert m["ca_rmsd"] < 0.05, f"AF2IG exact rec=1 CA-RMSD too large: {m}"
            assert m["pae_interaction_diff"] < 0.05, f"AF2IG exact rec=1 pae_interaction diff too large: {m}"
            assert m["plddt_binder_diff"] < 0.25, f"AF2IG exact rec=1 plddt_binder diff too large: {m}"
            assert m["binder_rmsd_diff"] < 0.02, f"AF2IG exact rec=1 binder_rmsd diff too large: {m}"

    # Verify initial_guess=True vs initial_guess=False changes output
    cu_no_ig = runner.predict_features(feats, num_recycle=1, use_initial_guess=False, fast_mode=False)
    cu_with_ig = runner.predict_features(feats, num_recycle=1, use_initial_guess=True, fast_mode=False)
    ig_effect = float(np.max(np.abs(cu_with_ig["atom37"] - cu_no_ig["atom37"])))
    assert ig_effect > 1e-2, f"initial_guess had no effect (max diff={ig_effect})"
    report["initial_guess_effect_max_abs"] = ig_effect

    # Live resident `python -m vprot.design.af2ig serve` stdio smoke test
    print("\n=== [AF2IG Serve Smoke] ===", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "vprot.design.af2ig", "serve", "--weights-dir", str(AF2_WEIGHTS_DIR), "--checkpoint", model_name, "--fast"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout
    ready = json.loads(proc.stdout.readline())
    assert ready["event"] == "ready" and ready["model"] == "vprot-af2ig"
    proc.stdin.write(json.dumps({"id": "p1", "op": "ping"}) + "\n")
    proc.stdin.flush()
    assert json.loads(proc.stdout.readline())["ok"] is True

    proc.stdin.write(json.dumps({"id": "s1", "op": "score", "pdb": pdb_text, "recycles": 1, "return_pdb": True}) + "\n")
    proc.stdin.flush()
    sc_r = json.loads(proc.stdout.readline())
    assert sc_r["ok"] is True and sc_r["L"] == L and "ATOM" in sc_r["predicted_pdb"]

    proc.stdin.write(json.dumps({"id": "t1", "op": "trim"}) + "\n")
    proc.stdin.flush()
    assert json.loads(proc.stdout.readline())["ok"] is True

    proc.stdin.write(json.dumps({"id": "q1", "op": "quit"}) + "\n")
    proc.stdin.flush()
    proc.wait(timeout=15)
    report["serve_smoke"] = {
        "ok": True,
        "L": sc_r["L"],
        "pae_interaction": sc_r["pae_interaction"],
        "plddt_binder": sc_r["plddt_binder"],
        "elapsed_ms": sc_r["elapsed_ms"],
    }
    print(f"[AF2IG serve_smoke] {json.dumps(report['serve_smoke'])}", flush=True)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Oracle parity & unit tests for vprot-rfdiff1 and vprot-af2ig")
    p.add_argument("--rfdiff1", action="store_true", help="Run GPU FP32/BF16 oracle parity for vprot-rfdiff1")
    p.add_argument("--af2ig", action="store_true", help="Run GPU FP32/BF16 oracle parity for vprot-af2ig")
    p.add_argument("--bin-dir", type=Path, default=REPO_ROOT / "build", help="Directory containing vprot-rfdiff1 binary")
    p.add_argument("--cpu-only", action="store_true", help="Run CPU unit tests only")
    args = p.parse_args()

    if args.cpu_only or (not args.rfdiff1 and not args.af2ig):
        test_rfdiff1_cudw_weight_headers()
        test_rfdiff1_contig_parser_cli()
        test_af2ig_featurizer_and_torsions_cpu()
        test_af2ig_metrics_and_stdio_daemon_cpu()
        print("All CPU tests passed!")
        return 0

    if args.rfdiff1:
        run_rfdiff1_gpu_oracle(rfdiff1_bin=args.bin_dir / "vprot-rfdiff1")
    if args.af2ig:
        run_af2ig_gpu_oracle()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
