"""Regression tests for Apple Silicon Metal ProteinMPNN arena sizing and batch auto-chunking."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vprot.design.mpnn.pack_weights import write_cudw

REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_vprot_mpnn() -> Path | None:
    cand = REPO_ROOT / "build" / "vprot-mpnn"
    return cand if cand.is_file() and os.access(cand, os.X_OK) else None


def _run_mpnn(cmd: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        if "No Metal GPU device available" in (res.stderr or "") or "No Metal GPU device available" in (res.stdout or ""):
            pytest.skip("No Metal GPU device available on this macOS host")
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")
    return res


def _make_synthetic_mpnn_cudw(out_path: Path, H: int = 128) -> Path:
    rng = np.random.default_rng(12345)
    s = lambda *shape: (rng.standard_normal(shape) * 0.05).astype(np.float32)
    ones = lambda n: np.ones((n,), dtype=np.float32)
    zeros = lambda n: np.zeros((n,), dtype=np.float32)

    tensors: dict[str, np.ndarray] = {
        "features.embeddings.linear.weight": s(16, 66),
        "features.embeddings.linear.bias": zeros(16),
        "features.edge_embedding.weight": s(H, 416),
        "features.norm_edges.weight": ones(H),
        "features.norm_edges.bias": zeros(H),
        "W_e.weight": s(H, H),
        "W_e.bias": zeros(H),
        "W_s.weight": s(21, H),
        "W_out.weight": s(21, H),
        "W_out.bias": zeros(21),
    }
    for l in range(3):
        ep = f"encoder_layers.{l}."
        tensors[f"{ep}W1.weight"] = s(H, 3 * H)
        tensors[f"{ep}W1.bias"] = zeros(H)
        tensors[f"{ep}W2.weight"] = s(H, H)
        tensors[f"{ep}W2.bias"] = zeros(H)
        tensors[f"{ep}W3.weight"] = s(H, H)
        tensors[f"{ep}W3.bias"] = zeros(H)
        tensors[f"{ep}W11.weight"] = s(H, 3 * H)
        tensors[f"{ep}W11.bias"] = zeros(H)
        tensors[f"{ep}W12.weight"] = s(H, H)
        tensors[f"{ep}W12.bias"] = zeros(H)
        tensors[f"{ep}W13.weight"] = s(H, H)
        tensors[f"{ep}W13.bias"] = zeros(H)
        for n in ("norm1", "norm2", "norm3"):
            tensors[f"{ep}{n}.weight"] = ones(H)
            tensors[f"{ep}{n}.bias"] = zeros(H)
        tensors[f"{ep}dense.W_in.weight"] = s(4 * H, H)
        tensors[f"{ep}dense.W_in.bias"] = zeros(4 * H)
        tensors[f"{ep}dense.W_out.weight"] = s(H, 4 * H)
        tensors[f"{ep}dense.W_out.bias"] = zeros(H)

        dp = f"decoder_layers.{l}."
        tensors[f"{dp}W1.weight"] = s(H, 4 * H)
        tensors[f"{dp}W1.bias"] = zeros(H)
        tensors[f"{dp}W2.weight"] = s(H, H)
        tensors[f"{dp}W2.bias"] = zeros(H)
        tensors[f"{dp}W3.weight"] = s(H, H)
        tensors[f"{dp}W3.bias"] = zeros(H)
        for n in ("norm1", "norm2"):
            tensors[f"{dp}{n}.weight"] = ones(H)
            tensors[f"{dp}{n}.bias"] = zeros(H)
        tensors[f"{dp}dense.W_in.weight"] = s(4 * H, H)
        tensors[f"{dp}dense.W_in.bias"] = zeros(4 * H)
        tensors[f"{dp}dense.W_out.weight"] = s(H, 4 * H)
        tensors[f"{dp}dense.W_out.bias"] = zeros(H)

    write_cudw(tensors, out_path)
    return out_path


def _write_helix_pdb(path: Path, L: int, chain_split: int | None = None, shift: float = 0.0) -> Path:
    lines: list[str] = []
    atom_id = 1
    for i in range(L):
        chain = "A" if (chain_split is None or i < chain_split) else "B"
        resno = (i + 1) if (chain_split is None or i < chain_split) else (i - chain_split + 1)
        theta = i * 1.745
        cx = 2.3 * np.cos(theta) + shift
        cy = 2.3 * np.sin(theta)
        cz = 1.5 * i
        coords = (
            ("N ", cx - 0.5, cy - 0.4, cz - 0.5, "N"),
            ("CA", cx, cy, cz, "C"),
            ("C ", cx + 0.6, cy + 0.3, cz + 0.5, "C"),
            ("O ", cx + 0.8, cy + 1.1, cz + 0.7, "O"),
        )
        for aname, x, y, z, elem in coords:
            lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} ALA {chain}{resno:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00           {elem}"
            )
            atom_id += 1
    lines.append("END\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _populate_verify_fixtures(fix_dir: Path, L: int, B: int) -> None:
    fix_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    X = np.zeros((L, 4, 3), dtype=np.float32)
    for i in range(L):
        X[i, 0] = [i * 3.8 - 0.5, -0.3, 0.0]
        X[i, 1] = [i * 3.8, 0.0, 0.0]
        X[i, 2] = [i * 3.8 + 0.6, 0.4, 0.2]
        X[i, 3] = [i * 3.8 + 0.8, 1.2, 0.4]
    mask = np.ones((L,), dtype=np.float32)
    res_idx = np.arange(1, L + 1, dtype=np.int32)
    chain_lbl = np.zeros((L,), dtype=np.int32)
    S_true = rng.integers(0, 20, size=(B, L), dtype=np.int32)
    cm = np.ones((B, L), dtype=np.float32)
    cm[:, :4] = 0.0
    order = np.stack([rng.permutation(L).astype(np.int32) for _ in range(B)], axis=0)
    omit = np.zeros((21,), dtype=np.float32)
    omit[20] = 1.0

    X.tofile(fix_dir / "X.f32")
    mask.tofile(fix_dir / "mask.f32")
    res_idx.tofile(fix_dir / "residue_idx.i32")
    chain_lbl.tofile(fix_dir / "chain_labels.i32")
    S_true.tofile(fix_dir / "S_true.i32")
    cm.tofile(fix_dir / "chain_mask_eff.f32")
    order.tofile(fix_dir / "decoding_order.i32")
    omit.tofile(fix_dir / "omit_AAs.f32")


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Silicon Metal only")
def test_metal_mpnn_chunked_vs_unchunked_parity(tmp_path: Path) -> None:
    mpnn_bin = _find_vprot_mpnn()
    if mpnn_bin is None:
        pytest.skip("build/vprot-mpnn not compiled")

    cudw = _make_synthetic_mpnn_cudw(tmp_path / "synth_mpnn.cudw")
    L, B, K = 32, 11, 16
    dir_full = tmp_path / "full"
    dir_chunk = tmp_path / "chunk"
    _populate_verify_fixtures(dir_full, L, B)
    _populate_verify_fixtures(dir_chunk, L, B)

    for mode_flag in ("--exact", "--fast"):
        _run_mpnn(
            [str(mpnn_bin), "verify", "--weights", str(cudw), "--fixture-dir", str(dir_full), "--L", str(L), "--B", str(B), "--K", str(K), mode_flag],
        )
        env_small = dict(os.environ, VPROT_METAL_MAX_ARENA_BYTES="1500000")
        _run_mpnn(
            [str(mpnn_bin), "verify", "--weights", str(cudw), "--fixture-dir", str(dir_chunk), "--L", str(L), "--B", str(B), "--K", str(K), mode_flag],
            env=env_small,
        )

        s_full = np.fromfile(dir_full / "cu_S_sample.i32", dtype=np.int32)
        s_chunk = np.fromfile(dir_chunk / "cu_S_sample.i32", dtype=np.int32)
        np.testing.assert_array_equal(s_chunk, s_full)

        tol = 1e-5 if mode_flag == "--exact" else 5e-3
        for fname in ("cu_log_probs.f32", "cu_sample_probs.f32", "cu_sample_logits.f32"):
            a = np.fromfile(dir_full / fname, dtype=np.float32)
            b = np.fromfile(dir_chunk / fname, dtype=np.float32)
            np.testing.assert_allclose(b, a, rtol=tol, atol=tol, err_msg=f"{mode_flag} mismatch in {fname}")


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Silicon Metal only")
def test_metal_mpnn_multistate_chunked_parity_and_large_batch_bench(tmp_path: Path) -> None:
    mpnn_bin = _find_vprot_mpnn()
    if mpnn_bin is None:
        pytest.skip("build/vprot-mpnn not compiled")

    cudw = _make_synthetic_mpnn_cudw(tmp_path / "synth_mpnn.cudw")

    pdb0 = _write_helix_pdb(tmp_path / "state0.pdb", L=24, chain_split=12, shift=0.0)
    pdb1 = _write_helix_pdb(tmp_path / "state1.pdb", L=24, chain_split=12, shift=0.35)
    out_full = tmp_path / "ms_full.json"
    out_chunk = tmp_path / "ms_chunk.json"

    base_cmd = [
        str(mpnn_bin),
        "multistate",
        "--weights",
        str(cudw),
        "--pdbs",
        f"{pdb0},{pdb1}",
        "--binder-chain",
        "B",
        "--design-positions",
        "1-10",
        "--num-seqs",
        "9",
        "--temp",
        "0.2",
        "--seed",
        "42",
        "--exact",
    ]
    _run_mpnn([*base_cmd, "--out-json", str(out_full)])
    env_small = dict(os.environ, VPROT_METAL_MAX_ARENA_BYTES="1048576")
    _run_mpnn([*base_cmd, "--out-json", str(out_chunk)], env=env_small)

    j_full = json.loads(out_full.read_text(encoding="utf-8"))
    j_chunk = json.loads(out_chunk.read_text(encoding="utf-8"))
    seqs_full = [row["seq"] for row in j_full["sequences"]]
    seqs_chunk = [row["seq"] for row in j_chunk["sequences"]]
    assert seqs_chunk == seqs_full
    scores_full = np.array([row["score"] for row in j_full["sequences"]], dtype=np.float32)
    scores_chunk = np.array([row["score"] for row in j_chunk["sequences"]], dtype=np.float32)
    np.testing.assert_allclose(scores_chunk, scores_full, rtol=1e-5, atol=1e-5)

    # `vprot-mpnn bench --B 128` and `verify --L 233 --B 128` previously asked for ~4.26 GiB (> 4.00 GiB maxBufferLength on 8 GB Macs).
    pdb_233 = _write_helix_pdb(tmp_path / "l233.pdb", L=233)
    res = _run_mpnn([str(mpnn_bin), "bench", "--weights", str(cudw), "--pdb", str(pdb_233), "--B", "128", "--iters", "2"])
    assert "B=128" in res.stdout

    dir_233 = tmp_path / "verify_l233_b128"
    _populate_verify_fixtures(dir_233, L=233, B=128)
    _run_mpnn(
        [str(mpnn_bin), "verify", "--weights", str(cudw), "--fixture-dir", str(dir_233), "--L", "233", "--B", "128", "--K", "48", "--fast"],
    )
    lp_233 = np.fromfile(dir_233 / "cu_log_probs.f32", dtype=np.float32)
    assert lp_233.shape == (128 * 233 * 21,)
    assert np.all(np.isfinite(lp_233))
