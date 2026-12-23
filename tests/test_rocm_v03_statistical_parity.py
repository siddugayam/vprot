#!/usr/bin/env python3
"""Statistical parity, reproducibility, and cross-seed independence suite for
all 13 vProt v0.3 AMD ROCm / HIP engines (CDNA wave64 & RDNA wave32).

Runs strictly sequentially (1 GPU process at a time, N=8 seeds per stochastic
engine by default) with per-RPC timeouts so a single Slurm GPU allocation
stays well bounded.

Covers:
  1. Deterministic engines (8):
     vprot-esmc, vprot-progen2 (greedy), vprot-esm-if1 (greedy),
     vprot-caliby (exact Potts score), vprot-af2ig, vprot-ef2inv,
     vprot-mosaic (--det), vprot-atlasfold (mlm_prob=0.0).
     -> Run-to-run exact reproducibility (max_abs == 0.0 / identical output).

  2. Stochastic generative engines (8, N=8 seeds):
     vprot-progen2 (T=0.9), vprot-esm-if1 (T=0.5), vprot-caliby (DLMC T=0.2),
     vprot-rfdiff1, vprot-pxdesign, vprot-genie3 (eta=1.0),
     vprot-complexa (SDE), vprot-rfd3 (EDM).
     -> (a) Same-seed reproducibility (seed=42 twice -> RMSD == 0.0 / identical seq)
     -> (b) Cross-seed independence across N=8 seeds (pairwise RMSD / Hamming > 0,
            no RNG collapse/aliasing, lag-1 autocorrelation check)
     -> (c) Distributional parity (--exact vs --fast) via two-sample KS
            (scipy.stats.ks_2samp) and Mann-Whitney U (scipy.stats.mannwhitneyu)
            on physical/sequence observables (CA-CA bond length, Rg, clashes,
            Shannon AA entropy, NLL / Potts energy / perplexity).

Usage:
    .venv/bin/python tests/test_rocm_v03_statistical_parity.py
    .venv/bin/python tests/test_rocm_v03_statistical_parity.py --only det
    .venv/bin/python tests/test_rocm_v03_statistical_parity.py --only stoch
    .venv/bin/python tests/test_rocm_v03_statistical_parity.py --build-dir build --n-seeds 8
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import select
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = REPO_ROOT / "build"
DEFAULT_WEIGHTS_DIR = Path(os.environ.get("VPROT_WEIGHTS_DIR", str(REPO_ROOT / "weights")))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ============================================================================
# AMD ROCm GPU Detection & Geometry / Sequence / Statistical Helpers
# ============================================================================

AA3_MAP = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def detect_rocm_arch() -> dict[str, str]:
    """Detect active AMD GPU architecture (e.g. gfx908, gfx90a, gfx942, gfx1100)."""
    arch = "unknown"
    name = "unknown"
    try:
        out = subprocess.check_output(["rocminfo"], text=True, stderr=subprocess.DEVNULL, timeout=10)
        for block in re.split(r"(?m)^\*{3,}\s*$", out):
            if not re.search(r"Device Type:\s+GPU", block):
                continue
            m_arch = re.search(r"Name:\s+(gfx[0-9a-f]+)", block)
            if m_arch:
                arch = m_arch.group(1)
            m_mkt = re.search(r"Marketing Name:\s+(.+)", block)
            if m_mkt:
                name = m_mkt.group(1).strip()
            if arch != "unknown":
                break
    except Exception:
        pass
    fast_dtype = os.environ.get("VPROT_ROCM_FAST_DTYPE", "")
    if not fast_dtype:
        if arch.startswith(("gfx908", "gfx10", "gfx11", "gfx12")):
            fast_dtype = "fp16"
        elif arch.startswith(("gfx90a", "gfx942", "gfx950")):
            fast_dtype = "bf16"
        else:
            fast_dtype = "auto"
    return {"gcn_arch": arch, "marketing_name": name, "fast_dtype": fast_dtype}


def make_helix_pdb(seq: str, chain: str = "A") -> str:
    """Create a realistic ideal alpha-helix PDB with N, CA, C, O, CB atoms."""
    lines: list[str] = []
    serial = 1
    for i, aa1 in enumerate(seq):
        aa3 = AA3_MAP.get(aa1, "ALA")
        ang = i * (99.3 * math.pi / 180.0)
        r = 2.31
        ca = np.array([r * math.cos(ang), r * math.sin(ang), i * 1.513], dtype=np.float64)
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
    lines.append("TER\nEND\n")
    return "".join(lines)


def parse_ca_from_pdb_text(pdb_text: str, chain: str | None = None) -> np.ndarray:
    coords: list[list[float]] = []
    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if len(line) >= 54 and line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            if chain is not None and line[21] != chain:
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(coords, dtype=np.float64)


def parse_ca_from_cif_text(cif_text: str) -> np.ndarray:
    coords: list[list[float]] = []
    for line in cif_text.splitlines():
        if line.startswith("ATOM "):
            parts = line.split()
            if len(parts) >= 13 and parts[3] == "CA":
                coords.append([float(parts[10]), float(parts[11]), float(parts[12])])
    return np.asarray(coords, dtype=np.float64)


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    assert a.shape == b.shape and a.ndim == 2 and a.shape[1] == 3, f"Bad shapes {a.shape} vs {b.shape}"
    p = a - a.mean(axis=0, keepdims=True)
    q = b - b.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.linalg.det(vt.T @ u.T)
    rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ u.T
    diff = p @ rot.T - q
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def raw_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def struct_observables(ca: np.ndarray) -> dict[str, float]:
    """Compute physical backbone observables from CA coordinates [L, 3]."""
    assert ca.ndim == 2 and ca.shape[0] >= 4 and ca.shape[1] == 3
    assert np.all(np.isfinite(ca)), "Non-finite CA coordinates"
    diffs = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
    ca_ca_mean = float(np.mean(diffs))
    ctr = ca - ca.mean(axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum(ctr * ctr, axis=-1))))
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    idx = np.arange(ca.shape[0])
    sep_mask = np.abs(idx[:, None] - idx[None, :]) >= 2
    clashes = float(np.sum((dmat < 2.5) & sep_mask) / 2.0)
    return {"ca_ca_mean": ca_ca_mean, "rg": rg, "clashes": clashes}


def seq_shannon_entropy(seq: str) -> float:
    if not seq:
        return 0.0
    cnt = Counter(seq)
    n = float(len(seq))
    return float(-sum((c / n) * math.log2(c / n) for c in cnt.values()))


def hamming_fraction(a: str, b: str) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    mism = sum(x != y for x, y in zip(a[:n], b[:n])) + abs(len(a) - len(b))
    return float(mism) / float(max(len(a), len(b)))


def lag1_autocorr(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size < 4 or np.std(arr) < 1e-12:
        return 0.0
    x = arr[:-1] - arr[:-1].mean()
    y = arr[1:] - arr[1:].mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denom) if denom > 1e-12 else 0.0


def two_sample_parity(name: str, exact_vals: list[float], fast_vals: list[float]) -> dict[str, Any]:
    """Run two-sample KS and Mann-Whitney U tests between --exact and --fast."""
    ex = np.asarray(exact_vals, dtype=np.float64)
    fa = np.asarray(fast_vals, dtype=np.float64)
    assert np.all(np.isfinite(ex)) and np.all(np.isfinite(fa)), f"{name}: non-finite values"
    mean_ex, mean_fa = float(ex.mean()), float(fa.mean())
    std_ex, std_fa = float(ex.std()), float(fa.std())
    max_diff = float(np.max(np.abs(ex - fa))) if ex.shape == fa.shape else abs(mean_ex - mean_fa)

    if std_ex < 1e-12 and std_fa < 1e-12:
        ok = abs(mean_ex - mean_fa) < 1e-3
        assert ok, f"{name}: constant mismatch exact={mean_ex} fast={mean_fa}"
        return {
            "mean_exact": round(mean_ex, 5),
            "mean_fast": round(mean_fa, 5),
            "ks_p": 1.0,
            "mwu_p": 1.0,
            "degenerate": True,
        }

    ks = stats.ks_2samp(ex, fa)
    mwu = stats.mannwhitneyu(ex, fa, alternative="two-sided")
    ks_p = float(ks.pvalue)
    mwu_p = float(mwu.pvalue)
    assert (ks_p >= 0.01 and mwu_p >= 0.01) or max_diff < 1e-2, (
        f"{name}: distributional parity failed! exact={mean_ex:.4f}+-{std_ex:.4f}, "
        f"fast={mean_fa:.4f}+-{std_fa:.4f}, ks_p={ks_p:.4f}, mwu_p={mwu_p:.4f}"
    )
    return {
        "mean_exact": round(mean_ex, 5),
        "mean_fast": round(mean_fa, 5),
        "ks_p": round(ks_p, 4),
        "mwu_p": round(mwu_p, 4),
    }


class ServeSession:
    """Sequential JSON-over-stdio daemon wrapper with timeout protection."""

    def __init__(self, cmd: list[str], rpc_timeout_s: float = 120.0) -> None:
        self.cmd = cmd
        self.rpc_timeout_s = rpc_timeout_s
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin and self.proc.stdout
        ready_line = self._readline_timeout(rpc_timeout_s)
        if not ready_line:
            err = self._drain_stderr()
            raise RuntimeError(f"Daemon {cmd} failed before ready: {err}")
        self.ready = json.loads(ready_line)
        assert self.ready.get("event") == "ready", f"Bad ready: {self.ready}"
        self._seq = 0

    def _drain_stderr(self) -> str:
        if not self.proc.stderr:
            return ""
        try:
            self.proc.kill()
            _, err = self.proc.communicate(timeout=5)
            return err or ""
        except Exception:
            return ""

    def _readline_timeout(self, timeout_s: float) -> str:
        assert self.proc.stdout
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout_s)
        if not ready:
            err = self._drain_stderr()
            raise TimeoutError(f"Daemon {self.cmd[0]} timed out after {timeout_s}s: {err}")
        return self.proc.stdout.readline().strip()

    def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self._seq += 1
        req = dict(payload)
        req.setdefault("id", f"r{self._seq}")
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self._readline_timeout(self.rpc_timeout_s)
        if not line:
            err = self._drain_stderr()
            raise RuntimeError(f"Daemon EOF on {req}: {err}")
        resp = json.loads(line)
        assert resp.get("ok") is True, f"Daemon error on {req}: {resp}"
        return resp

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.rpc({"op": "quit"})
                self.proc.wait(timeout=20)
        except Exception:
            pass
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()

    def __enter__(self) -> "ServeSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ============================================================================
# Part 1: Deterministic Engine Reproducibility (8 Engines)
# ============================================================================

def test_deterministic_engines(
    build_dir: Path,
    weights_dir: Path,
    tmp_dir: Path,
    skip_af2ig: bool = False,
) -> dict[str, Any]:
    print("\n================ [PART 1] DETERMINISTIC REPRODUCIBILITY (8 ENGINES) ================", flush=True)
    report: dict[str, Any] = {}
    seq_short = "MKTLLLTLVVVTIVCLDLGYTLKGSQVDKIVVAVIGKAGSGKSTLLKQL"
    helix_pdb_text = make_helix_pdb("AEAAAKEAAAKEAAAKEAAAKEAAAKEAAA", chain="A")
    helix_pdb = tmp_dir / "helix30.pdb"
    helix_pdb.write_text(helix_pdb_text)

    # 1. vprot-esmc
    with ServeSession([str(build_dir / "vprot-esmc"), "serve", "--weights", str(weights_dir / "plm/esmc_300m.cudw"), "--exact"]) as s:
        e1 = np.asarray(s.rpc({"op": "embed", "sequence": seq_short, "pool": "mean"})["embedding"], dtype=np.float32)
        e2 = np.asarray(s.rpc({"op": "embed", "sequence": seq_short, "pool": "mean"})["embedding"], dtype=np.float32)
        sc1 = float(s.rpc({"op": "score", "sequence": seq_short, "masked": False})["scores"][0]["mean_log_prob"])
        sc2 = float(s.rpc({"op": "score", "sequence": seq_short, "masked": False})["scores"][0]["mean_log_prob"])
        diff_e = float(np.max(np.abs(e1 - e2)))
        diff_s = abs(sc1 - sc2)
        assert diff_e == 0.0 and diff_s == 0.0, f"esmc nondet: {diff_e}, {diff_s}"
        report["vprot-esmc"] = {"embed_max_abs": diff_e, "score_diff": diff_s, "pass": True}
    print(f"  [PASS det] vprot-esmc: {report['vprot-esmc']}", flush=True)

    # 2. vprot-progen2 (greedy)
    with ServeSession([str(build_dir / "vprot-progen2"), "serve", "--weights", str(weights_dir / "plm/progen2_small.cudw"), "--exact"]) as s:
        g1 = s.rpc({"op": "generate", "prompt": "1MEVVIVTGMSGAGK", "max_new_tokens": 24, "greedy": True})["samples"][0]
        g2 = s.rpc({"op": "generate", "prompt": "1MEVVIVTGMSGAGK", "max_new_tokens": 24, "greedy": True})["samples"][0]
        assert g1["raw_text"] == g2["raw_text"] and abs(g1["mean_log_prob"] - g2["mean_log_prob"]) == 0.0
        report["vprot-progen2-greedy"] = {"identical_text": True, "lp_diff": 0.0, "pass": True}
    print(f"  [PASS det] vprot-progen2 (greedy): {report['vprot-progen2-greedy']}", flush=True)

    # 3. vprot-esm-if1 (greedy + score)
    with ServeSession([str(build_dir / "vprot-esm-if1"), "serve", "--weights", str(weights_dir / "invfold/esm_if1.cudw"), "--exact"]) as s:
        sc1 = float(s.rpc({"op": "score", "pdb_path": str(helix_pdb), "chain": "A"})["ll"])
        sc2 = float(s.rpc({"op": "score", "pdb_path": str(helix_pdb), "chain": "A"})["ll"])
        d1 = s.rpc({"op": "design", "pdb_path": str(helix_pdb), "chain": "A", "num_seqs": 1, "greedy": True, "temp": 0.0})["sequences"][0]["seq"]
        d2 = s.rpc({"op": "design", "pdb_path": str(helix_pdb), "chain": "A", "num_seqs": 1, "greedy": True, "temp": 0.0})["sequences"][0]["seq"]
        assert abs(sc1 - sc2) == 0.0 and d1 == d2
        report["vprot-esm-if1-greedy"] = {"ll_diff": 0.0, "identical_seq": True, "pass": True}
    print(f"  [PASS det] vprot-esm-if1 (greedy): {report['vprot-esm-if1-greedy']}", flush=True)

    # 4. vprot-caliby (exact Potts score)
    with ServeSession([str(build_dir / "vprot-caliby"), "serve", "--weights", str(weights_dir / "invfold/caliby.cudw"), "--exact"]) as s:
        u1 = float(s.rpc({"op": "score", "pdb_path": str(helix_pdb), "chain": "A"})["energy"])
        u2 = float(s.rpc({"op": "score", "pdb_path": str(helix_pdb), "chain": "A"})["energy"])
        assert abs(u1 - u2) == 0.0
        report["vprot-caliby-exact"] = {"energy_diff": 0.0, "pass": True}
    print(f"  [PASS det] vprot-caliby (exact score): {report['vprot-caliby-exact']}", flush=True)

    # 5. vprot-af2ig (exact & fast reproducibility + exact-vs-fast RMSD)
    if not skip_af2ig:
        from vprot.design.af2ig.runner import Af2InitialGuessRunner
        from tests.oracle_rfdiff1_af2ig import make_synthetic_helix_pdb

        af2_dir = weights_dir / "alphafold"
        if not af2_dir.is_dir():
            af2_dir = weights_dir / "alphafold2"
        cplx_pdb = make_synthetic_helix_pdb([("A", "AEAAAKEAAAKEAA"), ("B", "MKTLLLTLVVVTIVCLDLGY")])
        runner = Af2InitialGuessRunner(af2_dir, checkpoint="model_1_ptm", fast_mode=False)
        r1 = runner.score_pdb_text(cplx_pdb, num_recycle=1, fast_mode=False, return_pdb=True)
        r2 = runner.score_pdb_text(cplx_pdb, num_recycle=1, fast_mode=False, return_pdb=True)
        rf = runner.score_pdb_text(cplx_pdb, num_recycle=1, fast_mode=True, return_pdb=True)
        ca1 = parse_ca_from_pdb_text(r1["predicted_pdb"])
        ca2 = parse_ca_from_pdb_text(r2["predicted_pdb"])
        caf = parse_ca_from_pdb_text(rf["predicted_pdb"])
        rmsd_rep = raw_rmsd(ca1, ca2)
        rmsd_ef = kabsch_rmsd(ca1, caf)
        assert rmsd_rep == 0.0 and abs(r1["pae_interaction"] - r2["pae_interaction"]) == 0.0
        assert rmsd_ef < 0.05, f"af2ig exact vs fast RMSD too large: {rmsd_ef}"
        report["vprot-af2ig"] = {
            "rep_rmsd": rmsd_rep,
            "pae_rep_diff": 0.0,
            "exact_vs_fast_rmsd": round(rmsd_ef, 6),
            "pass": True,
        }
        runner._core.unload_all()
        del runner
        gc.collect()
        print(f"  [PASS det] vprot-af2ig: {report['vprot-af2ig']}", flush=True)
    else:
        print("  [SKIP det] vprot-af2ig (--skip-af2ig)", flush=True)

    # 6. vprot-ef2inv (deterministic optimization with fixed seed)
    ef2_esmc = weights_dir / "ef2inv/esmc_300m.cudw"
    if not ef2_esmc.is_file():
        ef2_esmc = weights_dir / "plm/esmc_300m.cudw"
    with ServeSession([
        str(build_dir / "vprot-ef2inv"), "serve",
        "--esmc", str(ef2_esmc),
        "--ef2", str(weights_dir / "ef2inv/ef2_fast_300m.cudw"),
        "--exact",
    ]) as s:
        req = {
            "op": "design",
            "target_sequence": "AFTVTVPKDLYVVEYGSNMTIECKFPVE",
            "binder_len": 16,
            "steps": 2,
            "lm_passes": 2,
            "seed": 42,
        }
        d1 = s.rpc(req)
        d2 = s.rpc(req)
        assert d1["binder_sequence"] == d2["binder_sequence"]
        loss_diff = abs(float(d1["best_loss"]) - float(d2["best_loss"]))
        assert loss_diff == 0.0, f"ef2inv nondet loss_diff={loss_diff}"
        report["vprot-ef2inv"] = {"identical_seq": True, "loss_diff": loss_diff, "pass": True}
    print(f"  [PASS det] vprot-ef2inv: {report['vprot-ef2inv']}", flush=True)

    # 7. vprot-mosaic (--exact --det)
    with ServeSession([
        str(build_dir / "vprot-mosaic"), "serve",
        "--bundle", str(weights_dir / "mosaic/af3am-boltz2"),
        "--family", "boltz2",
        "--exact", "--det",
    ]) as s:
        req = {
            "op": "design",
            "target_sequence": "KKAVINGEQIRSISDLHQTLKKELALPEYYGENLDALWDA",
            "binder_length": 20,
            "steps": 2,
            "steps2": 1,
            "recycles": 1,
            "seed": 7,
            "w_bt_contact": 2.0,
            "w_within_contact": 1.0,
        }
        d1 = s.rpc(req)
        d2 = s.rpc(req)
        assert d1["binder_sequence"] == d2["binder_sequence"]
        loss_diff = abs(float(d1["best_loss"]) - float(d2["best_loss"]))
        assert loss_diff == 0.0, f"mosaic nondet loss_diff={loss_diff}"
        report["vprot-mosaic"] = {"identical_seq": True, "loss_diff": loss_diff, "pass": True}
    print(f"  [PASS det] vprot-mosaic (--det): {report['vprot-mosaic']}", flush=True)

    # 8. vprot-atlasfold (mlm_prob=0.0, fixed seed)
    seq_6mrr = "GSQVQLQESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKG"
    with ServeSession([
        str(build_dir / "vprot-atlasfold"), "serve",
        "--lm", str(weights_dir / "atlasfold/atlaslm_3b.cudw"),
        "--weights", str(weights_dir / "atlasfold/atlasfold_monomer.cudw"),
        "--mode", "monomer",
        "--fast",
    ]) as s:
        req = {
            "op": "fold",
            "sequence": seq_6mrr,
            "num_recycles": 1,
            "num_steps": 10,
            "num_samples": 1,
            "mlm_prob": 0.0,
            "seed": 42,
        }
        f1 = s.rpc(req)
        f2 = s.rpc(req)
        ca1 = parse_ca_from_cif_text(f1["best_cif"])
        ca2 = parse_ca_from_cif_text(f2["best_cif"])
        rmsd_rep = raw_rmsd(ca1, ca2)
        plddt_diff = abs(float(f1["avg_plddt"]) - float(f2["avg_plddt"]))
        assert rmsd_rep == 0.0 and plddt_diff == 0.0, f"atlasfold nondet: rmsd={rmsd_rep}, plddt={plddt_diff}"
        report["vprot-atlasfold"] = {"rep_rmsd": rmsd_rep, "plddt_diff": plddt_diff, "pass": True}
    print(f"  [PASS det] vprot-atlasfold (mlm_prob=0): {report['vprot-atlasfold']}", flush=True)

    return report


# ============================================================================
# Part 2: Stochastic Generative Engines (8 Engines, N=8 Seeds Each)
# ============================================================================

def verify_sequence_stochastic(
    name: str,
    exact_cmd: list[str],
    fast_cmd: list[str],
    make_req,
    extract_fn,
    seeds: list[int],
) -> dict[str, Any]:
    """Verify (a) same-seed reproducibility, (b) cross-seed independence, (c) KS/MWU exact-vs-fast."""
    exact_seqs: list[str] = []
    exact_scores: list[float] = []
    exact_ent: list[float] = []
    with ServeSession(exact_cmd) as s:
        s42_a, sc42_a = extract_fn(s.rpc(make_req(42)))
        s42_b, sc42_b = extract_fn(s.rpc(make_req(42)))
        assert s42_a == s42_b and abs(sc42_a - sc42_b) < 1e-6, f"{name} same-seed mismatch: {s42_a} vs {s42_b}"
        for sd in seeds:
            seq, sc = extract_fn(s.rpc(make_req(sd)))
            exact_seqs.append(seq)
            exact_scores.append(sc)
            exact_ent.append(seq_shannon_entropy(seq))

    fast_seqs: list[str] = []
    fast_scores: list[float] = []
    fast_ent: list[float] = []
    with ServeSession(fast_cmd) as s:
        f42_a, fc42_a = extract_fn(s.rpc(make_req(42)))
        f42_b, fc42_b = extract_fn(s.rpc(make_req(42)))
        assert f42_a == f42_b and abs(fc42_a - fc42_b) < 1e-6, f"{name} fast same-seed mismatch"
        for sd in seeds:
            seq, sc = extract_fn(s.rpc(make_req(sd)))
            fast_seqs.append(seq)
            fast_scores.append(sc)
            fast_ent.append(seq_shannon_entropy(seq))

    pw_hamm = [
        hamming_fraction(exact_seqs[i], exact_seqs[j])
        for i in range(len(seeds))
        for j in range(i + 1, len(seeds))
    ]
    min_hamm = float(min(pw_hamm))
    mean_hamm = float(np.mean(pw_hamm))
    n_unique = len(set(exact_seqs))
    ac1 = lag1_autocorr(exact_scores)
    assert n_unique == len(seeds) and min_hamm > 0.0, f"{name}: RNG collapse ({n_unique}/{len(seeds)} unique)"
    assert abs(ac1) < 0.88, f"{name}: suspicious lag-1 autocorr {ac1:.3f}"

    par_score = two_sample_parity(f"{name}.score", exact_scores, fast_scores)
    par_ent = two_sample_parity(f"{name}.entropy", exact_ent, fast_ent)

    res = {
        "same_seed_exact": True,
        "same_seed_fast": True,
        "unique_seeds": f"{n_unique}/{len(seeds)}",
        "pairwise_hamming_min": round(min_hamm, 4),
        "pairwise_hamming_mean": round(mean_hamm, 4),
        "lag1_autocorr": round(ac1, 4),
        "parity_score": par_score,
        "parity_entropy": par_ent,
        "pass": True,
    }
    print(f"  [PASS stoch-seq] {name}: unique={res['unique_seeds']} mean_hamm={res['pairwise_hamming_mean']} "
          f"ac1={res['lag1_autocorr']} score_ks_p={par_score['ks_p']} ent_ks_p={par_ent['ks_p']}", flush=True)
    return res


def verify_structure_stochastic(
    name: str,
    exact_cmd: list[str],
    fast_cmd: list[str],
    make_req,
    extract_ca_fn,
    seeds: list[int],
) -> dict[str, Any]:
    """Verify (a) same-seed reproducibility, (b) cross-seed independence, (c) KS/MWU exact-vs-fast."""
    exact_cas: list[np.ndarray] = []
    exact_obs: dict[str, list[float]] = {"ca_ca_mean": [], "rg": [], "clashes": []}
    with ServeSession(exact_cmd) as s:
        ca42_a = extract_ca_fn(s.rpc(make_req(42, "ex_42a")))
        ca42_b = extract_ca_fn(s.rpc(make_req(42, "ex_42b")))
        rep_rmsd_ex = raw_rmsd(ca42_a, ca42_b)
        assert rep_rmsd_ex < 1e-5, f"{name} exact same-seed RMSD={rep_rmsd_ex}"
        for sd in seeds:
            ca = extract_ca_fn(s.rpc(make_req(sd, f"ex_{sd}")))
            exact_cas.append(ca)
            obs = struct_observables(ca)
            for k in exact_obs:
                exact_obs[k].append(obs[k])

    fast_obs: dict[str, list[float]] = {"ca_ca_mean": [], "rg": [], "clashes": []}
    with ServeSession(fast_cmd) as s:
        ca42_a = extract_ca_fn(s.rpc(make_req(42, "fa_42a")))
        ca42_b = extract_ca_fn(s.rpc(make_req(42, "fa_42b")))
        rep_rmsd_fa = raw_rmsd(ca42_a, ca42_b)
        assert rep_rmsd_fa < 1e-5, f"{name} fast same-seed RMSD={rep_rmsd_fa}"
        for sd in seeds:
            ca = extract_ca_fn(s.rpc(make_req(sd, f"fa_{sd}")))
            obs = struct_observables(ca)
            for k in fast_obs:
                fast_obs[k].append(obs[k])

    pw_rmsd = [
        kabsch_rmsd(exact_cas[i], exact_cas[j])
        for i in range(len(seeds))
        for j in range(i + 1, len(seeds))
    ]
    min_rmsd = float(min(pw_rmsd))
    mean_rmsd = float(np.mean(pw_rmsd))
    ac1 = lag1_autocorr(exact_obs["rg"])
    assert min_rmsd > 0.1, f"{name}: RNG collapse/aliasing detected (min pairwise Kabsch RMSD={min_rmsd:.4f} A)"
    assert abs(ac1) < 0.88, f"{name}: suspicious lag-1 autocorr on Rg: {ac1:.3f}"

    parity = {k: two_sample_parity(f"{name}.{k}", exact_obs[k], fast_obs[k]) for k in exact_obs}

    res = {
        "same_seed_rmsd_exact": rep_rmsd_ex,
        "same_seed_rmsd_fast": rep_rmsd_fa,
        "pairwise_rmsd_min_A": round(min_rmsd, 4),
        "pairwise_rmsd_mean_A": round(mean_rmsd, 4),
        "rg_lag1_autocorr": round(ac1, 4),
        "parity": parity,
        "pass": True,
    }
    print(f"  [PASS stoch-str] {name}: rep={rep_rmsd_ex:.1e}/{rep_rmsd_fa:.1e} "
          f"pw_rmsd={res['pairwise_rmsd_min_A']:.2f}..{res['pairwise_rmsd_mean_A']:.2f} A "
          f"rg_ks_p={parity['rg']['ks_p']} ca_ks_p={parity['ca_ca_mean']['ks_p']} "
          f"clashes_ex/fa={parity['clashes']['mean_exact']}/{parity['clashes']['mean_fast']}", flush=True)
    return res


def test_stochastic_engines(
    build_dir: Path,
    weights_dir: Path,
    tmp_dir: Path,
    n_seeds: int = 8,
) -> dict[str, Any]:
    print(f"\n================ [PART 2] STOCHASTIC STATISTICAL PARITY (8 ENGINES, N={n_seeds} SEEDS) ================", flush=True)
    seeds = [101 + i for i in range(n_seeds)]
    report: dict[str, Any] = {}

    helix30_pdb = tmp_dir / "helix30_stoch.pdb"
    helix30_pdb.write_text(make_helix_pdb("AEAAAKEAAAKEAAAKEAAAKEAAAKEAAA", chain="A"))
    target20_pdb = tmp_dir / "target20_stoch.pdb"
    target20_pdb.write_text(make_helix_pdb("MKTLLLTLVVVTIVCLDLGY", chain="A"))

    # 1. vprot-progen2 (T=0.9)
    report["vprot-progen2"] = verify_sequence_stochastic(
        "vprot-progen2",
        [str(build_dir / "vprot-progen2"), "serve", "--weights", str(weights_dir / "plm/progen2_small.cudw"), "--exact"],
        [str(build_dir / "vprot-progen2"), "serve", "--weights", str(weights_dir / "plm/progen2_small.cudw"), "--fast"],
        lambda sd: {"op": "generate", "prompt": "1MKT", "max_new_tokens": 32, "num_samples": 1, "temperature": 0.9, "top_p": 0.95, "seed": sd},
        lambda r: (r["samples"][0]["raw_text"], float(r["samples"][0]["perplexity"])),
        seeds,
    )

    # 2. vprot-esm-if1 (T=0.5)
    report["vprot-esm-if1"] = verify_sequence_stochastic(
        "vprot-esm-if1",
        [str(build_dir / "vprot-esm-if1"), "serve", "--weights", str(weights_dir / "invfold/esm_if1.cudw"), "--exact"],
        [str(build_dir / "vprot-esm-if1"), "serve", "--weights", str(weights_dir / "invfold/esm_if1.cudw"), "--fast"],
        lambda sd: {"op": "design", "pdb_path": str(helix30_pdb), "chain": "A", "num_seqs": 1, "temp": 0.5, "seed": sd},
        lambda r: (r["sequences"][0]["seq"], float(r["sequences"][0]["score"])),
        seeds,
    )

    # 3. vprot-caliby (DLMC T=0.2)
    report["vprot-caliby"] = verify_sequence_stochastic(
        "vprot-caliby",
        [str(build_dir / "vprot-caliby"), "serve", "--weights", str(weights_dir / "invfold/caliby.cudw"), "--exact"],
        [str(build_dir / "vprot-caliby"), "serve", "--weights", str(weights_dir / "invfold/caliby.cudw"), "--fast"],
        lambda sd: {"op": "design", "pdb_path": str(helix30_pdb), "chain": "A", "num_seqs": 1, "temp": 0.2, "sweeps": 80, "seed": sd},
        lambda r: (r["sequences"][0]["seq"], float(r["sequences"][0]["energy"])),
        seeds,
    )

    # 4. vprot-rfdiff1 (steps=15 -> unscaled beta_T = 0.9333 < 1.0)
    report["vprot-rfdiff1"] = verify_structure_stochastic(
        "vprot-rfdiff1",
        [str(build_dir / "vprot-rfdiff1"), "serve", "--weights", str(weights_dir / "rfdiff1/base_ckpt.cudw"), "--exact"],
        [str(build_dir / "vprot-rfdiff1"), "serve", "--weights", str(weights_dir / "rfdiff1/base_ckpt.cudw"), "--fast"],
        lambda sd, _tag: {"op": "design", "contig": "32-32", "steps": 15, "num_designs": 1, "seed": sd, "return_pdb": True},
        lambda r: parse_ca_from_pdb_text(r["designs"][0]["pdb"]),
        seeds,
    )

    # 5. vprot-pxdesign
    px_dir = tmp_dir / "pxdesign_out"
    report["vprot-pxdesign"] = verify_structure_stochastic(
        "vprot-pxdesign",
        [str(build_dir / "vprot-pxdesign"), "serve", "--weights", str(weights_dir / "pxdesign/pxdesign_v0.1.0.cudw"), "--exact"],
        [str(build_dir / "vprot-pxdesign"), "serve", "--weights", str(weights_dir / "pxdesign/pxdesign_v0.1.0.cudw"), "--fast"],
        lambda sd, tag: {
            "op": "design",
            "target_pdb": str(target20_pdb),
            "binder_length": 24,
            "steps": 12,
            "num_designs": 1,
            "seed": sd,
            "out_dir": str(px_dir / tag),
        },
        lambda r: parse_ca_from_pdb_text(Path(r["pdb_paths"][0]).read_text()),
        seeds,
    )

    # 6. vprot-genie3 (eta=1.0 stochastic DDIM)
    report["vprot-genie3"] = verify_structure_stochastic(
        "vprot-genie3",
        [str(build_dir / "vprot-genie3"), "serve", "--weights", str(weights_dir / "genie3/genie3_v1.cudw"), "--exact"],
        [str(build_dir / "vprot-genie3"), "serve", "--weights", str(weights_dir / "genie3/genie3_v1.cudw"), "--fast"],
        lambda sd, _tag: {"op": "design", "mode": "uncond", "length": 36, "steps": 15, "eta": 1.0, "n_designs": 1, "seed": sd},
        lambda r: parse_ca_from_pdb_text(r["pdbs"][0]),
        seeds,
    )

    # 7. vprot-complexa (SDE)
    cx_dir = tmp_dir / "complexa_out"
    report["vprot-complexa"] = verify_structure_stochastic(
        "vprot-complexa",
        [
            str(build_dir / "vprot-complexa"), "serve",
            "--weights", str(weights_dir / "complexa/complexa_binder.cudw"),
            "--ae", str(weights_dir / "complexa/complexa_ae.cudw"),
            "--exact",
        ],
        [
            str(build_dir / "vprot-complexa"), "serve",
            "--weights", str(weights_dir / "complexa/complexa_binder.cudw"),
            "--ae", str(weights_dir / "complexa/complexa_ae.cudw"),
            "--fast",
        ],
        lambda sd, tag: {
            "op": "design",
            "target_pdb": str(target20_pdb),
            "binder_length": 24,
            "steps": 15,
            "sampling_mode": "sc",
            "n_designs": 1,
            "seed": sd,
            "out_dir": str(cx_dir / tag),
        },
        lambda r: parse_ca_from_pdb_text(Path(r["pdbs"][0]).read_text(), chain="A"),
        seeds,
    )

    # 8. vprot-rfd3 (EDM)
    report["vprot-rfd3"] = verify_structure_stochastic(
        "vprot-rfd3",
        [str(build_dir / "vprot-rfd3"), "serve", "--weights", str(weights_dir / "rfd3/rfd3_latest.cudw"), "--exact"],
        [str(build_dir / "vprot-rfd3"), "serve", "--weights", str(weights_dir / "rfd3/rfd3_latest.cudw"), "--fast"],
        lambda sd, _tag: {"op": "design", "contig": "32", "steps": 15, "n_designs": 1, "seed": sd},
        lambda r: parse_ca_from_pdb_text(r["pdbs"][0]),
        seeds,
    )

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Statistical parity & reproducibility suite for all 13 vProt v0.3 ROCm/HIP engines.")
    ap.add_argument("--only", choices=["all", "det", "stoch"], default="all")
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    ap.add_argument("--skip-af2ig", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    arch_info = detect_rocm_arch()
    print(f"AMD ROCm GPU: {arch_info['marketing_name']} ({arch_info['gcn_arch']}, --fast={arch_info['fast_dtype']})", flush=True)
    print(f"build_dir={args.build_dir} weights_dir={args.weights_dir}", flush=True)

    summary: dict[str, Any] = {"gpu": arch_info}
    tmp_root = REPO_ROOT / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rocm_v03_stat_", dir=str(tmp_root)) as td:
        tmp_dir = Path(td)
        if args.only in ("all", "det"):
            summary["deterministic"] = test_deterministic_engines(
                args.build_dir, args.weights_dir, tmp_dir, skip_af2ig=args.skip_af2ig
            )
        if args.only in ("all", "stoch"):
            summary["stochastic"] = test_stochastic_engines(
                args.build_dir, args.weights_dir, tmp_dir, n_seeds=args.n_seeds
            )

    summary["elapsed_s"] = round(time.monotonic() - t0, 2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n================ ALL v0.3 ROCm STATISTICAL PARITY CHECKS PASSED ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
