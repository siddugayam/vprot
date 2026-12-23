"""Exact AF2 Initial Guess confidence metrics, Kabsch RMSDs, and PDB formatting.

Matches `nrbennet/dl_binder_design/af2_initial_guess/{predict.py,af2_util.py}` and
`alphafold/common/confidence.py` in pure NumPy.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from vprot.design.af2ig.featurizer import ATOM_TYPES, RESTYPE_1TO3, RESTYPES


PAE_BREAKS = np.linspace(0.0, 31.0, 63, dtype=np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def compute_plddt(logits: np.ndarray) -> np.ndarray:
    """Compute per-residue pLDDT in [0, 100] matching alphafold.common.confidence.compute_plddt."""
    num_bins = logits.shape[-1]
    bin_width = 1.0 / num_bins
    bin_centers = np.arange(0.5 * bin_width, 1.0, bin_width, dtype=np.float32)
    probs = _softmax(logits.astype(np.float32), axis=-1)
    return (np.sum(probs * bin_centers, axis=-1) * 100.0).astype(np.float32)


def compute_predicted_aligned_error(
    logits: np.ndarray,
    breaks: np.ndarray = PAE_BREAKS,
) -> np.ndarray:
    """Compute expected PAE matrix [L, L] in Angstroms matching confidence.compute_predicted_aligned_error."""
    step = float(breaks[1] - breaks[0])
    bin_centers = (breaks + step / 2.0).astype(np.float32)
    bin_centers = np.concatenate([bin_centers, np.array([bin_centers[-1] + step], dtype=np.float32)])
    probs = _softmax(logits.astype(np.float32), axis=-1)
    return np.sum(probs * bin_centers[None, None, :], axis=-1).astype(np.float32)


def subset_rmsd(
    xyz1: np.ndarray,
    align1: np.ndarray,
    calc1: np.ndarray,
    xyz2: np.ndarray,
    align2: np.ndarray,
    calc2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Exact port of dl_binder_design/af2_initial_guess/af2_util.py:subset_rmsd."""
    a1 = np.asarray(align1, dtype=bool)
    c1 = np.asarray(calc1, dtype=bool)
    a2 = np.asarray(align2, dtype=bool)
    c2 = np.asarray(calc2, dtype=bool)
    if int(np.sum(a1)) == 0 or int(np.sum(c1)) == 0:
        return float("nan")
    p1 = xyz1.astype(np.float64) - xyz1[a1].astype(np.float64).mean(axis=0)
    p2 = xyz2.astype(np.float64) - xyz2[a2].astype(np.float64).mean(axis=0)
    cov = p2[a2].T @ p1[a1]
    V, _, W = np.linalg.svd(cov)
    d = np.ones((3, 3), dtype=np.float64)
    d[:, -1] = np.sign(np.linalg.det(V) * np.linalg.det(W))
    U = (d * V) @ W
    p2_rot = p2 @ U
    diff = p2_rot[c2] - p1[c1]
    return float(np.sqrt(np.sum(diff * diff) / (float(diff.shape[0]) + eps)))


def compute_af2ig_scores(
    init_pos37: np.ndarray,
    pred_pos37: np.ndarray,
    plddt_logits: np.ndarray,
    pae_logits: np.ndarray,
    *,
    binder_len: int,
    monomer: bool,
) -> dict[str, Any]:
    """Compute exact AF2 Initial Guess interface & structural metrics."""
    plddt = compute_plddt(plddt_logits)
    pae = compute_predicted_aligned_error(pae_logits)
    L = int(plddt.shape[0])

    plddt_total = float(np.mean(plddt))
    if monomer or binder_len <= 0 or binder_len >= L:
        plddt_binder = plddt_total
        plddt_target = float("nan")
        pae_binder = float(np.mean(pae))
        pae_target = float("nan")
        pae_interaction = float("nan")
        all_mask = np.ones((L,), dtype=bool)
        binder_aligned_rmsd = subset_rmsd(
            init_pos37[:, 1, :], all_mask, all_mask, pred_pos37[:, 1, :], all_mask, all_mask
        )
        target_aligned_rmsd = float("nan")
    else:
        plddt_binder = float(np.mean(plddt[:binder_len]))
        plddt_target = float(np.mean(plddt[binder_len:]))
        pae_i1 = float(np.mean(pae[:binder_len, binder_len:]))
        pae_i2 = float(np.mean(pae[binder_len:, :binder_len]))
        pae_interaction = 0.5 * (pae_i1 + pae_i2)
        pae_binder = float(np.mean(pae[:binder_len, :binder_len]))
        pae_target = float(np.mean(pae[binder_len:, binder_len:]))

        tmask = np.zeros((L,), dtype=bool)
        tmask[binder_len:] = True
        bmask = ~tmask
        init_ca = init_pos37[:, 1, :]
        pred_ca = pred_pos37[:, 1, :]
        binder_aligned_rmsd = subset_rmsd(init_ca, bmask, bmask, pred_ca, bmask, bmask)
        target_aligned_rmsd = subset_rmsd(init_ca, tmask, bmask, pred_ca, tmask, bmask)

    return {
        "plddt_total": plddt_total,
        "plddt_binder": plddt_binder,
        "plddt_target": plddt_target,
        "pae_binder": pae_binder,
        "pae_target": pae_target,
        "pae_interaction": pae_interaction,
        "binder_aligned_rmsd": binder_aligned_rmsd,
        "target_aligned_rmsd": target_aligned_rmsd,
        "plddt_array": plddt,
        "pae_matrix": pae,
    }


def sanitize_json_float(v: float) -> float | None:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return None


def format_af2ig_pdb(
    aatype: np.ndarray,
    atom37_pos: np.ndarray,
    atom37_mask: np.ndarray,
    plddt: np.ndarray,
    *,
    binder_len: int,
    monomer: bool,
) -> str:
    """Format predicted atom37 coordinates as PDB with per-residue pLDDT in B-factors."""
    L = int(aatype.shape[0])
    lines: list[str] = []
    serial = 1
    for i in range(L):
        if not monomer and binder_len > 0 and i == binder_len:
            lines.append("TER\n")
        chain = "A" if (monomer or binder_len <= 0 or i < binder_len) else "B"
        resnum = (i + 1) if (monomer or binder_len <= 0 or i < binder_len) else (i - binder_len + 1)
        aa = int(aatype[i])
        aa3 = RESTYPE_1TO3[RESTYPES[aa]] if 0 <= aa < 20 else "UNK"
        bf = float(plddt[i])
        for a in range(37):
            if atom37_mask[i, a] <= 0.5:
                continue
            aname = ATOM_TYPES[a]
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
            x, y, z = atom37_pos[i, a]
            lines.append(
                f"ATOM  {serial:5d} {aname_fmt} {aa3:>3s} {chain}{resnum:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{bf:6.2f}           {aname[0]}\n"
            )
            serial += 1
    lines.append("TER\n")
    lines.append("END\n")
    return "".join(lines)
