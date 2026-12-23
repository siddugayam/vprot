"""Pure-NumPy featurizer for AF2 Initial Guess (Bennett et al. dl_binder_design).

Zero PyRosetta and zero TensorFlow dependencies; reproduces upstream
`nrbennet/dl_binder_design/af2_initial_guess` feature tensors bit-for-bit:
  - PDB parsing into atom37 positions & masks + chain/binder segmentation
  - Amide C-N distance chain-break detection (+200 residue_index jumps)
  - Target-only template features (positions, masks, aatype, 57-dim monomer torsions)
  - Single-sequence MSA features (`msa_feat [1, L, 49]`, `target_feat [L, 21]`)
  - Initial guess coordinate tensor (`initial_guess [L, 37, 3]`)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


RESTYPES = [
    "A", "R", "N", "D", "C", "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V",
]
RESTYPE_ORDER = {aa: i for i, aa in enumerate(RESTYPES)}
RESTYPE_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "MSE": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y",
    "VAL": "V",
}
RESTYPE_1TO3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    "X": "UNK",
}

ATOM_TYPES = [
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG",
    "CD", "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1",
    "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2",
    "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
]
ATOM_ORDER = {a: i for i, a in enumerate(ATOM_TYPES)}
ATOM_TYPE_NUM = 37

# Chi angle atom definitions matching AlphaFold residue_constants.py
CHI_ANGLES_ATOMS: dict[str, list[list[str]]] = {
    "ALA": [],
    "ARG": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"], ["CB", "CG", "CD", "NE"], ["CG", "CD", "NE", "CZ"]],
    "ASN": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "OD1"]],
    "ASP": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "OD1"]],
    "CYS": [["N", "CA", "CB", "SG"]],
    "GLN": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"], ["CB", "CG", "CD", "OE1"]],
    "GLU": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"], ["CB", "CG", "CD", "OE1"]],
    "GLY": [],
    "HIS": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "ND1"]],
    "ILE": [["N", "CA", "CB", "CG1"], ["CA", "CB", "CG1", "CD1"]],
    "LEU": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "LYS": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"], ["CB", "CG", "CD", "CE"], ["CG", "CD", "CE", "NZ"]],
    "MET": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "SD"], ["CB", "CG", "SD", "CE"]],
    "PHE": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "PRO": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"]],
    "SER": [["N", "CA", "CB", "OG"]],
    "THR": [["N", "CA", "CB", "OG1"]],
    "TRP": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "TYR": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "VAL": [["N", "CA", "CB", "CG1"]],
}

CHI_ANGLES_MASK = np.array(
    [
        [0.0, 0.0, 0.0, 0.0],  # ALA
        [1.0, 1.0, 1.0, 1.0],  # ARG
        [1.0, 1.0, 0.0, 0.0],  # ASN
        [1.0, 1.0, 0.0, 0.0],  # ASP
        [1.0, 0.0, 0.0, 0.0],  # CYS
        [1.0, 1.0, 1.0, 0.0],  # GLN
        [1.0, 1.0, 1.0, 0.0],  # GLU
        [0.0, 0.0, 0.0, 0.0],  # GLY
        [1.0, 1.0, 0.0, 0.0],  # HIS
        [1.0, 1.0, 0.0, 0.0],  # ILE
        [1.0, 1.0, 0.0, 0.0],  # LEU
        [1.0, 1.0, 1.0, 1.0],  # LYS
        [1.0, 1.0, 1.0, 0.0],  # MET
        [1.0, 1.0, 0.0, 0.0],  # PHE
        [1.0, 1.0, 0.0, 0.0],  # PRO
        [1.0, 0.0, 0.0, 0.0],  # SER
        [1.0, 0.0, 0.0, 0.0],  # THR
        [1.0, 1.0, 0.0, 0.0],  # TRP
        [1.0, 1.0, 0.0, 0.0],  # TYR
        [1.0, 0.0, 0.0, 0.0],  # VAL
        [0.0, 0.0, 0.0, 0.0],  # UNK
    ],
    dtype=np.float32,
)

CHI_PI_PERIODIC = np.array(
    [
        [0.0, 0.0, 0.0, 0.0],  # ALA
        [0.0, 0.0, 0.0, 0.0],  # ARG
        [0.0, 0.0, 0.0, 0.0],  # ASN
        [0.0, 1.0, 0.0, 0.0],  # ASP
        [0.0, 0.0, 0.0, 0.0],  # CYS
        [0.0, 0.0, 0.0, 0.0],  # GLN
        [0.0, 0.0, 1.0, 0.0],  # GLU
        [0.0, 0.0, 0.0, 0.0],  # GLY
        [0.0, 0.0, 0.0, 0.0],  # HIS
        [0.0, 0.0, 0.0, 0.0],  # ILE
        [0.0, 0.0, 0.0, 0.0],  # LEU
        [0.0, 0.0, 0.0, 0.0],  # LYS
        [0.0, 0.0, 0.0, 0.0],  # MET
        [0.0, 1.0, 0.0, 0.0],  # PHE
        [0.0, 0.0, 0.0, 0.0],  # PRO
        [0.0, 0.0, 0.0, 0.0],  # SER
        [0.0, 0.0, 0.0, 0.0],  # THR
        [0.0, 0.0, 0.0, 0.0],  # TRP
        [0.0, 1.0, 0.0, 0.0],  # TYR
        [0.0, 0.0, 0.0, 0.0],  # VAL
        [0.0, 0.0, 0.0, 0.0],  # UNK
    ],
    dtype=np.float32,
)


def _build_chi_atom_indices() -> np.ndarray:
    idx = np.zeros((21, 4, 4), dtype=np.int32)
    for r, aa1 in enumerate(RESTYPES):
        aa3 = RESTYPE_1TO3[aa1]
        chis = CHI_ANGLES_ATOMS[aa3]
        for c, atoms in enumerate(chis):
            for a, aname in enumerate(atoms):
                idx[r, c, a] = ATOM_ORDER[aname]
    return idx


_CHI_ATOM_INDICES = _build_chi_atom_indices()


@dataclass
class ParsedComplex:
    sequence: str
    aatype: np.ndarray            # [L] int32 (0..20)
    atom37_pos: np.ndarray        # [L, 37, 3] float32
    atom37_mask: np.ndarray       # [L, 37] float32
    chain_ids: list[str]          # [L]
    resnums: list[int]            # [L]
    chain_order: list[str]        # unique chains in input order
    binder_len: int               # length of binder chain (-1 if monomer)
    monomer: bool


def parse_pdb_complex(
    pdb_lines: Iterable[str],
    *,
    binder_chain: str | None = None,
    target_chain: str | None = None,
    binder_len: int | None = None,
    force_monomer: bool = False,
) -> ParsedComplex:
    """Parse a PDB (1 or 2 chains) into AF2 atom37 coordinates ordered [binder, target]."""
    residues_order: list[tuple[str, int, str]] = []
    res_map: dict[tuple[str, int, str], dict] = {}

    for line in pdb_lines:
        if line.startswith("ENDMDL"):
            break
        if len(line) < 54 or not line.startswith("ATOM"):
            continue
        alt = line[16]
        if alt not in (" ", "A", "1"):
            continue
        aname = line[12:16].strip()
        resname = line[17:20].strip()
        ch = line[21]
        try:
            resno = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        icode = line[26]
        key = (ch, resno, icode)
        entry = res_map.get(key)
        if entry is None:
            entry = {
                "chain": ch,
                "resno": resno,
                "resname": resname,
                "pos": np.zeros((ATOM_TYPE_NUM, 3), dtype=np.float32),
                "mask": np.zeros((ATOM_TYPE_NUM,), dtype=np.float32),
            }
            res_map[key] = entry
            residues_order.append(key)

        if aname in ATOM_ORDER:
            aidx = ATOM_ORDER[aname]
            entry["pos"][aidx] = (x, y, z)
            entry["mask"][aidx] = 1.0
        elif aname.upper() == "SE" and resname == "MSE":
            aidx = ATOM_ORDER["SD"]
            entry["pos"][aidx] = (x, y, z)
            entry["mask"][aidx] = 1.0

    # Keep only residues that have a CA atom (matching af2_util.py:134)
    ca_idx = ATOM_ORDER["CA"]
    entries = [res_map[k] for k in residues_order if res_map[k]["mask"][ca_idx] > 0.5]
    if not entries:
        raise ValueError("PDB contains no residues with CA atoms")

    seen_chains: list[str] = []
    for e in entries:
        if e["chain"] not in seen_chains:
            seen_chains.append(e["chain"])

    # Optionally reorder chains so binder comes first, target second
    if binder_chain is not None or target_chain is not None:
        if force_monomer:
            keep = binder_chain or seen_chains[0]
            entries = [e for e in entries if e["chain"] == keep]
            seen_chains = [keep]
        else:
            bch = binder_chain
            tch = target_chain
            if bch is None and tch is not None:
                others = [c for c in seen_chains if c != tch]
                bch = others[0] if others else None
            if tch is None and bch is not None:
                others = [c for c in seen_chains if c != bch]
                tch = others[0] if others else None
            ordered: list[dict] = []
            if bch is not None:
                ordered.extend(e for e in entries if e["chain"] == bch)
            if tch is not None and tch != bch:
                ordered.extend(e for e in entries if e["chain"] == tch)
            if ordered:
                entries = ordered
                seen_chains = []
                for e in entries:
                    if e["chain"] not in seen_chains:
                        seen_chains.append(e["chain"])

    if force_monomer or (len(seen_chains) == 1 and binder_len is None):
        if len(seen_chains) > 1 and force_monomer:
            first_ch = seen_chains[0]
            entries = [e for e in entries if e["chain"] == first_ch]
            seen_chains = [first_ch]
        monomer = True
        blen = -1
    else:
        monomer = False
        if binder_len is not None:
            blen = int(binder_len)
        else:
            first_ch = seen_chains[0]
            blen = sum(1 for e in entries if e["chain"] == first_ch)
            if blen <= 0 or blen >= len(entries):
                monomer = True
                blen = -1

    L = len(entries)
    pos = np.zeros((L, ATOM_TYPE_NUM, 3), dtype=np.float32)
    mask = np.zeros((L, ATOM_TYPE_NUM), dtype=np.float32)
    seq_chars: list[str] = []
    aatype = np.zeros((L,), dtype=np.int32)
    chain_ids: list[str] = []
    resnums: list[int] = []
    for i, e in enumerate(entries):
        pos[i] = e["pos"]
        mask[i] = e["mask"]
        aa1 = RESTYPE_3TO1.get(e["resname"], "X")
        seq_chars.append(aa1)
        aatype[i] = RESTYPE_ORDER.get(aa1, 20)
        chain_ids.append(e["chain"])
        resnums.append(e["resno"])

    return ParsedComplex(
        sequence="".join(seq_chars),
        aatype=aatype,
        atom37_pos=pos,
        atom37_mask=mask,
        chain_ids=chain_ids,
        resnums=resnums,
        chain_order=seen_chains,
        binder_len=blen,
        monomer=monomer,
    )


def parse_pdb_file(path: str | Path, **kwargs) -> ParsedComplex:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return parse_pdb_complex(fh, **kwargs)


def check_residue_distances(
    all_positions: np.ndarray,
    all_positions_mask: np.ndarray,
    max_amide_distance: float = 3.0,
) -> list[int]:
    """Exact port of dl_binder_design/af2_initial_guess/af2_util.py:check_residue_distances."""
    breaks: list[int] = []
    c_pos = ATOM_ORDER["C"]
    n_pos = ATOM_ORDER["N"]
    prev_unmasked = False
    prev_c = None
    for i in range(all_positions.shape[0]):
        this_unmasked = bool(all_positions_mask[i, c_pos] > 0.5) and bool(all_positions_mask[i, n_pos] > 0.5)
        if this_unmasked:
            this_n = all_positions[i, n_pos]
            if prev_unmasked and prev_c is not None:
                dist = float(np.linalg.norm(this_n - prev_c))
                if dist > max_amide_distance:
                    breaks.append(i)
            prev_c = all_positions[i, c_pos]
        prev_unmasked = this_unmasked
    return breaks


def insert_truncations(residue_index: np.ndarray, breaks: list[int]) -> np.ndarray:
    """Exact port of af2_util.py:insert_truncations (+200 jump at each break)."""
    ri = np.array(residue_index, dtype=np.int32, copy=True)
    for b in breaks:
        ri[b:] += 200
    return ri


def atom37_to_torsion_angles_np(
    aatype: np.ndarray,          # [T, L] int32
    all_atom_pos: np.ndarray,    # [T, L, 37, 3] float32
    all_atom_mask: np.ndarray,   # [T, L, 37] float32
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy exact port of alphafold/model/all_atom.py:atom37_to_torsion_angles.

    Returns:
      torsion_sin_cos: [T, L, 7, 2] float32
      alt_torsion_sin_cos: [T, L, 7, 2] float32
      torsion_mask: [T, L, 7] float32
    """
    aa = np.minimum(np.maximum(aatype.astype(np.int32), 0), 20)
    B, L = aa.shape

    pad_pos = np.zeros((B, 1, 37, 3), dtype=np.float32)
    prev_pos = np.concatenate([pad_pos, all_atom_pos[:, :-1, :, :]], axis=1)
    pad_mask = np.zeros((B, 1, 37), dtype=np.float32)
    prev_mask = np.concatenate([pad_mask, all_atom_mask[:, :-1, :]], axis=1)

    pre_omega_pos = np.concatenate([prev_pos[:, :, 1:3, :], all_atom_pos[:, :, 0:2, :]], axis=-2)
    phi_pos = np.concatenate([prev_pos[:, :, 2:3, :], all_atom_pos[:, :, 0:3, :]], axis=-2)
    psi_pos = np.concatenate([all_atom_pos[:, :, 0:3, :], all_atom_pos[:, :, 4:5, :]], axis=-2)

    pre_omega_mask = np.prod(prev_mask[:, :, 1:3], axis=-1) * np.prod(all_atom_mask[:, :, 0:2], axis=-1)
    phi_mask = prev_mask[:, :, 2] * np.prod(all_atom_mask[:, :, 0:3], axis=-1)
    psi_mask = np.prod(all_atom_mask[:, :, 0:3], axis=-1) * all_atom_mask[:, :, 4]

    # Gather chi atom positions & masks: [B, L, 4, 4]
    atom_indices = _CHI_ATOM_INDICES[aa]  # [B, L, 4, 4]
    b_idx = np.arange(B)[:, None, None, None]
    l_idx = np.arange(L)[None, :, None, None]
    chis_pos = all_atom_pos[b_idx, l_idx, atom_indices, :]  # [B, L, 4, 4, 3]
    chis_atom_mask = np.prod(all_atom_mask[b_idx, l_idx, atom_indices], axis=-1)
    chis_mask = CHI_ANGLES_MASK[aa] * chis_atom_mask.astype(np.float32)

    # [B, L, 7, 4, 3]
    tors_pos = np.concatenate(
        [pre_omega_pos[:, :, None], phi_pos[:, :, None], psi_pos[:, :, None], chis_pos],
        axis=2,
    )
    tors_mask = np.concatenate(
        [pre_omega_mask[:, :, None], phi_mask[:, :, None], psi_mask[:, :, None], chis_mask],
        axis=2,
    ).astype(np.float32)

    # Build rigids_from_3_points(point_on_neg_x=p1, origin=p2, point_on_xy=p0)
    # Matching alphafold/model/r3.py:rigids_from_3_points -> rots_from_two_vecs(e0_unnorm=origin-neg_x, e1_unnorm=xy-origin)
    p0 = tors_pos[..., 0, :]  # [B, L, 7, 3]
    p1 = tors_pos[..., 1, :]
    p2 = tors_pos[..., 2, :]
    p3 = tors_pos[..., 3, :]

    e0 = p2 - p1
    e0_norm = np.sqrt(np.sum(e0 * e0, axis=-1, keepdims=True) + 1e-8)
    e0 = e0 / e0_norm

    e1_un = p0 - p2
    c = np.sum(e0 * e1_un, axis=-1, keepdims=True)
    e1 = e1_un - c * e0
    e1_norm = np.sqrt(np.sum(e1 * e1, axis=-1, keepdims=True) + 1e-8)
    e1 = e1 / e1_norm

    e2 = np.cross(e0, e1)

    # Invert rigid: rel = R^T @ (p3 - p2)
    rel = p3 - p2
    rel_y = np.sum(e1 * rel, axis=-1)
    rel_z = np.sum(e2 * rel, axis=-1)

    sincos = np.stack([rel_z, rel_y], axis=-1).astype(np.float32)
    sincos = sincos / np.sqrt(np.sum(sincos * sincos, axis=-1, keepdims=True) + 1e-8)

    # Mirror psi (computed from O atom)
    psi_flip = np.array([1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    sincos = sincos * psi_flip[None, None, :, None]

    # Alternative angles for pi-periodic chis
    chi_ambig = CHI_PI_PERIODIC[aa]  # [B, L, 4]
    mirror = np.concatenate([np.ones((B, L, 3), dtype=np.float32), 1.0 - 2.0 * chi_ambig], axis=-1)
    alt_sincos = sincos * mirror[..., None]
    return sincos, alt_sincos, tors_mask


@dataclass
class Af2IgFeatures:
    target_feat: np.ndarray       # [L, 21] float32
    msa_feat: np.ndarray          # [1, L, 49] float32
    aatype: np.ndarray            # [L] int32
    residue_index: np.ndarray     # [L] int32
    asym_id: np.ndarray           # [L] int32
    entity_id: np.ndarray         # [L] int32
    sym_id: np.ndarray            # [L] int32
    seq_mask: np.ndarray          # [L] float32
    msa_mask: np.ndarray          # [1, L] float32
    template_aatype: np.ndarray   # [1, L] int32
    template_pos: np.ndarray      # [1, L, 37, 3] float32
    template_mask: np.ndarray     # [1, L, 37] float32
    template_1d_feat: np.ndarray  # [1, L, 57] float32
    template_1d_mask: np.ndarray  # [1, L] float32
    initial_guess: np.ndarray     # [L, 37, 3] float32


def build_af2ig_features(
    parsed: ParsedComplex,
    *,
    max_amide_dist: float = 3.0,
    strict_upstream_mask: bool = True,
) -> Af2IgFeatures:
    """Build exact AF2 Initial Guess monomer_ptm input features from a ParsedComplex.

    Args:
      strict_upstream_mask: When True (default), uses `i > binder_len` for target templating
        matching `nrbennet/dl_binder_design/af2_initial_guess/predict.py:135` verbatim for
        exact oracle parity. When False, templates all target residues `i >= binder_len`.
    """
    L = len(parsed.sequence)
    aatype = parsed.aatype.astype(np.int32)
    seq_mask = np.ones((L,), dtype=np.float32)

    # target_feat [L, 21]: one-hot aatype (21 classes; monomer has_break=0 column dropped in weight load)
    target_feat = np.eye(21, dtype=np.float32)[np.clip(aatype, 0, 20)]

    # Single-sequence msa_feat [1, L, 49]:
    #   [0:23] one_hot(msa, 23), [23:25] deletions=0, [25:48] cluster_profile = one_hot/(1+1e-6), [48] del_mean=0
    msa_oh = np.eye(23, dtype=np.float32)[np.clip(aatype, 0, 22)]
    msa_feat = np.zeros((1, L, 49), dtype=np.float32)
    msa_feat[0, :, 0:23] = msa_oh
    msa_feat[0, :, 25:48] = msa_oh / (1.0 + 1e-6)
    msa_mask = np.ones((1, L), dtype=np.float32)

    # Residue index with chain breaks (+200) matching predict.py:153-162
    residue_index = np.arange(L, dtype=np.int32)
    if not parsed.monomer:
        breaks = check_residue_distances(parsed.atom37_pos, parsed.atom37_mask, max_amide_dist)
        residue_index = insert_truncations(residue_index, breaks)

    # Chain/entity IDs (monomer model uses residue_index breaks, asym_id=0 keeps monomer relpos)
    asym_id = np.zeros((L,), dtype=np.int32)
    entity_id = np.zeros((L,), dtype=np.int32)
    sym_id = np.zeros((L,), dtype=np.int32)

    # Target template features (binder masked to gap=21 & zero coords/mask)
    if parsed.monomer:
        res_mask = np.zeros((L,), dtype=bool)
    elif strict_upstream_mask:
        res_mask = np.arange(L) > parsed.binder_len
    else:
        res_mask = np.arange(L) >= parsed.binder_len

    t_aatype = np.full((1, L), 21, dtype=np.int32)  # 21 = gap '-'
    t_pos = np.zeros((1, L, 37, 3), dtype=np.float32)
    t_mask = np.zeros((1, L, 37), dtype=np.float32)
    t_aatype[0, res_mask] = aatype[res_mask]
    t_pos[0, res_mask] = parsed.atom37_pos[res_mask]
    t_mask[0, res_mask] = parsed.atom37_mask[res_mask]

    # 57-dim monomer template 1D torsion features matching modules.py:1548-1578
    t_oh = np.eye(22, dtype=np.float32)[np.clip(t_aatype, 0, 21)]  # [1, L, 22]
    sincos, alt_sincos, tors_mask = atom37_to_torsion_angles_np(t_aatype, t_pos, t_mask)
    t1d_feat = np.concatenate(
        [
            t_oh,
            sincos.reshape(1, L, 14),
            alt_sincos.reshape(1, L, 14),
            tors_mask,
        ],
        axis=-1,
    ).astype(np.float32)
    t1d_mask = tors_mask[:, :, 2].astype(np.float32)  # psi torsion mask

    # Initial guess: exact [L, 37, 3] coordinates of input structure
    initial_guess = np.ascontiguousarray(parsed.atom37_pos, dtype=np.float32)

    return Af2IgFeatures(
        target_feat=np.ascontiguousarray(target_feat, dtype=np.float32),
        msa_feat=np.ascontiguousarray(msa_feat, dtype=np.float32),
        aatype=np.ascontiguousarray(aatype, dtype=np.int32),
        residue_index=np.ascontiguousarray(residue_index, dtype=np.int32),
        asym_id=asym_id,
        entity_id=entity_id,
        sym_id=sym_id,
        seq_mask=seq_mask,
        msa_mask=msa_mask,
        template_aatype=np.ascontiguousarray(t_aatype, dtype=np.int32),
        template_pos=np.ascontiguousarray(t_pos, dtype=np.float32),
        template_mask=np.ascontiguousarray(t_mask, dtype=np.float32),
        template_1d_feat=np.ascontiguousarray(t1d_feat, dtype=np.float32),
        template_1d_mask=np.ascontiguousarray(t1d_mask, dtype=np.float32),
        initial_guess=initial_guess,
    )
