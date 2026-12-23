"""Unified weight discovery, downloading, and CUDW packing for all vProt engines.

Model weights are downloaded directly from upstream hosts and remain governed by
their respective upstream licenses (not vProt's Apache-2.0 code license).

Supports:
  - `vprot weights status [--engine <name|all>] [--weights-dir <dir>] [--json]`
  - `vprot weights setup --engine <name|all> [--weights-dir <dir>] [--dry-run]`
  - `vprot weights pack --engine <name|all> [--weights-dir <dir>]`
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from vprot.hub import normalize_engine_name


@dataclass(frozen=True)
class WeightSpec:
    """Metadata and setup recipe for a model checkpoint used by vProt."""

    id: str
    description: str
    engines: tuple[str, ...]
    required_for: tuple[str, ...]
    target_relpath: str
    raw_relpath: str | None
    url: str
    packer: str  # "mpnn" | "rfantibody" | "boltzgen" | "alphafold_tar" | "zip_extract" | "script_*" | "colabfold_fetch" | "none"
    local_source: str | None = None
    is_dir: bool = False
    needs_torch: bool = False
    approx_size_mb: int = 0
    license_note: str = ""
    license_url: str = ""
    cf_model_name: str | None = None


WEIGHT_REGISTRY: tuple[WeightSpec, ...] = (
    WeightSpec(
        id="rfdiffusion_ab",
        description="RFdiffusion_Ab antibody backbone denoiser",
        engines=("vprot-rfantibody",),
        required_for=("vprot-rfantibody",),
        target_relpath="rfantibody/rfdiffusion_ab.cudw",
        raw_relpath="rfantibody/RFdiffusion_Ab.pt",
        url="https://files.ipd.uw.edu/pub/RFantibody/RFdiffusion_Ab.pt",
        packer="rfantibody",
        needs_torch=True,
        approx_size_mb=240,
        license_note="MIT (RFantibody code & weights)",
        license_url="https://github.com/RosettaCommons/RFantibody/blob/main/LICENSE",
    ),
    WeightSpec(
        id="proteinmpnn",
        description="ProteinMPNN v_48_020 inverse folding",
        engines=("vprot-rfantibody", "vprot-mpnn"),
        required_for=("vprot-rfantibody", "vprot-mpnn"),
        target_relpath="rfantibody/proteinmpnn_v48_020.cudw",
        raw_relpath="rfantibody/ProteinMPNN_v48_noise_0.2.pt",
        url="https://files.ipd.uw.edu/pub/RFantibody/ProteinMPNN_v48_noise_0.2.pt",
        packer="mpnn",
        needs_torch=True,
        approx_size_mb=7,
        license_note="MIT (ProteinMPNN)",
        license_url="https://github.com/dauparas/ProteinMPNN/blob/main/LICENSE",
    ),
    WeightSpec(
        id="rf2_ab",
        description="RF2_Ab antibody structure predictor",
        engines=("vprot-rfantibody", "vprot-rf2"),
        required_for=("vprot-rfantibody", "vprot-rf2"),
        target_relpath="rfantibody/rf2_ab.cudw",
        raw_relpath="rfantibody/RF2_ab.pt",
        url="https://files.ipd.uw.edu/pub/RFantibody/RF2_ab.pt",
        packer="rfantibody",
        needs_torch=True,
        approx_size_mb=460,
        license_note="MIT (RFantibody code & weights)",
        license_url="https://github.com/RosettaCommons/RFantibody/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltzgen1_diverse",
        description="BoltzGen-1 all-atom binder diffusion (diverse)",
        engines=("vprot-boltzgen",),
        required_for=("vprot-boltzgen",),
        target_relpath="boltzgen/boltzgen1_diverse.cudw",
        raw_relpath="boltzgen/boltzgen1_diverse.ckpt",
        url="https://huggingface.co/boltzgen/boltzgen-1/resolve/main/boltzgen1_diverse.ckpt",
        packer="boltzgen",
        needs_torch=True,
        approx_size_mb=1990,
        license_note="MIT (BoltzGen)",
        license_url="https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltzgen1_ifold",
        description="BoltzIF all-atom inverse folding",
        engines=("vprot-boltzgen", "vprot-mpnn", "vprot-boltzif"),
        required_for=("vprot-boltzgen", "vprot-boltzif"),
        target_relpath="boltzgen/boltzgen1_ifold.cudw",
        raw_relpath="boltzgen/boltzgen1_ifold.ckpt",
        url="https://huggingface.co/boltzgen/boltzgen-1/resolve/main/boltzgen1_ifold.ckpt",
        packer="boltzgen",
        needs_torch=True,
        approx_size_mb=13,
        license_note="MIT (BoltzGen)",
        license_url="https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltzgen1_adherence",
        description="BoltzGen-1 all-atom binder diffusion (adherence variant, optional)",
        engines=("vprot-boltzgen",),
        required_for=(),
        target_relpath="boltzgen/boltzgen1_adherence.cudw",
        raw_relpath="boltzgen/boltzgen1_adherence.ckpt",
        url="https://huggingface.co/boltzgen/boltzgen-1/resolve/main/boltzgen1_adherence.ckpt",
        packer="boltzgen",
        needs_torch=True,
        approx_size_mb=1990,
        license_note="MIT (BoltzGen)",
        license_url="https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltzgen_mols",
        description="BoltzGen chemical component dictionary mols/ (optional, for --yaml)",
        engines=("vprot-boltzgen",),
        required_for=(),
        target_relpath="boltzgen/mols",
        raw_relpath="boltzgen/mols.zip",
        url="https://huggingface.co/datasets/boltzgen/inference-data/resolve/main/mols.zip",
        packer="zip_extract",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=80,
        license_note="MIT (BoltzGen inference data)",
        license_url="https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
    ),
    WeightSpec(
        id="alphafold2",
        description="AlphaFold 2 Multimer v3 + PTM parameters (params_model_*.npz)",
        engines=("vprot-bindcraft2", "vprot-germinal", "vprot-germinal-multi", "vprot-af2ig", "vprot-af2"),
        required_for=("vprot-bindcraft2", "vprot-germinal", "vprot-germinal-multi", "vprot-af2ig", "vprot-af2"),
        target_relpath="alphafold",
        raw_relpath="alphafold/alphafold_params_2022-12-06.tar",
        url="https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar",
        packer="alphafold_tar",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=5300,
        license_note="CC BY 4.0 (Google DeepMind AlphaFold 2)",
        license_url="https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE",
    ),
    WeightSpec(
        id="abmpnn",
        description="AbMPNN antibody-finetuned inverse folding (vProt-Germinal / vProt-Germinal-Multi)",
        engines=("vprot-germinal", "vprot-germinal-multi", "vprot-mpnn", "vprot-abmpnn"),
        required_for=("vprot-germinal", "vprot-germinal-multi", "vprot-abmpnn"),
        target_relpath="germinal/abmpnn.cudw",
        raw_relpath="germinal/abmpnn.pkl",
        local_source="third_party/germinal/colabdesign/colabdesign/mpnn/weights_abmpnn/abmpnn.pkl",
        url="https://raw.githubusercontent.com/SantiagoMille/germinal/main/colabdesign/colabdesign/mpnn/weights_abmpnn/abmpnn.pkl",
        packer="mpnn",
        needs_torch=False,
        approx_size_mb=7,
        license_note="CC BY 4.0 (OPIG AbMPNN, Zenodo 8164693)",
        license_url="https://doi.org/10.5281/zenodo.8164693",
    ),
    WeightSpec(
        id="solublempnn",
        description="SolubleMPNN v_48_020 soluble-protein inverse folding",
        engines=("vprot-solublempnn", "vprot-boltzgen"),
        required_for=("vprot-solublempnn",),
        target_relpath="boltzgen/solublempnn_v48_020.cudw",
        raw_relpath="boltzgen/solublempnn_v_48_020.pt",
        url="https://raw.githubusercontent.com/dauparas/ProteinMPNN/main/soluble_model_weights/v_48_020.pt",
        packer="mpnn",
        needs_torch=True,
        approx_size_mb=7,
        license_note="MIT (ProteinMPNN)",
        license_url="https://github.com/dauparas/ProteinMPNN/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltz2",
        description="Boltz-2 int8 weight blob consumed by cf-af3 --model=boltz2 (sokrypton/af3-any-model format)",
        engines=("vprot-boltz2", "vprot-boltzgen", "vprot-germinal"),
        required_for=("vprot-boltz2",),
        target_relpath="af3am-boltz2/boltz2.int8.bin.zst",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/ba282d31e471ec044458e8653dcbbe22150ff346/boltz2/boltz2.int8.bin.zst",
        packer="af3_blob",
        needs_torch=False,
        approx_size_mb=465,
        license_note="MIT (Boltz-2 weights; int8 blob via sokrypton/af3-any-model)",
        license_url="https://github.com/jwohlwend/boltz/blob/main/LICENSE",
    ),
    # ------------------------------------------------------------------
    # Wave 1 native C++/CUDA pLMs, inverse folding, and RFdiffusion v1
    # ------------------------------------------------------------------
    WeightSpec(
        id="esmc_300m",
        description="ESM-C 300M protein language model (vprot-esmc)",
        engines=("vprot-esmc",),
        required_for=("vprot-esmc",),
        target_relpath="plm/esmc_300m.cudw",
        raw_relpath="plm/esmc_300m_2024_12_v0.pth",
        url="https://huggingface.co/EvolutionaryScale/esmc-300m-2024-12/resolve/main/data/weights/esmc_300m_2024_12_v0.pth",
        packer="script_esmc",
        needs_torch=True,
        approx_size_mb=1270,
        license_note="Cambrian Open License (EvolutionaryScale ESM-C)",
        license_url="https://www.evolutionaryscale.ai/policies/cambrian-open-license-agreement",
    ),
    WeightSpec(
        id="esmc_600m",
        description="ESM-C 600M protein language model (optional, vprot-esmc)",
        engines=("vprot-esmc",),
        required_for=(),
        target_relpath="plm/esmc_600m.cudw",
        raw_relpath="plm/esmc_600m_2024_12_v0.pth",
        url="https://huggingface.co/EvolutionaryScale/esmc-600m-2024-12/resolve/main/data/weights/esmc_600m_2024_12_v0.pth",
        packer="script_esmc",
        needs_torch=True,
        approx_size_mb=2400,
        license_note="Cambrian Open License (EvolutionaryScale ESM-C)",
        license_url="https://www.evolutionaryscale.ai/policies/cambrian-open-license-agreement",
    ),
    WeightSpec(
        id="progen2_small",
        description="ProGen2-small causal protein language model (vprot-progen2)",
        engines=("vprot-progen2",),
        required_for=("vprot-progen2",),
        target_relpath="plm/progen2_small.cudw",
        raw_relpath="plm/progen2_small/pytorch_model.bin",
        url="https://huggingface.co/hugohrban/progen2-small/resolve/main/pytorch_model.bin",
        packer="script_progen2",
        needs_torch=True,
        approx_size_mb=580,
        license_note="BSD-3-Clause (Salesforce ProGen2)",
        license_url="https://github.com/salesforce/progen/blob/main/progen2/LICENSE.txt",
    ),
    WeightSpec(
        id="progen2_medium",
        description="ProGen2-medium causal protein language model (optional, vprot-progen2)",
        engines=("vprot-progen2",),
        required_for=(),
        target_relpath="plm/progen2_medium.cudw",
        raw_relpath="plm/progen2_medium/pytorch_model.bin",
        url="https://huggingface.co/hugohrban/progen2-medium/resolve/main/pytorch_model.bin",
        packer="script_progen2",
        needs_torch=True,
        approx_size_mb=2900,
        license_note="BSD-3-Clause (Salesforce ProGen2)",
        license_url="https://github.com/salesforce/progen/blob/main/progen2/LICENSE.txt",
    ),
    WeightSpec(
        id="esm_if1",
        description="ESM-IF1 GVP-Transformer inverse folding (vprot-esm-if1)",
        engines=("vprot-esm-if1",),
        required_for=("vprot-esm-if1",),
        target_relpath="invfold/esm_if1.cudw",
        raw_relpath="invfold/esm_if1_gvp4_t16_142M_UR50.pt",
        url="https://dl.fbaipublicfiles.com/fair-esm/models/esm_if1_gvp4_t16_142M_UR50.pt",
        packer="script_esm_if1",
        needs_torch=True,
        approx_size_mb=545,
        license_note="MIT (Meta FAIR ESM-IF1)",
        license_url="https://github.com/facebookresearch/esm/blob/main/LICENSE",
    ),
    WeightSpec(
        id="caliby",
        description="Caliby single/ensemble inverse folding (vprot-caliby)",
        engines=("vprot-caliby",),
        required_for=("vprot-caliby",),
        target_relpath="invfold/caliby.cudw",
        raw_relpath="invfold/caliby.ckpt",
        url="https://huggingface.co/ProteinDesignLab/caliby-weights/resolve/main/caliby/caliby.ckpt",
        packer="script_caliby",
        needs_torch=True,
        approx_size_mb=16,
        license_note="MIT (ProteinDesignLab Caliby)",
        license_url="https://github.com/ProteinDesignLab/caliby/blob/main/LICENSE",
    ),
    WeightSpec(
        id="rfdiff1_base",
        description="RFdiffusion v1 Base unconditional/motif denoiser (vprot-rfdiff1)",
        engines=("vprot-rfdiff1",),
        required_for=("vprot-rfdiff1",),
        target_relpath="rfdiff1/base_ckpt.cudw",
        raw_relpath="rfdiff1/Base_ckpt.pt",
        url="https://files.ipd.uw.edu/pub/RFdiffusion/6f5902ac237024bdd0c176cb93063dc4/Base_ckpt.pt",
        packer="script_rfdiff1",
        needs_torch=True,
        approx_size_mb=240,
        license_note="BSD-3-Clause (RosettaCommons RFdiffusion)",
        license_url="https://github.com/RosettaCommons/RFdiffusion/blob/main/LICENSE",
    ),
    WeightSpec(
        id="rfdiff1_complex_base",
        description="RFdiffusion v1 Complex_base binder denoiser (optional, vprot-rfdiff1)",
        engines=("vprot-rfdiff1",),
        required_for=(),
        target_relpath="rfdiff1/complex_base_ckpt.cudw",
        raw_relpath="rfdiff1/Complex_base_ckpt.pt",
        url="https://files.ipd.uw.edu/pub/RFdiffusion/e29311f6f1bf1af907f9ef9f44b8328b/Complex_base_ckpt.pt",
        packer="script_rfdiff1",
        needs_torch=True,
        approx_size_mb=240,
        license_note="BSD-3-Clause (RosettaCommons RFdiffusion)",
        license_url="https://github.com/RosettaCommons/RFdiffusion/blob/main/LICENSE",
    ),
    WeightSpec(
        id="pxdesign",
        description="PXDesign v0.1.0 zero-trunk all-atom binder diffusion (vprot-pxdesign)",
        engines=("vprot-pxdesign",),
        required_for=("vprot-pxdesign",),
        target_relpath="pxdesign/pxdesign_v0.1.0.cudw",
        raw_relpath="pxdesign/pxdesign_v0.1.0.pt",
        url="https://pxdesign.tos-cn-beijing.volces.com/release_model/pxdesign_v0.1.0.pt",
        packer="script_pxdesign",
        needs_torch=True,
        approx_size_mb=531,
        license_note="Apache-2.0 (ByteDance PXDesign)",
        license_url="https://github.com/bytedance/PXDesign/blob/main/LICENSE",
    ),
    WeightSpec(
        id="atlaslm_3b",
        description="AtlasLM-3B protein language model backbone for AtlasFold (vprot-atlasfold)",
        engines=("vprot-atlasfold",),
        required_for=("vprot-atlasfold",),
        target_relpath="atlasfold/atlaslm_3b.cudw",
        raw_relpath="atlasfold/atlaslm_3b_base.pth",
        url="https://huggingface.co/SeonghwanSeo/atlaslm-3b-base/resolve/109c9290c7e7/weights/atlaslm_3b_base.pth",
        packer="script_atlasfold",
        needs_torch=True,
        approx_size_mb=5844,
        license_note="MIT (AtlasFold / AtlasLM-3B)",
        license_url="https://github.com/SeonghwanSeo/atlasfold/blob/main/LICENSE",
    ),
    WeightSpec(
        id="atlasfold_monomer",
        description="AtlasFold monomer trunk + atom14 EDM head (atlasfold-260703)",
        engines=("vprot-atlasfold",),
        required_for=("vprot-atlasfold",),
        target_relpath="atlasfold/atlasfold_monomer.cudw",
        raw_relpath="atlasfold/atlasfold-260703.pth",
        url="https://huggingface.co/SeonghwanSeo/atlasfold-260703/resolve/d6e6193bb51e/weights/atlasfold-260703.pth",
        packer="script_atlasfold",
        needs_torch=True,
        approx_size_mb=820,
        license_note="MIT (AtlasFold)",
        license_url="https://github.com/SeonghwanSeo/atlasfold/blob/main/LICENSE",
    ),
    WeightSpec(
        id="atlasfold_multimer",
        description="AtlasFold-M multimer trunk + templates + atom14 EDM head (optional, atlasfold-m-260725)",
        engines=("vprot-atlasfold",),
        required_for=(),
        target_relpath="atlasfold/atlasfold_multimer.cudw",
        raw_relpath="atlasfold/atlasfold-m-260725.pth",
        url="https://huggingface.co/SeonghwanSeo/atlasfold-m-260725/resolve/f6e129729927/weights/atlasfold-m-260725.pth",
        packer="script_atlasfold",
        needs_torch=True,
        approx_size_mb=841,
        license_note="MIT (AtlasFold-M)",
        license_url="https://github.com/SeonghwanSeo/atlasfold/blob/main/LICENSE",
    ),
    WeightSpec(
        id="genie3_v1",
        description="Genie 3 V1 SE(3) IPA branched-polymer denoiser (vprot-genie3)",
        engines=("vprot-genie3",),
        required_for=("vprot-genie3",),
        target_relpath="genie3/genie3_v1.cudw",
        raw_relpath="genie3/step=600000.ckpt",
        url="https://huggingface.co/yeqinglin/genie3/resolve/9ae31ebb8c56eebdc05ab282a8fd3f6a6d2a03a2/pretrained/v1/checkpoints/step=600000.ckpt",
        packer="script_genie3",
        needs_torch=True,
        approx_size_mb=331,
        license_note="Apache-2.0 (Genie 3)",
        license_url="https://github.com/aqlaboratory/genie3/blob/main/LICENSE",
    ),
    WeightSpec(
        id="rfd3_latest",
        description="RFdiffusion3 all-atom EDM denoiser (vprot-rfd3)",
        engines=("vprot-rfd3",),
        required_for=("vprot-rfd3",),
        target_relpath="rfd3/rfd3_latest.cudw",
        raw_relpath="rfd3/rfd3_foundry_2025_12_01_remapped.ckpt",
        url="https://files.ipd.uw.edu/pub/rfd3/rfd3_foundry_2025_12_01_remapped.ckpt",
        packer="script_rfd3",
        needs_torch=True,
        approx_size_mb=2566,
        license_note="BSD-3-Clause (RosettaCommons RFdiffusion3)",
        license_url="https://github.com/RosettaCommons/foundry/blob/main/LICENSE.md",
    ),
    WeightSpec(
        id="complexa_binder",
        description="Proteina-Complexa 160M protein-target binder denoiser (vprot-complexa)",
        engines=("vprot-complexa",),
        required_for=("vprot-complexa",),
        target_relpath="complexa/complexa_binder.cudw",
        raw_relpath="complexa/complexa.ckpt",
        url="https://huggingface.co/nvidia/NV-Proteina-Complexa-Protein-Target-160M-v1/resolve/ffed199e32612b98ffa04f4640d34d37b137fca5/complexa.ckpt",
        packer="script_complexa",
        needs_torch=True,
        approx_size_mb=2798,
        license_note="NVIDIA Open Model License Agreement (Proteina-Complexa)",
        license_url="https://huggingface.co/nvidia/NV-Proteina-Complexa-Protein-Target-160M-v1/blob/main/LICENSE",
    ),
    WeightSpec(
        id="complexa_ae",
        description="Proteina-Complexa 12L Atom37+sequence autoencoder decoder (vprot-complexa)",
        engines=("vprot-complexa",),
        required_for=("vprot-complexa",),
        target_relpath="complexa/complexa_ae.cudw",
        raw_relpath="complexa/complexa_ae.ckpt",
        url="https://huggingface.co/nvidia/NV-Proteina-Complexa-Protein-Target-160M-v1/resolve/ffed199e32612b98ffa04f4640d34d37b137fca5/complexa_ae.ckpt",
        packer="script_complexa",
        needs_torch=True,
        approx_size_mb=3910,
        license_note="NVIDIA Open Model License Agreement (Proteina-Complexa AE)",
        license_url="https://huggingface.co/nvidia/NV-Proteina-Complexa-Protein-Target-160M-v1/blob/main/LICENSE",
    ),
    WeightSpec(
        id="ef2inv_esmc_300m",
        description="ESMC-300M compact differentiable LM for ESMFold2 binder design (optional, vprot-ef2inv)",
        engines=("vprot-ef2inv",),
        required_for=(),
        target_relpath="ef2inv/esmc_300m.cudw",
        raw_relpath="ef2inv/esmc_300m_model.safetensors",
        url="https://huggingface.co/biohub/ESMC-300M-1500000/resolve/main/model.safetensors",
        packer="script_ef2inv",
        needs_torch=True,
        approx_size_mb=1270,
        license_note="Biohub ESM Model Terms & AUP (ESMC-300M)",
        license_url="https://biohub.org/acceptable-use-policy/",
    ),
    WeightSpec(
        id="ef2inv_trunk_300m",
        description="ESMFold2-Experimental-Fast-300M differentiable pair trunk (optional, vprot-ef2inv)",
        engines=("vprot-ef2inv",),
        required_for=(),
        target_relpath="ef2inv/ef2_fast_300m.cudw",
        raw_relpath="ef2inv/ef2_fast_300m_model.safetensors",
        url="https://huggingface.co/biohub/ESMFold2-Experimental-Fast-base300M-step1500k/resolve/main/model.safetensors",
        packer="script_ef2inv",
        needs_torch=True,
        approx_size_mb=152,
        license_note="Biohub ESM Model Terms & AUP (ESMFold2-Experimental-Fast-300M)",
        license_url="https://biohub.org/acceptable-use-policy/",
    ),
    WeightSpec(
        id="ef2inv_esmc",
        description="ESMC-6B differentiable language model backbone for ESMFold2 binder design (vprot-ef2inv)",
        engines=("vprot-ef2inv",),
        required_for=("vprot-ef2inv",),
        target_relpath="ef2inv/esmc_6b.cudw",
        raw_relpath="ef2inv/esmc_6b_model.safetensors",
        url="https://huggingface.co/biohub/ESMC-6B/resolve/45b0fa5d7fb0/model.safetensors",
        packer="script_ef2inv",
        needs_torch=True,
        approx_size_mb=12100,
        license_note="Biohub ESM Model Terms & AUP (ESMC-6B)",
        license_url="https://biohub.org/acceptable-use-policy/",
    ),
    WeightSpec(
        id="ef2inv_trunk",
        description="ESMFold2-Experimental-Fast 24L differentiable pair trunk (vprot-ef2inv)",
        engines=("vprot-ef2inv",),
        required_for=("vprot-ef2inv",),
        target_relpath="ef2inv/ef2_fast.cudw",
        raw_relpath="ef2inv/ef2_fast_model.safetensors",
        url="https://huggingface.co/biohub/ESMFold2-Experimental-Fast/resolve/04dec820ede9/model.safetensors",
        packer="script_ef2inv",
        needs_torch=True,
        approx_size_mb=686,
        license_note="Biohub ESM Model Terms & AUP (ESMFold2-Experimental-Fast)",
        license_url="https://biohub.org/acceptable-use-policy/",
    ),
    WeightSpec(
        id="mosaic_boltz2",
        description="Mosaic Boltz-2 differentiable trunk bundle (vprot-mosaic)",
        engines=("vprot-mosaic",),
        required_for=("vprot-mosaic",),
        target_relpath="mosaic/af3am-boltz2",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/ba282d31e471ec044458e8653dcbbe22150ff346/boltz2/boltz2.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=487,
        license_note="MIT (Mosaic Boltz-2 backend via af3-any-model)",
        license_url="https://github.com/escalante-bio/mosaic/blob/main/LICENSE",
        cf_model_name="boltz2",
    ),
    # ------------------------------------------------------------------
    # colabfold-cuda native structure prediction checkpoints (cf-af3 / cf-ef2)
    # ------------------------------------------------------------------
    WeightSpec(
        id="cf_boltz2",
        description="Boltz-2 int8 checkpoint for cf-af3 via fetch-weights (optional mirror for vprot-boltz2)",
        engines=("vprot-boltz2",),
        required_for=(),
        target_relpath="localfold/af3am-boltz2",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/ba282d31e471ec044458e8653dcbbe22150ff346/boltz2/boltz2.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=487,
        license_note="MIT (Boltz-2 via af3-any-model)",
        license_url="https://github.com/jwohlwend/boltz/blob/main/LICENSE",
        cf_model_name="boltz2",
    ),
    WeightSpec(
        id="cf_af3",
        description="AlphaFold 3 int8 checkpoint for cf-af3 (vprot-af3, academic non-commercial)",
        engines=("vprot-af3",),
        required_for=("vprot-af3",),
        target_relpath="localfold/af3am-af3",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/98f787eacd6e49cdba88e044622773a8702f03fe/alphafold3/af3.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=350,
        license_note="AlphaFold 3 Terms of Use (Google DeepMind, academic non-commercial)",
        license_url="https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md",
        cf_model_name="af3",
    ),
    WeightSpec(
        id="cf_chai1",
        description="Chai-1 + ESM2-3B int8 checkpoints for cf-af3 (vprot-chai1)",
        engines=("vprot-chai1",),
        required_for=("vprot-chai1",),
        target_relpath="localfold/af3am-chai1",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/409646dfb573f2b008a2c96537cf2d5aca82908a/chai1/chai1.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=2812,
        license_note="Apache-2.0 (Chai-1 via af3-any-model)",
        license_url="https://github.com/chaidiscovery/chai-lab/blob/main/LICENSE",
        cf_model_name="chai1",
    ),
    WeightSpec(
        id="cf_protenix2",
        description="Protenix-2 int8 checkpoint for cf-af3 (vprot-protenix2)",
        engines=("vprot-protenix2",),
        required_for=("vprot-protenix2",),
        target_relpath="localfold/af3am-protenix2",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/98f787eacd6e49cdba88e044622773a8702f03fe/protenix/protenix2.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=292,
        license_note="Apache-2.0 (ByteDance Protenix-2 via af3-any-model)",
        license_url="https://github.com/bytedance/Protenix/blob/main/LICENSE",
        cf_model_name="protenix2",
    ),
    WeightSpec(
        id="cf_rf3",
        description="RoseTTAFold3 int8 checkpoint for cf-af3 (vprot-rf3)",
        engines=("vprot-rf3",),
        required_for=("vprot-rf3",),
        target_relpath="localfold/af3am-rosettafold3",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/535beb5f1c0f3849d23dcdc9c28a3d2338173266/rosettafold3/rosettafold3.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=352,
        license_note="BSD-3-Clause (RosettaCommons RF3 via af3-any-model)",
        license_url="https://github.com/RosettaCommons/foundry/blob/main/LICENSE",
        cf_model_name="rosettafold3",
    ),
    WeightSpec(
        id="cf_openbind0",
        description="OpenFold3 / OpenBind-0 int8 checkpoint for cf-af3 (vprot-openbind0, vprot-openfold3)",
        engines=("vprot-openbind0", "vprot-openfold3"),
        required_for=("vprot-openbind0", "vprot-openfold3"),
        target_relpath="localfold/af3am-openbind0",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/98f787eacd6e49cdba88e044622773a8702f03fe/openfold3/openbind0.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=351,
        license_note="Apache-2.0 (OpenFold3 / OpenBind-0 via af3-any-model)",
        license_url="https://github.com/aqlaboratory/openfold-3/blob/main/LICENSE",
        cf_model_name="openbind0",
    ),
    WeightSpec(
        id="cf_opendde",
        description="OpenDDE int8 checkpoint for cf-af3 (vprot-opendde)",
        engines=("vprot-opendde",),
        required_for=("vprot-opendde",),
        target_relpath="localfold/af3am-opendde",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/98f787eacd6e49cdba88e044622773a8702f03fe/opendde/opendde.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=541,
        license_note="OpenDDE License (via af3-any-model)",
        license_url="https://huggingface.co/sokrypton/af3-any-model",
        cf_model_name="opendde",
    ),
    WeightSpec(
        id="cf_opendde2",
        description="OpenDDE-v2 int8 checkpoint for cf-af3 (vprot-opendde2)",
        engines=("vprot-opendde2",),
        required_for=("vprot-opendde2",),
        target_relpath="localfold/af3am-opendde_v2",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/73fab36883c193147799069fe40ce9d3b7eb0b10/opendde/opendde_v2.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=749,
        license_note="OpenDDE-v2 Community License (Aureka)",
        license_url="https://huggingface.co/sokrypton/af3-any-model",
        cf_model_name="opendde_v2",
    ),
    WeightSpec(
        id="cf_intellifold2",
        description="IntelliFold-2 int8 checkpoint for cf-af3 (vprot-intellifold2)",
        engines=("vprot-intellifold2",),
        required_for=("vprot-intellifold2",),
        target_relpath="localfold/af3am-intellifold2",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/98f787eacd6e49cdba88e044622773a8702f03fe/intellifold2/intellifold2.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=800,
        license_note="Apache-2.0 (IntelliFold-2 via af3-any-model)",
        license_url="https://huggingface.co/sokrypton/af3-any-model",
        cf_model_name="intellifold2",
    ),
    WeightSpec(
        id="cf_mol1",
        description="Mol-1 int8 checkpoint for cf-af3 (vprot-mol1)",
        engines=("vprot-mol1",),
        required_for=("vprot-mol1",),
        target_relpath="localfold/af3am-mol1",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/1b41e3337b861081c321420c3f4a40ff9e2a6044/mol1/mol1.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=503,
        license_note="Apache-2.0 (Molence Bio Mol-1 via af3-any-model)",
        license_url="https://huggingface.co/sokrypton/af3-any-model",
        cf_model_name="mol1",
    ),
    WeightSpec(
        id="cf_helico",
        description="Helico contact-conditioned int8 checkpoint for cf-af3 (vprot-helico)",
        engines=("vprot-helico",),
        required_for=("vprot-helico",),
        target_relpath="localfold/af3am-helico",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/033ef45e33bfad72476e240ece6a8c78630399bb/helico/helico.int8.bin.zst",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=232,
        license_note="Apache-2.0 (Open-Athena Helico via af3-any-model)",
        license_url="https://huggingface.co/sokrypton/af3-any-model",
        cf_model_name="helico",
    ),
    WeightSpec(
        id="cf_esmfold2",
        description="ESMFold2 (ef2-fast-600m + ESM-C 600M) bundles for cf-ef2 (vprot-esmfold2)",
        engines=("vprot-esmfold2",),
        required_for=("vprot-esmfold2",),
        target_relpath="localfold/model-esmfold2-int5",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/tree/main/esmfold2",
        packer="colabfold_fetch",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=353,
        license_note="Cambrian Open License / MIT (Biohub ESMFold2)",
        license_url="https://www.evolutionaryscale.ai/policies/cambrian-open-license-agreement",
        cf_model_name="ef2-fast-600m",
    ),
)

WEIGHT_BY_ID: dict[str, WeightSpec] = {w.id: w for w in WEIGHT_REGISTRY}
_WEIGHT_KNOWN_ENGINES: frozenset[str] = frozenset(
    e for spec in WEIGHT_REGISTRY for e in spec.engines
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_weights_dir(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_dir = os.environ.get("VPROT_WEIGHTS_DIR") or os.environ.get("CUDESIGN_WEIGHTS_DIR")
    if env_dir:
        return Path(env_dir)
    repo_w = _repo_root() / "weights"
    if repo_w.is_dir():
        return repo_w
    return Path.cwd() / "weights"


def _normalize_engine_filter(engine: str) -> str:
    key = engine.strip().lower()
    if key in ("all", "vprot-mpnn") or key in _WEIGHT_KNOWN_ENGINES:
        return key
    return normalize_engine_name(key)


def select_weights(
    *,
    engine: str = "all",
    artifacts: Sequence[str] | None = None,
    include_optional: bool = False,
) -> list[WeightSpec]:
    """Resolve the ordered list of WeightSpecs matching `--engine` and/or `--artifact`."""
    if artifacts:
        out: list[WeightSpec] = []
        seen: set[str] = set()
        for raw in artifacts:
            aid = raw.strip().lower()
            if aid not in WEIGHT_BY_ID:
                valid = ", ".join(sorted(WEIGHT_BY_ID.keys()))
                raise ValueError(f"Unknown weight artifact {raw!r}. Expected one of: {valid}")
            if aid not in seen:
                seen.add(aid)
                out.append(WEIGHT_BY_ID[aid])
        return out

    eng = _normalize_engine_filter(engine)
    selected: list[WeightSpec] = []
    for spec in WEIGHT_REGISTRY:
        if eng == "all":
            if include_optional or spec.required_for:
                selected.append(spec)
        else:
            if include_optional and eng in spec.engines:
                selected.append(spec)
            elif eng in spec.required_for:
                selected.append(spec)
    return selected


def inspect_weight(spec: WeightSpec, weights_dir: Path) -> dict[str, Any]:
    """Inspect on-disk readiness of a single WeightSpec."""
    target = weights_dir / spec.target_relpath
    raw = (weights_dir / spec.raw_relpath) if spec.raw_relpath else None
    local_src = (_repo_root() / spec.local_source) if spec.local_source else None

    ready = False
    detail = "missing"
    size_bytes = 0

    if spec.id == "alphafold2":
        if target.is_dir():
            npzs = sorted(target.glob("params_model_*.npz"))
            if not npzs and (target / "params").is_dir():
                npzs = sorted((target / "params").glob("params_model_*.npz"))
            if npzs:
                ready = True
                size_bytes = sum(p.stat().st_size for p in npzs)
                detail = f"{len(npzs)} .npz files ({size_bytes / (1024**3):.2f} GiB)"
    elif spec.is_dir:
        if target.is_dir():
            files = [p for p in target.iterdir() if not p.name.startswith(".")]
            if files:
                ready = True
                detail = f"{len(files)} entries"
    else:
        if target.is_file() and target.stat().st_size > 0:
            ready = True
            size_bytes = target.stat().st_size
            detail = f"{size_bytes / (1024**2):.1f} MiB"

    raw_present = bool((raw is not None and raw.is_file()) or (local_src is not None and local_src.is_file()))
    raw_path_str = str(local_src) if (local_src is not None and local_src.is_file()) else (str(raw) if raw else None)

    return {
        "id": spec.id,
        "description": spec.description,
        "engines": list(spec.engines),
        "required_for": list(spec.required_for),
        "ready": ready,
        "detail": detail,
        "target_path": str(target),
        "raw_present": raw_present,
        "raw_path": raw_path_str,
        "url": spec.url,
        "needs_torch": spec.needs_torch,
        "approx_size_mb": spec.approx_size_mb,
        "license": spec.license_note,
        "license_url": spec.license_url,
    }


def weights_status(
    *,
    engine: str = "all",
    weights_dir: Path | str | None = None,
    include_optional: bool = True,
) -> list[dict[str, Any]]:
    wdir = default_weights_dir(weights_dir)
    specs = select_weights(engine=engine, include_optional=include_optional)
    return [inspect_weight(s, wdir) for s in specs]


_CA_BUNDLE_ENV_VARS: tuple[str, ...] = (
    "VPROT_CA_BUNDLE",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def build_ssl_context(ca_bundle: Path | str | None = None) -> ssl.SSLContext:
    """Build a verified TLS context honoring custom CA bundle flags and institutional proxy env vars."""
    cert_dir_raw = os.environ.get("SSL_CERT_DIR", "").strip()
    capath: str | None = None
    if cert_dir_raw:
        cert_dir_path = Path(cert_dir_raw).expanduser()
        if not cert_dir_path.is_dir():
            raise FileNotFoundError(f"TLS CA directory from SSL_CERT_DIR={cert_dir_raw!r} does not exist")
        capath = str(cert_dir_path)

    if ca_bundle is not None and str(ca_bundle).strip():
        p = Path(ca_bundle).expanduser()
        if p.is_file():
            return ssl.create_default_context(cafile=str(p), capath=capath)
        if p.is_dir():
            return ssl.create_default_context(capath=str(p))
        raise FileNotFoundError(f"TLS CA bundle path does not exist: {p}")

    for var_name in _CA_BUNDLE_ENV_VARS:
        raw_val = os.environ.get(var_name, "").strip()
        if not raw_val:
            continue
        p = Path(raw_val).expanduser()
        if p.is_file():
            return ssl.create_default_context(cafile=str(p), capath=capath)
        if p.is_dir():
            return ssl.create_default_context(capath=str(p))
        raise FileNotFoundError(f"TLS CA bundle from {var_name}={raw_val!r} does not exist")

    if capath is not None:
        return ssl.create_default_context(capath=capath)
    return ssl.create_default_context()


def _download_file(
    url: str,
    dest: Path,
    *,
    quiet: bool = False,
    ca_bundle: Path | str | None = None,
) -> Path:
    """Download `url` atomically to `dest` using stdlib urllib (supports HF_TOKEN and custom CA bundles)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "vprot-weights-cli/0.2"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"

    ssl_ctx = build_ssl_context(ca_bundle) if url.lower().startswith("https://") else None
    req = urllib.request.Request(url, headers=headers)
    tmp_path = dest.with_name(f".{dest.name}.part")
    try:
        with urllib.request.urlopen(req, timeout=300, context=ssl_ctx) as resp, tmp_path.open("wb") as out:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else 0
            written = 0
            last_pct = -10
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if not quiet and total_bytes > 0:
                    pct = int(100 * written / total_bytes)
                    if pct >= last_pct + 10:
                        print(
                            f"    downloading {dest.name}: {pct:3d}% ({written / (1024**2):.1f} / {total_bytes / (1024**2):.1f} MiB)",
                            flush=True,
                        )
                        last_pct = pct
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _safe_extract_tar(archive: Path, dest_dir: Path, *, only_suffix: str | None = None) -> list[Path]:
    """Safely extract regular files from a tar archive (rejecting path traversal and symlinks)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Refusing unsafe tar member path: {member.name!r}")
            if only_suffix and not rel.name.endswith(only_suffix):
                continue
            out_path = (dest_dir / rel.name) if only_suffix else (dest_dir / rel)
            if dest_resolved not in out_path.resolve().parents:
                raise RuntimeError(f"Refusing tar member escaping target dir: {member.name!r}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with tempfile.NamedTemporaryFile(dir=str(out_path.parent), delete=False) as tmp:
                shutil.copyfileobj(src, tmp)
                tmp_p = Path(tmp.name)
            os.replace(tmp_p, out_path)
            extracted.append(out_path)
    return extracted


def _safe_extract_zip(archive: Path, dest_dir: Path) -> list[Path]:
    """Safely extract regular files from a zip archive (rejecting path traversal)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Refusing unsafe zip member path: {info.filename!r}")
            # Strip leading `mols/` if extracting into `weights/boltzgen/mols`
            parts = rel.parts[1:] if (len(rel.parts) > 1 and rel.parts[0] == dest_dir.name) else rel.parts
            out_path = dest_dir / Path(*parts)
            if dest_resolved not in out_path.resolve().parents:
                raise RuntimeError(f"Refusing zip member escaping target dir: {info.filename!r}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, tempfile.NamedTemporaryFile(dir=str(out_path.parent), delete=False) as tmp:
                shutil.copyfileobj(src, tmp)
                tmp_p = Path(tmp.name)
            os.replace(tmp_p, out_path)
            extracted.append(out_path)
    return extracted


def pack_weight(spec: WeightSpec, raw_path: Path, target_path: Path) -> None:
    """Convert raw checkpoint/archive at `raw_path` into cuDesign runtime format at `target_path`."""
    if spec.packer != "colabfold_fetch" and not raw_path.is_file():
        raise FileNotFoundError(f"Raw checkpoint not found for '{spec.id}': {raw_path}")

    if spec.needs_torch and importlib.util.find_spec("torch") is None:
        raise ImportError(
            f"Packing '{spec.id}' ({raw_path.name} -> {target_path.name}) requires PyTorch (CPU-only is fine). "
            "Install with: `pip install torch --index-url https://download.pytorch.org/whl/cpu` "
            "or run `cudesign weights setup --download-only` first."
        )

    if spec.packer == "mpnn":
        from vprot.design.mpnn.pack_weights import pack_proteinmpnn

        pack_proteinmpnn(raw_path, target_path)
    elif spec.packer == "rfantibody":
        from vprot.design.rfantibody.pack_weights import inspect_and_pack

        inspect_and_pack(raw_path, target_path)
    elif spec.packer == "boltzgen":
        from vprot.design.boltzgen.pack_weights import pack_boltzgen_checkpoint

        pack_boltzgen_checkpoint(raw_path, target_path)
    elif spec.packer == "alphafold_tar":
        extracted = _safe_extract_tar(raw_path, target_path, only_suffix=".npz")
        if not extracted:
            raise RuntimeError(f"No .npz parameter files found inside {raw_path}")
        print(f"    extracted {len(extracted)} AlphaFold 2 .npz files -> {target_path}")
    elif spec.packer == "zip_extract":
        extracted = _safe_extract_zip(raw_path, target_path)
        if not extracted:
            raise RuntimeError(f"No files extracted from {raw_path}")
        print(f"    extracted {len(extracted)} files -> {target_path}")
    elif spec.packer == "colabfold_fetch":
        from vprot.design.boltzgen.runner import find_colabfold_cuda_binary

        fetch_bin = find_colabfold_cuda_binary("fetch-weights")
        if fetch_bin is None:
            raise FileNotFoundError(
                "fetch-weights binary not found; build with `bash third_party/colabfold-cuda/build.sh featurise`."
            )
        cf_name = spec.cf_model_name or spec.id.removeprefix("cf_")
        localfold_root = target_path.parent
        localfold_root.mkdir(parents=True, exist_ok=True)
        cmd = [str(fetch_bin), f"--weights-dir={localfold_root}", cf_name]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"fetch-weights failed for '{cf_name}' (rc={proc.returncode})")
    elif spec.packer.startswith("script_"):
        script_map = {
            "script_esmc": ("pack_esmc.py", "--ckpt"),
            "script_progen2": ("pack_progen2.py", "--model-dir"),
            "script_esm_if1": ("pack_esm_if1.py", "--ckpt"),
            "script_caliby": ("pack_caliby.py", "--ckpt"),
            "script_rfdiff1": ("pack_rfdiff1.py", "--ckpt"),
            "script_pxdesign": ("pack_pxdesign.py", "--ckpt"),
            "script_atlasfold": ("pack_atlasfold.py", "--ckpt"),
            "script_genie3": ("pack_genie3.py", "--ckpt"),
            "script_rfd3": ("pack_rfd3.py", "--ckpt"),
            "script_complexa": ("pack_complexa.py", "--ckpt"),
            "script_ef2inv": ("pack_ef2inv.py", "--ckpt"),
        }
        entry = script_map.get(spec.packer)
        if entry is None:
            raise ValueError(f"Unknown script weight packer: {spec.packer!r}")
        script_name, input_flag = entry
        script_path = Path(__file__).resolve().parent / "_packers" / script_name
        if not script_path.is_file():
            raise FileNotFoundError(f"Packer module not found: {script_path}")
        in_arg = raw_path.parent if input_flag == "--model-dir" else raw_path
        if spec.packer == "script_progen2":
            cfg_path = raw_path.parent / "config.json"
            if not cfg_path.is_file():
                raise FileNotFoundError(
                    f"Missing config.json beside {raw_path} required by vprot/_packers/pack_progen2.py; "
                    "run `vprot weights setup --engine vprot-progen2` to fetch both files."
                )
        proc = subprocess.run(
            [sys.executable, str(script_path), input_flag, str(in_arg), "--out", str(target_path)],
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Packer vprot/_packers/{script_name} failed for '{spec.id}' (rc={proc.returncode})")
    elif spec.packer == "none":
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if raw_path.resolve() != target_path.resolve():
            shutil.copy2(raw_path, target_path)
    elif spec.packer == "af3_blob":
        # colabfold-cpp's fetch.h records the pinned source URL beside the blob
        # (``<dest>/.source``) and refetches when it differs. Mirror that layout so
        # ``cf-af3 --model=boltz2`` accepts our downloaded blob as current.
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if raw_path.resolve() != target_path.resolve():
            shutil.copy2(raw_path, target_path)
        (target_path.parent / ".source").write_text(spec.url, encoding="utf-8")
    else:
        raise ValueError(f"Unknown weight packer: {spec.packer!r}")


def _find_staged_raw(spec: WeightSpec, mirror_dir: Path) -> Path | None:
    """Locate a raw checkpoint for `spec` inside `mirror_dir` (nested layout or flat directory)."""
    candidates: list[Path] = []
    if spec.raw_relpath:
        candidates.append(mirror_dir / spec.raw_relpath)
        candidates.append(mirror_dir / Path(spec.raw_relpath).name)
    else:
        candidates.append(mirror_dir / spec.target_relpath)
        candidates.append(mirror_dir / Path(spec.target_relpath).name)
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _stage_ready_target(spec: WeightSpec, mirror_dir: Path, target: Path) -> None:
    """Copy an already-packed weight artifact from `mirror_dir` into `target`."""
    src_target = mirror_dir / spec.target_relpath
    if src_target.resolve() == target.resolve():
        return
    if spec.is_dir:
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_target, target, dirs_exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = target.with_name(f".{target.name}.stage")
        try:
            shutil.copy2(src_target, tmp_p)
            os.replace(tmp_p, target)
        except Exception:
            tmp_p.unlink(missing_ok=True)
            raise
        if spec.packer == "af3_blob":
            src_meta = src_target.parent / ".source"
            if src_meta.is_file():
                shutil.copy2(src_meta, target.parent / ".source")
            else:
                (target.parent / ".source").write_text(spec.url, encoding="utf-8")


def setup_weights(
    *,
    engine: str = "all",
    artifacts: Sequence[str] | None = None,
    weights_dir: Path | str | None = None,
    include_optional: bool = False,
    download_only: bool = False,
    pack_only: bool = False,
    keep_raw: bool = True,
    force: bool = False,
    dry_run: bool = False,
    offline: bool | None = None,
    source_dir: Path | str | None = None,
    ca_bundle: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Download, stage, and/or pack model weights for one or more cuDesign engines."""
    if download_only and pack_only:
        raise ValueError("--download-only and --pack-only are mutually exclusive.")

    is_offline = bool(offline) if offline is not None else (
        _env_truthy("VPROT_OFFLINE") or _env_truthy("HF_HUB_OFFLINE")
    )
    raw_src_dir = source_dir if source_dir is not None else (
        os.environ.get("VPROT_WEIGHTS_SOURCE_DIR", "").strip() or None
    )
    mirror_dir: Path | None = None
    if raw_src_dir is not None:
        mirror_dir = Path(raw_src_dir).expanduser()
        if not mirror_dir.is_dir():
            raise FileNotFoundError(f"Weight staging directory does not exist: {mirror_dir}")

    wdir = default_weights_dir(weights_dir)
    specs = select_weights(engine=engine, artifacts=artifacts, include_optional=include_optional)
    actions: list[dict[str, Any]] = []
    printed_notice = False

    for spec in specs:
        status = inspect_weight(spec, wdir)
        target = wdir / spec.target_relpath
        raw = (wdir / spec.raw_relpath) if spec.raw_relpath else target
        local_src = (_repo_root() / spec.local_source) if spec.local_source else None

        if status["ready"] and not force and not download_only:
            actions.append(
                {
                    "id": spec.id,
                    "action": "skip_ready",
                    "target": str(target),
                    "detail": status["detail"],
                    "license": spec.license_note,
                    "license_url": spec.license_url,
                }
            )
            continue

        # 1. Stage pre-packed target directly from `mirror_dir` if available.
        if (
            mirror_dir is not None
            and not download_only
            and mirror_dir.resolve() != wdir.resolve()
            and inspect_weight(spec, mirror_dir)["ready"]
        ):
            src_ready = mirror_dir / spec.target_relpath
            plan_stage = {
                "id": spec.id,
                "action": "dry_run" if dry_run else "setup",
                "download": False,
                "url": None,
                "source_path": str(src_ready),
                "pack": False,
                "packer": "stage_ready",
                "target": str(target),
                "needs_torch": False,
                "license": spec.license_note,
                "license_url": spec.license_url,
            }
            if dry_run:
                actions.append(plan_stage)
                continue
            lic_suffix = f" ({spec.license_url})" if spec.license_url else ""
            print(f"[weights] Staging ready {spec.id} from {src_ready} -> {target}", flush=True)
            print(f"[weights] Upstream license for {spec.id}: {spec.license_note}{lic_suffix}", flush=True)
            _stage_ready_target(spec, mirror_dir, target)
            actions.append(plan_stage)
            continue

        # 2. Check vendored repo source or staged raw checkpoint in `mirror_dir`.
        use_local = local_src is not None and local_src.is_file()
        staged_raw = None if use_local or mirror_dir is None else _find_staged_raw(spec, mirror_dir)
        use_staged = staged_raw is not None and (not raw.is_file() or force or mirror_dir.resolve() != wdir.resolve())
        src_path = local_src if use_local else (staged_raw if (use_staged and staged_raw is not None) else raw)
        external_src = use_local or (use_staged and staged_raw is not None and staged_raw.resolve() != raw.resolve())

        is_cf_fetch = spec.packer == "colabfold_fetch"
        need_download = (not pack_only) and (not use_local) and (not use_staged) and (
            is_cf_fetch or force or not raw.is_file()
        )
        need_pack = (not download_only) or is_cf_fetch

        if is_offline and not dry_run:
            if is_cf_fetch:
                raise RuntimeError(
                    f"Offline mode active: cannot run network fetch-weights for '{spec.id}'. "
                    f"Pre-stage '{spec.target_relpath}' or pass --from-dir."
                )
            if need_download:
                raise RuntimeError(
                    f"Offline mode active: missing local checkpoint for '{spec.id}' at {raw} "
                    f"(upstream URL: {spec.url}). Pre-download with `vprot weights setup --download-only` "
                    "or stage via `--from-dir`."
                )

        plan = {
            "id": spec.id,
            "action": "dry_run" if dry_run else "setup",
            "download": need_download,
            "url": spec.url if need_download else None,
            "source_path": str(src_path),
            "pack": need_pack,
            "packer": spec.packer if need_pack else None,
            "target": str(target),
            "needs_torch": bool(need_pack and spec.needs_torch),
            "license": spec.license_note,
            "license_url": spec.license_url,
        }
        if dry_run:
            if is_offline and (need_download or is_cf_fetch):
                raise RuntimeError(
                    f"Offline mode active: '{spec.id}' would require downloading from {spec.url} "
                    f"(missing {raw})."
                )
            actions.append(plan)
            continue

        if not printed_notice:
            print(
                "[weights] Note: model weights are downloaded from upstream hosts and remain governed by "
                "their respective upstream licenses (not vProt's Apache-2.0 code license).",
                flush=True,
            )
            printed_notice = True

        lic_suffix = f" ({spec.license_url})" if spec.license_url else ""
        if is_cf_fetch:
            if pack_only:
                raise RuntimeError(f"'{spec.id}' uses colabfold-cuda fetch-weights; run `vprot weights setup` instead of `pack`.")
            print(
                f"[weights] Fetching {spec.id} (~{spec.approx_size_mb} MB) via colabfold-cuda fetch-weights\n"
                f"          Upstream license: {spec.license_note}{lic_suffix}",
                flush=True,
            )
            pack_weight(spec, target, target)
            actions.append(plan)
            continue

        if download_only and use_staged and staged_raw is not None and staged_raw.resolve() != raw.resolve():
            raw.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged_raw, raw)
            if spec.packer == "script_progen2":
                staged_cfg = staged_raw.parent / "config.json"
                if staged_cfg.is_file():
                    shutil.copy2(staged_cfg, raw.parent / "config.json")

        if need_download:
            print(
                f"[weights] Downloading {spec.id} (~{spec.approx_size_mb} MB) from {spec.url}\n"
                f"          Upstream license: {spec.license_note}{lic_suffix}",
                flush=True,
            )
            _download_file(spec.url, raw, ca_bundle=ca_bundle)

        if spec.packer == "script_progen2" and not pack_only:
            cfg_path = src_path.parent / "config.json"
            if force or not cfg_path.is_file():
                if is_offline:
                    raise RuntimeError(
                        f"Offline mode active: missing sibling config.json for '{spec.id}' at {cfg_path}."
                    )
                target_cfg = raw.parent / "config.json"
                cfg_url = spec.url.rsplit("/", 1)[0] + "/config.json"
                print(f"[weights] Downloading sibling config.json for {spec.id} from {cfg_url}", flush=True)
                _download_file(cfg_url, target_cfg, quiet=True, ca_bundle=ca_bundle)
                if src_path.parent.resolve() != raw.parent.resolve() and not raw.is_file():
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_path, raw)
                    src_path = raw
                    external_src = False

        if need_pack:
            if not need_download:
                print(f"[weights] Upstream license for {spec.id}: {spec.license_note}{lic_suffix}", flush=True)
            print(f"[weights] Packing {spec.id} ({src_path.name} -> {target})...", flush=True)
            pack_weight(spec, src_path, target)
            if not keep_raw and not external_src and raw.is_file() and raw.resolve() != target.resolve():
                raw.unlink(missing_ok=True)

        actions.append(plan)
    return actions


def weights_cli_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vprot weights",
        description="Inspect, download, and pack model weights for all vProt engines.",
    )
    sub = ap.add_subparsers(dest="subcmd")

    p_stat = sub.add_parser("status", help="List model weights and local readiness")
    p_stat.add_argument(
        "--engine",
        "-e",
        type=str,
        default="all",
        help=(
            "Filter by engine (vprot-rfantibody, vprot-boltzgen, vprot-bindcraft2, vprot-germinal, "
            "vprot-germinal-multi, vprot-mpnn, vprot-solublempnn, vprot-abmpnn, vprot-boltzif, "
            "vprot-relax, vprot-rf2, vprot-boltz2, vprot-af2, or all)"
        ),
    )
    p_stat.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory (default: weights/ or $VPROT_WEIGHTS_DIR)")
    p_stat.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    for name, help_text in (
        ("setup", "Download and pack weights into CUDW / .npz runtime layout"),
        ("pack", "Pack already-downloaded raw checkpoints without network access"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--engine", "-e", type=str, default="all", help="vProt engine ID (default: all)")
        p.add_argument("--artifact", "-a", nargs="+", default=None, help="Specific artifact IDs (e.g. abmpnn rf2_ab alphafold2)")
        p.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory")
        p.add_argument(
            "--from-dir",
            type=Path,
            default=None,
            help="Stage raw or pre-packed weights from a local mirror/cache directory before downloading",
        )
        p.add_argument("--include-optional", action="store_true", help="Also include optional weights (e.g. boltzgen1_adherence, boltzgen_mols)")
        if name == "setup":
            p.add_argument("--download-only", action="store_true", help="Only download raw checkpoints without packing")
            p.add_argument("--remove-raw", action="store_true", help="Delete downloaded raw .pt/.ckpt/.tar after packing")
            p.add_argument(
                "--offline",
                action="store_true",
                help="Forbid network access; fail fast unless weights are already present or staged via --from-dir",
            )
            p.add_argument(
                "--ca-bundle",
                type=Path,
                default=None,
                help="Custom PEM CA certificate file or directory for HTTPS downloads",
            )
        p.add_argument("--force", action="store_true", help="Re-download/re-pack even if target already exists")
        p.add_argument("--dry-run", action="store_true", help="Show planned actions without downloading or writing files")

    args = ap.parse_args(argv)
    if args.subcmd is None or args.subcmd == "status":
        eng = getattr(args, "engine", "all")
        wdir = getattr(args, "weights_dir", None)
        as_json = getattr(args, "as_json", False)
        try:
            rows = weights_status(engine=eng, weights_dir=wdir, include_optional=True)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if as_json:
            print(json.dumps(rows, indent=2))
            return 0
        print(f"vProt Weights ({default_weights_dir(wdir)}):")
        print("  Note: model weights remain under their upstream licenses (not vProt's Apache-2.0 code license).")
        for r in rows:
            tag = "READY  " if r["ready"] else ("RAW    " if r["raw_present"] else "MISSING")
            engs = ", ".join(r["engines"])
            lic = r.get("license", "")
            print(f"  [{tag}] {r['id']:20s} | {r['detail']:24s} | {lic:40s} | engines: {engs}")
        return 0

    try:
        cli_offline: bool | None = True if bool(getattr(args, "offline", False)) else None
        actions = setup_weights(
            engine=args.engine,
            artifacts=args.artifact,
            weights_dir=args.weights_dir,
            include_optional=args.include_optional,
            download_only=bool(getattr(args, "download_only", False)),
            pack_only=(args.subcmd == "pack"),
            keep_raw=not bool(getattr(args, "remove_raw", False)),
            force=args.force,
            dry_run=args.dry_run,
            offline=cli_offline,
            source_dir=getattr(args, "from_dir", None),
            ca_bundle=getattr(args, "ca_bundle", None),
        )
    except (ValueError, FileNotFoundError, ImportError, RuntimeError, urllib.error.URLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for act in actions:
        if act["action"] == "skip_ready":
            print(f"  [READY]   {act['id']:20s} -> {act['target']} ({act['detail']})")
        elif act["action"] == "dry_run":
            dl = f"download({act['url']})" if act["download"] else f"local({act['source_path']})"
            pk = f"pack({act['packer']})" if act["pack"] else "no-pack"
            lic = act.get("license", "")
            print(f"  [DRY-RUN] {act['id']:20s} | {lic} | {dl} -> {pk} -> {act['target']}")
        else:
            print(f"  [DONE]    {act['id']:20s} -> {act['target']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(weights_cli_main())
