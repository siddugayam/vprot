"""Thin `vbio.arms` plugin adapter for vProt.

This module intentionally does NOT import `vbio`, keeping `vprot` 100% standalone
with zero circular dependencies. `vbio` discovers `get_arm` automatically via the
`[project.entry-points."vbio.arms"]` entry point in `pyproject.toml`.
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from vprot import __version__
from vprot.cli import _WAVE1_NATIVE_BINARIES, _build_run_parser, _run_serve_cli
from vprot.design.boltzgen.runner import find_colabfold_cuda_binary
from vprot.design.rfantibody.runner import find_native_binary, list_available_binaries
from vprot.hub import (
    _ENGINE_REGISTRY,
    list_engines as vprot_list_engines,
    normalize_engine_name as vprot_normalize_engine_name,
    run as vprot_run,
)
from vprot.runtime import detect_gpus
from vprot.serve.vram_manager import DEFAULT_MODEL_SPECS, resolve_model_name
from vprot.serve.workers import CF_AF3_MODEL_DIALECTS
from vprot.weights import (
    WEIGHT_REGISTRY,
    setup_weights as vprot_setup_weights,
    weights_status as vprot_weights_status,
)

# Official upstream reference metadata for `--upstream` passthrough mode.
# Licenses and URLs match `NOTICE` and `vprot/weights.py`.
UPSTREAM_SPECS: dict[str, dict[str, Any]] = {
    "vprot-rfantibody": {
        "engine": "vprot-rfantibody",
        "arm": "vprot",
        "repo_url": "https://github.com/RosettaCommons/RFantibody",
        "license": "MIT (RFantibody code & weights)",
        "license_url": "https://github.com/RosettaCommons/RFantibody/blob/main/LICENSE",
        "cli_command": ("rfdiffusion",),
        "python_module": "rfantibody",
        "install_hint": "Install upstream RosettaCommons/RFantibody in its dedicated environment.",
        "description": "Official RosettaCommons RFantibody reference pipeline",
    },
    "vprot-boltzgen": {
        "engine": "vprot-boltzgen",
        "arm": "vprot",
        "repo_url": "https://github.com/HannesStark/boltzgen",
        "license": "MIT (BoltzGen)",
        "license_url": "https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
        "cli_command": ("boltzgen",),
        "python_module": "boltzgen",
        "install_hint": "pip install boltzgen (see https://github.com/HannesStark/boltzgen)",
        "description": "Official BoltzGen reference implementation",
    },
    "vprot-bindcraft2": {
        "engine": "vprot-bindcraft2",
        "arm": "vprot",
        "repo_url": "https://github.com/PacesaLab/BindCraft2",
        "license": "BindCraft2 Source-Available License (Hosting-Restricted)",
        "license_url": "https://github.com/PacesaLab/BindCraft2/blob/main/LICENSE",
        "cli_command": ("bindcraft",),
        "python_module": "bindcraft",
        "install_hint": "Install upstream PacesaLab/BindCraft2 under its Source-Available License.",
        "description": "Official BindCraft2 reference implementation",
    },
    "vprot-germinal": {
        "engine": "vprot-germinal",
        "arm": "vprot",
        "repo_url": "https://github.com/SantiagoMille/germinal",
        "license": "Apache-2.0 (Germinal)",
        "license_url": "https://github.com/SantiagoMille/germinal/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "germinal",
        "install_hint": "Install upstream SantiagoMille/germinal.",
        "description": "Official Germinal antibody hallucination reference",
    },
    "vprot-germinal-multi": {
        "engine": "vprot-germinal-multi",
        "arm": "vprot",
        "repo_url": "https://github.com/twidatalla/germinal-multi",
        "license": "Apache-2.0 (Germinal-multi)",
        "license_url": "https://github.com/twidatalla/germinal-multi/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "germinal",
        "install_hint": "Install upstream twidatalla/germinal-multi.",
        "description": "Official Germinal-multi multi-target reference",
    },
    "vprot-mpnn": {
        "engine": "vprot-mpnn",
        "arm": "vprot",
        "repo_url": "https://github.com/dauparas/ProteinMPNN",
        "license": "MIT (ProteinMPNN)",
        "license_url": "https://github.com/dauparas/ProteinMPNN/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "protein_mpnn_run",
        "install_hint": "Clone https://github.com/dauparas/ProteinMPNN and run protein_mpnn_run.py.",
        "description": "Official ProteinMPNN reference implementation",
    },
    "vprot-solublempnn": {
        "engine": "vprot-solublempnn",
        "arm": "vprot",
        "repo_url": "https://github.com/dauparas/ProteinMPNN",
        "license": "MIT (ProteinMPNN)",
        "license_url": "https://github.com/dauparas/ProteinMPNN/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "protein_mpnn_run",
        "install_hint": "Clone https://github.com/dauparas/ProteinMPNN with soluble_model_weights.",
        "description": "Official SolubleMPNN reference implementation",
    },
    "vprot-abmpnn": {
        "engine": "vprot-abmpnn",
        "arm": "vprot",
        "repo_url": "https://github.com/SantiagoMille/germinal",
        "license": "CC BY 4.0 (OPIG AbMPNN, Zenodo 8164693)",
        "license_url": "https://doi.org/10.5281/zenodo.8164693",
        "cli_command": (),
        "python_module": "abmpnn",
        "install_hint": "Install upstream AbMPNN / ColabDesign reference.",
        "description": "Official AbMPNN reference implementation",
    },
    "vprot-boltzif": {
        "engine": "vprot-boltzif",
        "arm": "vprot",
        "repo_url": "https://github.com/HannesStark/boltzgen",
        "license": "MIT (BoltzGen)",
        "license_url": "https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
        "cli_command": ("boltzgen",),
        "python_module": "boltzgen",
        "install_hint": "pip install boltzgen",
        "description": "Official BoltzIF inverse folding reference",
    },
    "vprot-relax": {
        "engine": "vprot-relax",
        "arm": "vprot",
        "repo_url": "https://github.com/openmm/openmm",
        "license": "MIT (OpenMM Amber99SB reference)",
        "license_url": "https://github.com/openmm/openmm/blob/master/LICENSE.txt",
        "cli_command": (),
        "python_module": "openmm",
        "install_hint": "Install OpenMM (`conda install -c conda-forge openmm`).",
        "description": "Official OpenMM Amber99SB relaxation reference",
    },
    "vprot-rf2": {
        "engine": "vprot-rf2",
        "arm": "vprot",
        "repo_url": "https://github.com/RosettaCommons/RFantibody",
        "license": "MIT (RFantibody code & weights)",
        "license_url": "https://github.com/RosettaCommons/RFantibody/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "rfantibody",
        "install_hint": "Install upstream RosettaCommons/RFantibody.",
        "description": "Official RF2_Ab structure prediction reference",
    },
    "vprot-af2": {
        "engine": "vprot-af2",
        "arm": "vprot",
        "repo_url": "https://github.com/google-deepmind/alphafold",
        "license": "Apache-2.0 (AlphaFold 2 code) / CC BY 4.0 (weights)",
        "license_url": "https://github.com/google-deepmind/alphafold/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "alphafold",
        "install_hint": "Install upstream google-deepmind/alphafold or colabfold.",
        "description": "Official AlphaFold 2 reference implementation",
    },
    "vprot-boltz2": {
        "engine": "vprot-boltz2",
        "arm": "vprot",
        "repo_url": "https://github.com/jwohlwend/boltz",
        "license": "MIT (Boltz-2)",
        "license_url": "https://github.com/jwohlwend/boltz/blob/main/LICENSE",
        "cli_command": ("boltz",),
        "python_module": "boltz",
        "install_hint": "pip install boltz",
        "description": "Official Boltz-2 structure prediction reference",
    },
    "vprot-af3": {
        "engine": "vprot-af3",
        "arm": "vprot",
        "repo_url": "https://github.com/google-deepmind/alphafold3",
        "license": "AlphaFold 3 Terms of Use (Google DeepMind, academic non-commercial)",
        "license_url": "https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md",
        "cli_command": (),
        "python_module": "alphafold3",
        "install_hint": "Install upstream google-deepmind/alphafold3 under AlphaFold 3 Terms of Use.",
        "description": "Official AlphaFold 3 reference implementation",
    },
    "vprot-chai1": {
        "engine": "vprot-chai1",
        "arm": "vprot",
        "repo_url": "https://github.com/chaidiscovery/chai-lab",
        "license": "Apache-2.0 (Chai-1)",
        "license_url": "https://github.com/chaidiscovery/chai-lab/blob/main/LICENSE",
        "cli_command": ("chai-lab",),
        "python_module": "chai_lab",
        "install_hint": "pip install chai_lab",
        "description": "Official Chai-1 reference implementation",
    },
    "vprot-protenix2": {
        "engine": "vprot-protenix2",
        "arm": "vprot",
        "repo_url": "https://github.com/bytedance/Protenix",
        "license": "Apache-2.0 (ByteDance Protenix-2)",
        "license_url": "https://github.com/bytedance/Protenix/blob/main/LICENSE",
        "cli_command": ("protenix",),
        "python_module": "protenix",
        "install_hint": "pip install protenix",
        "description": "Official ByteDance Protenix reference implementation",
    },
    "vprot-openfold3": {
        "engine": "vprot-openfold3",
        "arm": "vprot",
        "repo_url": "https://github.com/aqlaboratory/openfold-3",
        "license": "Apache-2.0 (OpenFold3)",
        "license_url": "https://github.com/aqlaboratory/openfold-3/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "openfold3",
        "install_hint": "Install upstream aqlaboratory/openfold-3.",
        "description": "Official OpenFold3 reference implementation",
    },
    "vprot-rf3": {
        "engine": "vprot-rf3",
        "arm": "vprot",
        "repo_url": "https://github.com/RosettaCommons/foundry",
        "license": "BSD-3-Clause (RosettaCommons RF3)",
        "license_url": "https://github.com/RosettaCommons/foundry/blob/main/LICENSE.md",
        "cli_command": (),
        "python_module": "rfd3",
        "install_hint": "Install upstream RosettaCommons/foundry.",
        "description": "Official RoseTTAFold3 reference implementation",
    },
    "vprot-esmfold2": {
        "engine": "vprot-esmfold2",
        "arm": "vprot",
        "repo_url": "https://github.com/evolutionaryscale/esm",
        "license": "Cambrian Open License / MIT (Biohub ESMFold2)",
        "license_url": "https://www.evolutionaryscale.ai/policies/cambrian-open-license-agreement",
        "cli_command": (),
        "python_module": "esm",
        "install_hint": "pip install esm (under Cambrian Open License)",
        "description": "Official ESMFold2 reference implementation",
    },
    "vprot-esmc": {
        "engine": "vprot-esmc",
        "arm": "vprot",
        "repo_url": "https://github.com/evolutionaryscale/esm",
        "license": "Cambrian Open License (EvolutionaryScale ESM-C)",
        "license_url": "https://www.evolutionaryscale.ai/policies/cambrian-open-license-agreement",
        "cli_command": (),
        "python_module": "esm",
        "install_hint": "pip install esm (under Cambrian Open License)",
        "description": "Official EvolutionaryScale ESM-C reference implementation",
    },
    "vprot-progen2": {
        "engine": "vprot-progen2",
        "arm": "vprot",
        "repo_url": "https://github.com/salesforce/progen",
        "license": "BSD-3-Clause (Salesforce ProGen2)",
        "license_url": "https://github.com/salesforce/progen/blob/main/progen2/LICENSE.txt",
        "cli_command": (),
        "python_module": "progen2",
        "install_hint": "Install upstream salesforce/progen (progen2).",
        "description": "Official Salesforce ProGen2 reference implementation",
    },
    "vprot-esm-if1": {
        "engine": "vprot-esm-if1",
        "arm": "vprot",
        "repo_url": "https://github.com/facebookresearch/esm",
        "license": "MIT (Meta FAIR ESM-IF1)",
        "license_url": "https://github.com/facebookresearch/esm/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "esm",
        "install_hint": "pip install fair-esm",
        "description": "Official Meta FAIR ESM-IF1 reference implementation",
    },
    "vprot-caliby": {
        "engine": "vprot-caliby",
        "arm": "vprot",
        "repo_url": "https://github.com/ProteinDesignLab/caliby",
        "license": "MIT (ProteinDesignLab Caliby)",
        "license_url": "https://github.com/ProteinDesignLab/caliby/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "caliby",
        "install_hint": "Install upstream ProteinDesignLab/caliby.",
        "description": "Official Caliby inverse folding reference implementation",
    },
    "vprot-rfdiff1": {
        "engine": "vprot-rfdiff1",
        "arm": "vprot",
        "repo_url": "https://github.com/RosettaCommons/RFdiffusion",
        "license": "BSD-3-Clause (RosettaCommons RFdiffusion)",
        "license_url": "https://github.com/RosettaCommons/RFdiffusion/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "rfdiffusion",
        "install_hint": "Install upstream RosettaCommons/RFdiffusion.",
        "description": "Official RFdiffusion v1 reference implementation",
    },
    "vprot-rfd3": {
        "engine": "vprot-rfd3",
        "arm": "vprot",
        "repo_url": "https://github.com/RosettaCommons/foundry",
        "license": "BSD-3-Clause (RosettaCommons RFdiffusion3)",
        "license_url": "https://github.com/RosettaCommons/foundry/blob/main/LICENSE.md",
        "cli_command": (),
        "python_module": "rfd3",
        "install_hint": "Install upstream RosettaCommons/foundry.",
        "description": "Official RFdiffusion3 reference implementation",
    },
    "vprot-pxdesign": {
        "engine": "vprot-pxdesign",
        "arm": "vprot",
        "repo_url": "https://github.com/bytedance/PXDesign",
        "license": "Apache-2.0 (ByteDance PXDesign)",
        "license_url": "https://github.com/bytedance/PXDesign/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "pxdesign",
        "install_hint": "Install upstream bytedance/PXDesign.",
        "description": "Official ByteDance PXDesign reference implementation",
    },
    "vprot-atlasfold": {
        "engine": "vprot-atlasfold",
        "arm": "vprot",
        "repo_url": "https://github.com/SeonghwanSeo/atlasfold",
        "license": "MIT (AtlasFold)",
        "license_url": "https://github.com/SeonghwanSeo/atlasfold/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "atlasfold",
        "install_hint": "Install upstream SeonghwanSeo/atlasfold.",
        "description": "Official AtlasFold reference implementation",
    },
    "vprot-genie3": {
        "engine": "vprot-genie3",
        "arm": "vprot",
        "repo_url": "https://github.com/aqlaboratory/genie3",
        "license": "Apache-2.0 (Genie 3)",
        "license_url": "https://github.com/aqlaboratory/genie3/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "genie3",
        "install_hint": "Install upstream aqlaboratory/genie3.",
        "description": "Official Genie 3 reference implementation",
    },
    "vprot-complexa": {
        "engine": "vprot-complexa",
        "arm": "vprot",
        "repo_url": "https://github.com/NVIDIA-BioNeMo/Proteina-Complexa",
        "license": "NVIDIA Open Model License Agreement (Proteina-Complexa)",
        "license_url": "https://huggingface.co/nvidia/NV-Proteina-Complexa-Protein-Target-160M-v1/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "proteina_complexa",
        "install_hint": "Install upstream NVIDIA-BioNeMo/Proteina-Complexa.",
        "description": "Official Proteina-Complexa reference implementation",
    },
    "vprot-ef2inv": {
        "engine": "vprot-ef2inv",
        "arm": "vprot",
        "repo_url": "https://github.com/Biohub/esm",
        "license": "Biohub ESM Model Terms & AUP (ESMFold2-Experimental-Fast)",
        "license_url": "https://biohub.org/acceptable-use-policy/",
        "cli_command": (),
        "python_module": "esm",
        "install_hint": "Install upstream Biohub/esm under Biohub ESM Model Terms & AUP.",
        "description": "Official Biohub ESMFold2 binder hallucination reference",
    },
    "vprot-mosaic": {
        "engine": "vprot-mosaic",
        "arm": "vprot",
        "repo_url": "https://github.com/escalante-bio/mosaic",
        "license": "MIT (Mosaic)",
        "license_url": "https://github.com/escalante-bio/mosaic/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "mosaic",
        "install_hint": "Install upstream escalante-bio/mosaic.",
        "description": "Official Escalante Bio Mosaic reference implementation",
    },
    "vprot-af2ig": {
        "engine": "vprot-af2ig",
        "arm": "vprot",
        "repo_url": "https://github.com/nrbennet/dl_binder_design",
        "license": "MIT (dl_binder_design) / CC BY 4.0 (AlphaFold 2 weights)",
        "license_url": "https://github.com/nrbennet/dl_binder_design/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "af2_initial_guess",
        "install_hint": "Install upstream nrbennet/dl_binder_design.",
        "description": "Official AF2 Initial Guess binder scoring reference implementation",
    },
    "vprot-openbind0": {
        "engine": "vprot-openbind0",
        "arm": "vprot",
        "repo_url": "https://github.com/aqlaboratory/openfold-3",
        "license": "Apache-2.0 (OpenFold3 / OpenBind-0)",
        "license_url": "https://github.com/aqlaboratory/openfold-3/blob/main/LICENSE",
        "cli_command": (),
        "python_module": "openfold3",
        "install_hint": "Install upstream aqlaboratory/openfold-3.",
        "description": "Official OpenBind-0 / OpenFold3 reference implementation",
    },
    "vprot-opendde": {
        "engine": "vprot-opendde",
        "arm": "vprot",
        "repo_url": "https://huggingface.co/sokrypton/af3-any-model",
        "license": "OpenDDE License (via af3-any-model)",
        "license_url": "https://huggingface.co/sokrypton/af3-any-model",
        "cli_command": (),
        "python_module": None,
        "install_hint": "Use upstream OpenDDE release under the OpenDDE License.",
        "description": "OpenDDE structure prediction reference",
    },
    "vprot-opendde2": {
        "engine": "vprot-opendde2",
        "arm": "vprot",
        "repo_url": "https://huggingface.co/sokrypton/af3-any-model",
        "license": "OpenDDE-v2 Community License (Aureka)",
        "license_url": "https://huggingface.co/sokrypton/af3-any-model",
        "cli_command": (),
        "python_module": None,
        "install_hint": "Use upstream OpenDDE-v2 release under the Aureka Community License.",
        "description": "OpenDDE-v2 structure prediction reference",
    },
    "vprot-intellifold2": {
        "engine": "vprot-intellifold2",
        "arm": "vprot",
        "repo_url": "https://huggingface.co/sokrypton/af3-any-model",
        "license": "Apache-2.0 (IntelliFold-2)",
        "license_url": "https://huggingface.co/sokrypton/af3-any-model",
        "cli_command": (),
        "python_module": "intellifold",
        "install_hint": "Install upstream IntelliFold-2.",
        "description": "Official IntelliFold-2 structure prediction reference",
    },
    "vprot-mol1": {
        "engine": "vprot-mol1",
        "arm": "vprot",
        "repo_url": "https://huggingface.co/sokrypton/af3-any-model",
        "license": "Apache-2.0 (Molence Bio Mol-1)",
        "license_url": "https://huggingface.co/sokrypton/af3-any-model",
        "cli_command": (),
        "python_module": None,
        "install_hint": "Install upstream Molence Bio Mol-1.",
        "description": "Official Mol-1 structure prediction reference",
    },
    "vprot-helico": {
        "engine": "vprot-helico",
        "arm": "vprot",
        "repo_url": "https://huggingface.co/sokrypton/af3-any-model",
        "license": "Apache-2.0 (Open-Athena Helico)",
        "license_url": "https://huggingface.co/sokrypton/af3-any-model",
        "cli_command": (),
        "python_module": "helico",
        "install_hint": "Install upstream Open-Athena Helico.",
        "description": "Official Helico contact-conditioned structure prediction reference",
    },
}

_NATIVE_EXTENSION_MODULES: tuple[str, ...] = (
    "vprot.design.bindcraft2._core",
    "vprot.design.af2ig._core_af2ig",
    "vprot.design.mosaic._core",
)


def _has_extension_module(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False

_FAMILY_MODALITIES: dict[str, tuple[str, ...]] = {
    "fold": ("protein", "structure-prediction"),
    "embed": ("protein", "plm", "embedding"),
    "inverse-fold": ("protein", "inverse-folding"),
    "design": ("protein", "design"),
    "relax": ("protein", "relaxation"),
}


def _probe_serve_model_binary(model_name: str) -> dict[str, bool]:
    if model_name in CF_AF3_MODEL_DIALECTS:
        return {"cf-af3": find_colabfold_cuda_binary("cf-af3") is not None}
    if model_name == "vprot-esmfold2":
        return {"cf-ef2": find_colabfold_cuda_binary("cf-ef2") is not None}
    if model_name == "vprot-af2ig":
        return {"vprot.design.af2ig._core_af2ig": _has_extension_module("vprot.design.af2ig._core_af2ig")}
    return {model_name: find_native_binary(model_name) is not None}


def _probe_model_weights_ready(model_name: str, weights_dir: Path | None) -> dict[str, bool]:
    relevant = [w for w in WEIGHT_REGISTRY if model_name in w.required_for]
    if not relevant:
        return {}
    rows = {r["id"]: bool(r["ready"]) for r in vprot_weights_status(engine=model_name, weights_dir=weights_dir, include_optional=False)}
    return {w.id: rows.get(w.id, False) for w in relevant}


def _resolve_upstream_command(spec: dict[str, Any], extra_args: list[str]) -> tuple[list[str], bool]:
    cli_cmd = tuple(spec.get("cli_command") or ())
    py_mod = spec.get("python_module")

    if cli_cmd:
        resolved_bin = shutil.which(cli_cmd[0])
        if resolved_bin is not None:
            return [resolved_bin, *cli_cmd[1:], *extra_args], True

    if py_mod:
        try:
            mod_spec = importlib.util.find_spec(str(py_mod))
        except Exception:
            mod_spec = None
        if mod_spec is not None:
            return [sys.executable, "-m", str(py_mod), *extra_args], True

    fallback_cmd = (
        [*cli_cmd, *extra_args]
        if cli_cmd
        else [sys.executable, "-m", str(py_mod or spec["engine"]), *extra_args]
    )
    return fallback_cmd, False


class VProtArm:
    """Thin `vbio.arms` adapter exposing vProt to the vBio central Hub."""

    name: str = "vprot"
    version: str = __version__
    api_version: int = 1
    description: str = (
        "Native C++/CUDA & Apple Silicon Metal protein inference, design, folding, "
        "inverse folding, pLM, and relaxation engines"
    )
    modalities: tuple[str, ...] = ("protein", "antibody", "nanobody", "peptide", "all-atom")
    homepage: str = "https://github.com/vbio-project/vprot"

    def upstream_specs(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in UPSTREAM_SPECS.items()}

    def engine_schemas(self) -> dict[str, dict[str, Any]]:
        """Return JSON Schema parameter specs for vProt hub engines (used by `vbio schema` and `vbio mcp`)."""
        return {
            "vprot-rfantibody": {
                "type": "object",
                "required": ["target", "framework", "design_loops"],
                "properties": {
                    "target": {"type": "string", "description": "Target antigen PDB path."},
                    "framework": {"type": "string", "description": "Antibody/nanobody HLT framework PDB path."},
                    "design_loops": {"type": "string", "description": "CDR loop lengths (e.g. 'H1:7,H2:6,H3:5-13')."},
                    "hotspots": {"type": "string", "description": "Target hotspot residues (e.g. 'T305,T456')."},
                    "num_designs": {"type": "integer", "default": 1},
                    "seqs_per_design": {"type": "integer", "default": 2},
                    "steps": {"type": "integer", "default": 50},
                    "recycles": {"type": "integer", "default": 10},
                    "temp": {"type": "number", "default": 0.1},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-boltzgen": {
                "type": "object",
                "properties": {
                    "fixture": {"type": "string", "description": "Pre-featurized BoltzGen fixture directory."},
                    "yaml_path": {"type": "string", "description": "BoltzGen design YAML file path."},
                    "mols_dir": {"type": "string", "description": "BoltzGen CCD mols directory (for yaml_path)."},
                    "num_designs": {"type": "integer", "default": 4},
                    "batch_size": {"type": "integer", "default": 4},
                    "seqs_per_design": {"type": "integer", "default": 4},
                    "steps": {"type": "integer", "default": 500},
                    "recycles": {"type": "integer", "default": 3},
                    "refold": {"type": "boolean", "default": False},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-bindcraft2": {
                "type": "object",
                "required": ["settings"],
                "properties": {
                    "settings": {"type": "string", "description": "BindCraft2 campaign settings JSON path."},
                    "num_designs": {"type": "integer"},
                    "seed": {"type": "integer"},
                },
            },
            "vprot-germinal": {
                "type": "object",
                "required": ["target", "framework"],
                "properties": {
                    "target": {"type": "string", "description": "Target antigen PDB path."},
                    "framework": {"type": "string", "description": "Antibody framework PDB path."},
                    "preset": {"type": "string", "enum": ["vhh", "scfv"], "default": "vhh"},
                    "hotspots": {"type": "string"},
                    "num_designs": {"type": "integer", "default": 2},
                    "refold_backend": {"type": "string", "enum": ["af2", "boltz2"], "default": "af2"},
                    "relax": {"type": "boolean", "default": True},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-germinal-multi": {
                "type": "object",
                "required": ["targets", "framework"],
                "properties": {
                    "targets": {"type": "array", "items": {"type": "string"}, "description": "Two or more target antigen PDB paths."},
                    "framework": {"type": "string", "description": "Antibody framework PDB path."},
                    "preset": {"type": "string", "enum": ["vhh", "scfv"], "default": "scfv"},
                    "num_designs": {"type": "integer", "default": 2},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-mpnn": {
                "type": "object",
                "required": ["pdb"],
                "properties": {
                    "pdb": {"type": "string", "description": "Input backbone PDB path."},
                    "num_seqs": {"type": "integer", "default": 8},
                    "temp": {"type": "number", "default": 0.1},
                    "omit": {"type": "string", "default": "CX"},
                    "chains_to_design": {"type": "string"},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-solublempnn": {
                "type": "object",
                "required": ["pdb"],
                "properties": {
                    "pdb": {"type": "string", "description": "Input backbone PDB path."},
                    "num_seqs": {"type": "integer", "default": 8},
                    "temp": {"type": "number", "default": 0.1},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-abmpnn": {
                "type": "object",
                "properties": {
                    "pdb": {"type": "string", "description": "Single-state input PDB path."},
                    "pdbs": {"type": "array", "items": {"type": "string"}, "description": "Multi-state input PDB paths."},
                    "design_positions": {"type": "string", "description": "1-based binder positions/ranges (e.g. '26-36,54-61')."},
                    "binder_chain": {"type": "string", "default": "B"},
                    "num_seqs": {"type": "integer", "default": 8},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-boltzif": {
                "type": "object",
                "required": ["fixture"],
                "properties": {
                    "fixture": {"type": "string", "description": "BoltzGen/BoltzIF fixture directory."},
                    "num_seqs": {"type": "integer", "default": 4},
                    "temp": {"type": "number", "default": 0.1},
                    "greedy": {"type": "boolean", "default": False},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-relax": {
                "type": "object",
                "required": ["pdb"],
                "properties": {
                    "pdb": {"type": "string", "description": "Input complex PDB path."},
                    "out_pdb": {"type": "string", "description": "Output relaxed PDB path."},
                    "n_relax": {"type": "integer", "default": 1},
                    "score": {"type": "boolean", "default": False},
                    "compute_amber_dE": {"type": "boolean", "default": False},
                    "seed": {"type": "integer", "default": 0},
                },
            },
            "vprot-rf2": {
                "type": "object",
                "required": ["pdb"],
                "properties": {
                    "pdb": {"type": "string", "description": "Input HLT PDB path."},
                    "out_pdb": {"type": "string", "description": "Output predicted PDB path."},
                    "recycles": {"type": "integer", "default": 10},
                },
            },
            "vprot-af2": {
                "type": "object",
                "required": ["sequences"],
                "properties": {
                    "sequences": {"type": "array", "items": {"type": "string"}, "description": "Protein chain sequences."},
                    "checkpoint": {"type": "string"},
                    "recycles": {"type": "integer", "default": 3},
                },
            },
            "vprot-boltz2": {
                "type": "object",
                "required": ["sequences"],
                "properties": {
                    "sequences": {"type": "array", "items": {"type": "object"}, "description": "Chain dicts or protein sequences."},
                    "recycles": {"type": "integer", "default": 3},
                    "samples": {"type": "integer", "default": 1},
                    "steps": {"type": "integer", "default": 200},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            **{
                cf_model: {
                    "type": "object",
                    "required": ["sequences"],
                    "properties": {
                        "sequences": {"type": "array", "items": {"type": "object"}, "description": "Chain dicts or protein sequences."},
                        "recycles": {"type": "integer", "default": 3},
                        "samples": {"type": "integer", "default": 1},
                        "steps": {"type": "integer", "default": 200},
                        "seed": {"type": "integer", "default": 42},
                    },
                }
                for cf_model in (
                    "vprot-af3",
                    "vprot-chai1",
                    "vprot-protenix2",
                    "vprot-openfold3",
                    "vprot-rf3",
                    "vprot-openbind0",
                    "vprot-opendde",
                    "vprot-opendde2",
                    "vprot-intellifold2",
                    "vprot-mol1",
                    "vprot-helico",
                    "vprot-esmfold2",
                )
            },
            "vprot-esmc": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["embed", "score"], "default": "embed"},
                    "sequence": {"type": "string", "description": "Single protein sequence."},
                    "sequences": {"type": "array", "items": {"type": "string"}, "description": "Batch of protein sequences."},
                    "pool": {"type": "string", "enum": ["mean", "cls", "last", "none"], "default": "mean"},
                    "layer": {"type": "integer", "default": -1},
                },
            },
            "vprot-progen2": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["embed", "score", "generate"], "default": "embed"},
                    "sequence": {"type": "string", "description": "Single protein sequence (embed/score)."},
                    "sequences": {"type": "array", "items": {"type": "string"}, "description": "Batch of protein sequences."},
                    "prompt": {"type": "string", "default": "1", "description": "Generation prompt (op='generate')."},
                    "max_new_tokens": {"type": "integer", "default": 128},
                    "num_samples": {"type": "integer", "default": 1},
                    "temperature": {"type": "number", "default": 1.0},
                    "top_p": {"type": "number", "default": 0.95},
                    "top_k": {"type": "integer", "default": 0},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-esm-if1": {
                "type": "object",
                "properties": {
                    "pdb": {"type": "string", "description": "Inline backbone PDB text."},
                    "pdb_path": {"type": "string", "description": "Input backbone PDB path."},
                    "num_seqs": {"type": "integer", "default": 8},
                    "temp": {"type": "number", "default": 0.1},
                    "chains_to_design": {"type": "string"},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-caliby": {
                "type": "object",
                "properties": {
                    "pdb": {"type": "string", "description": "Inline backbone PDB text."},
                    "pdb_path": {"type": "string", "description": "Input backbone PDB path."},
                    "num_seqs": {"type": "integer", "default": 8},
                    "temp": {"type": "number", "default": 0.1},
                    "chains_to_design": {"type": "string"},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-rfdiff1": {
                "type": "object",
                "required": ["contig"],
                "properties": {
                    "contig": {"type": "string", "description": "RFdiffusion contig specification (e.g. '100-100' or 'A1-100/0 70-100')."},
                    "pdb_path": {"type": "string", "description": "Optional target/motif PDB path."},
                    "hotspots": {"type": "string", "description": "Optional target hotspot residues."},
                    "num_designs": {"type": "integer", "default": 1},
                    "steps": {"type": "integer", "default": 50},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-af2ig": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["score", "fold"], "default": "score"},
                    "pdb": {"type": "string", "description": "Inline binder-target complex PDB text."},
                    "pdb_path": {"type": "string", "description": "Input binder-target complex PDB path."},
                    "binder_chain": {"type": "string"},
                    "target_chain": {"type": "string"},
                    "recycles": {"type": "integer", "default": 3},
                    "use_initial_guess": {"type": "boolean", "default": True},
                },
            },
            "vprot-pxdesign": {
                "type": "object",
                "properties": {
                    "target_pdb": {"type": "string", "description": "Target structure PDB path."},
                    "binder_length": {"type": "integer", "description": "Binder residue count."},
                    "fixture_dir": {"type": "string", "description": "Pre-featurized PXDesign fixture directory."},
                    "hotspots": {"type": "string"},
                    "num_designs": {"type": "integer", "default": 1},
                    "batch_size": {"type": "integer", "default": 1},
                    "steps": {"type": "integer", "default": 400},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-atlasfold": {
                "type": "object",
                "properties": {
                    "sequence": {"type": "string", "description": "Single monomer protein sequence."},
                    "sequences": {"type": "array", "items": {"type": "string"}, "description": "Monomer or multimer chain sequences."},
                    "recycles": {"type": "integer", "default": 3},
                    "samples": {"type": "integer", "default": 1},
                    "steps": {"type": "integer", "default": 200},
                    "return_pae": {"type": "boolean", "default": False},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-genie3": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["uncond", "motif", "binder"], "default": "uncond"},
                    "length": {"type": "integer", "default": 100},
                    "target_pdb": {"type": "string"},
                    "hotspots": {"type": "string"},
                    "n_designs": {"type": "integer", "default": 1},
                    "steps": {"type": "integer", "default": 100},
                    "sampler": {"type": "string", "enum": ["ddim", "ddpm"], "default": "ddim"},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-rfd3": {
                "type": "object",
                "properties": {
                    "contig": {"type": "string", "description": "RFdiffusion3 contig specification."},
                    "input_pdb": {"type": "string", "description": "Input target/motif PDB path."},
                    "spec_json": {"type": "string", "description": "RFdiffusion3 JSON design specification."},
                    "fixture_dir": {"type": "string"},
                    "hotspots": {"type": "string"},
                    "n_designs": {"type": "integer", "default": 1},
                    "steps": {"type": "integer", "default": 100},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-complexa": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["design", "decode"], "default": "design"},
                    "target_pdb": {"type": "string", "description": "Target structure PDB path."},
                    "binder_length": {"type": "integer", "default": 80},
                    "hotspots": {"type": "string"},
                    "n_designs": {"type": "integer", "default": 1},
                    "batch_size": {"type": "integer", "default": 1},
                    "steps": {"type": "integer", "default": 400},
                    "seed": {"type": "integer", "default": 42},
                },
            },
            "vprot-ef2inv": {
                "type": "object",
                "required": ["target_sequence"],
                "properties": {
                    "target_sequence": {"type": "string", "description": "Target protein amino-acid sequence."},
                    "binder_len": {"type": "integer", "default": 80},
                    "hotspots": {"type": "string"},
                    "steps": {"type": "integer", "default": 150},
                    "lr": {"type": "number", "default": 0.1},
                    "lm_passes": {"type": "integer", "default": 4},
                    "seed": {"type": "integer", "default": 0},
                },
            },
            "vprot-mosaic": {
                "type": "object",
                "required": ["target_sequence"],
                "properties": {
                    "target_sequence": {"type": "string", "description": "Target protein amino-acid sequence."},
                    "binder_length": {"type": "integer", "default": 80},
                    "epitope": {"type": "string"},
                    "steps": {"type": "integer", "default": 75},
                    "steps2": {"type": "integer", "default": 50},
                    "recycles": {"type": "integer", "default": 1},
                    "seed": {"type": "integer", "default": 0},
                },
            },
        }

    def normalize_engine(self, engine: str) -> str:
        key = engine.strip().lower()
        try:
            return vprot_normalize_engine_name(key)
        except ValueError as exc:
            try:
                return resolve_model_name(key)
            except KeyError:
                prefixed = f"vprot-{key}"
                if prefixed in DEFAULT_MODEL_SPECS:
                    return prefixed
                raise exc

    def list_engines(self, *, weights_dir: Path | None = None) -> dict[str, dict[str, Any]]:
        hub_engines = vprot_list_engines(weights_dir=weights_dir)
        out: dict[str, dict[str, Any]] = {}

        for name, info in hub_engines.items():
            entry = dict(info)
            modes = list(entry.get("precision_modes", ("fast", "exact")))
            if name in UPSTREAM_SPECS and "upstream" not in modes:
                modes.append("upstream")
            entry["modes"] = modes
            entry["interfaces"] = ["run", "serve", "cli"]
            if name in UPSTREAM_SPECS:
                entry["upstream"] = dict(UPSTREAM_SPECS[name])
            out[name] = entry

        # Also surface v0.3 serve/CLI models from DEFAULT_MODEL_SPECS not yet in vprot.hub
        for model_name, spec in DEFAULT_MODEL_SPECS.items():
            if model_name in out:
                continue
            bins = _probe_serve_model_binary(model_name)
            weights = _probe_model_weights_ready(model_name, weights_dir)
            bins_ok = all(bins.values()) if bins else False
            weights_ok = all(weights.values()) if weights else True
            modes = ["fast", "exact"]
            if model_name in UPSTREAM_SPECS:
                modes.append("upstream")
            aliases = list(spec.aliases)
            short = model_name.removeprefix("vprot-")
            if short != model_name and short not in aliases:
                aliases.append(short)
            entry = {
                "aliases": aliases,
                "description": spec.description,
                "modalities": list(_FAMILY_MODALITIES.get(spec.family, ("protein", spec.family))),
                "precision_modes": ["fast", "exact"],
                "modes": modes,
                "interfaces": ["serve", "cli"],
                "ready": bool(bins_ok and weights_ok),
                "binaries": bins,
                "weights": weights,
            }
            if model_name in UPSTREAM_SPECS:
                entry["upstream"] = dict(UPSTREAM_SPECS[model_name])
            out[model_name] = entry

        return out

    def parse_run_args(self, argv: list[str]) -> tuple[dict[str, Any], list[str]]:
        """Parse vProt-specific `run` CLI arguments using `vprot.cli._build_run_parser()`."""
        ap = _build_run_parser()
        args = ap.parse_args(argv)
        skip = {"engine", "config", "out_dir", "weights_dir", "fast", "exact", "dry_run", "no_cuda_graph", "no_relax"}
        kwargs: dict[str, Any] = {}
        for k, v in vars(args).items():
            if k in skip or v is None:
                continue
            kwargs[k] = v
        if args.no_cuda_graph:
            kwargs["use_cuda_graph"] = False
        if args.no_relax:
            kwargs["relax"] = False
        return kwargs, []

    def run(
        self,
        engine: str,
        *,
        out_dir: Path,
        mode: str = "fast",
        weights_dir: Path | None = None,
        dry_run: bool = False,
        accept_license: bool = False,
        **kwargs: Any,
    ) -> Any:
        canonical = self.normalize_engine(engine)
        mode_key = mode.strip().lower()

        if mode_key == "upstream":
            return self._run_upstream(
                canonical,
                out_dir=Path(out_dir),
                dry_run=dry_run,
                extra_args=list(kwargs.pop("extra_args", []) or []),
            )

        if canonical not in _ENGINE_REGISTRY:
            raise ValueError(
                f"Engine {canonical!r} is available via `vbio serve --arm vprot` or `vprot fold`/`vprot embed`/`vprot {canonical.removeprefix('vprot-')}`, "
                "and is not yet wired to one-shot `vprot.hub.run()`."
            )

        return vprot_run(
            canonical,
            out_dir=Path(out_dir),
            precision=mode_key,
            weights_dir=Path(weights_dir) if weights_dir is not None else None,
            dry_run=dry_run,
            **kwargs,
        )

    def _run_upstream(
        self,
        engine: str,
        *,
        out_dir: Path,
        dry_run: bool,
        extra_args: list[str],
    ) -> dict[str, Any]:
        spec = UPSTREAM_SPECS.get(engine)
        if spec is None:
            raise ValueError(f"No upstream reference specification registered for {engine!r}.")

        cmd, installed = _resolve_upstream_command(spec, extra_args)
        if dry_run:
            return {
                "arm": self.name,
                "engine": engine,
                "mode": "upstream",
                "out_dir": str(out_dir),
                "exit_code": 0,
                "elapsed_sec": 0.0,
                "command": cmd,
                "dry_run": True,
                "artifacts": {},
                "candidates": [],
                "metadata": {
                    "upstream": dict(spec),
                    "upstream_installed": installed,
                },
            }

        if not installed:
            raise FileNotFoundError(
                f"Upstream reference tool for {engine!r} is not installed in this environment.\n"
                f"  Upstream repository: {spec['repo_url']}\n"
                f"  Upstream license:    {spec['license']} ({spec.get('license_url', '')})\n"
                f"  Install hint:        {spec.get('install_hint', '')}"
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, check=False)
        elapsed = time.perf_counter() - t0
        return {
            "arm": self.name,
            "engine": engine,
            "mode": "upstream",
            "out_dir": str(out_dir),
            "exit_code": int(proc.returncode),
            "elapsed_sec": elapsed,
            "command": cmd,
            "dry_run": False,
            "artifacts": {},
            "candidates": [],
            "metadata": {
                "upstream": dict(spec),
                "upstream_installed": True,
            },
        }

    def weights_status(
        self,
        *,
        engine: str = "all",
        weights_dir: Path | None = None,
        include_optional: bool = True,
    ) -> list[dict[str, Any]]:
        return vprot_weights_status(
            engine=engine,
            weights_dir=weights_dir,
            include_optional=include_optional,
        )

    def setup_weights(
        self,
        *,
        engine: str = "all",
        artifacts: Sequence[str] | None = None,
        weights_dir: Path | None = None,
        include_optional: bool = False,
        download_only: bool = False,
        pack_only: bool = False,
        keep_raw: bool = True,
        force: bool = False,
        dry_run: bool = False,
        accept_license: bool = False,
    ) -> list[dict[str, Any]]:
        return vprot_setup_weights(
            engine=engine,
            artifacts=artifacts,
            weights_dir=weights_dir,
            include_optional=include_optional,
            download_only=download_only,
            pack_only=pack_only,
            keep_raw=keep_raw,
            force=force,
            dry_run=dry_run,
        )

    def serve_cli(self, argv: list[str]) -> int:
        return int(_run_serve_cli(argv))

    def info(self) -> dict[str, Any]:
        bins = list_available_binaries()
        found = [k for k, v in bins.items() if v is not None]
        for w1_bin in _WAVE1_NATIVE_BINARIES:
            if w1_bin not in found and find_native_binary(w1_bin) is not None:
                found.append(w1_bin)
        for cf_name in ("cf-af3", "cf-af2", "cf-ef2"):
            if find_colabfold_cuda_binary(cf_name) is not None:
                found.append(cf_name)
        extensions = [mod for mod in _NATIVE_EXTENSION_MODULES if _has_extension_module(mod)]
        return {
            "version": self.version,
            "native_binaries": found,
            "native_extensions": extensions,
            "gpu_count": len(detect_gpus()),
        }


_SINGLETON_ARM: VProtArm | None = None


def get_arm() -> VProtArm:
    """Entry-point factory registered under `[project.entry-points."vbio.arms"]`."""
    global _SINGLETON_ARM
    if _SINGLETON_ARM is None:
        _SINGLETON_ARM = VProtArm()
    return _SINGLETON_ARM
