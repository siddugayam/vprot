# Model Weights & Third-Party Licenses

`vProt` original code (`csrc/`, `vprot/` except where noted below, `benchmarks/`, `tests/`) is licensed under the **[Apache License 2.0](https://github.com/vbio-project/vprot/blob/main/LICENSE)**.

!!! important "Weights Are Never Bundled or Re-Licensed"
    **Model weights are never bundled, mirrored, or re-licensed by `vProt`.** Reimplementing inference kernels under Apache 2.0 does not alter or supersede any upstream weight license or third-party code restriction. `vprot weights setup` downloads checkpoints directly from each upstream project's official host, prints the upstream license before downloading, and packs them locally on your machine into `.cudw` format.

## Model Weights

| Model / Weights | Used By | Official Upstream Source | Weight License | Notes |
|---|---|---|---|---|
| **RFdiffusion_Ab** & **RF2_Ab** | `vprot-rfantibody`, `vprot-rf2` | [IPD / UW (`RFantibody`)](https://github.com/RosettaCommons/RFantibody/blob/main/LICENSE) | **MIT** | Upstream MIT license explicitly covers both code and weights |
| **ProteinMPNN** (`v_48_020`) & **SolubleMPNN** | `vprot-rfantibody`, `vprot-mpnn`, `vprot-solublempnn`, `vprot-boltzgen` | [ProteinMPNN](https://github.com/dauparas/ProteinMPNN/blob/main/LICENSE) / IPD | **MIT** | Permissive |
| **BoltzGen-1** (`diverse` / `adherence`), **BoltzIF**, `mols/` | `vprot-boltzgen`, `vprot-boltzif`, `vprot-mpnn` | [HuggingFace `boltzgen/boltzgen-1`](https://github.com/HannesStark/boltzgen/blob/main/LICENSE) | **MIT** | Permissive |
| **Boltz-2** *(optional refolding via `cf-af3 --model=boltz2`)* | `vprot-boltz2`, `vprot-boltzgen`, `vprot-germinal` | [Boltz (`jwohlwend/boltz`)](https://github.com/jwohlwend/boltz/blob/main/LICENSE) | **MIT** | Permissive |
| **AlphaFold 2** (`params_model_*.npz`) | `vprot-af2`, `vprot-af2ig`, `vprot-bindcraft2`, `vprot-germinal`, `vprot-germinal-multi` | [Google DeepMind AlphaFold 2](https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE) | **CC BY 4.0** | Attribution required |
| **AbMPNN** (`abmpnn.pkl`) | `vprot-abmpnn`, `vprot-germinal`, `vprot-germinal-multi`, `vprot-mpnn` | [OPIG / Zenodo `10.5281/zenodo.8164693`](https://doi.org/10.5281/zenodo.8164693) | **CC BY 4.0** | Attribution required |
| **ESM-C** (`300m` / `600m`) & **ESMFold2** (`ef2-fast-*`) | `vprot-esmc`, `vprot-esmfold2` | [EvolutionaryScale / Biohub (`esm`)](https://www.evolutionaryscale.ai/policies/cambrian-open-license-agreement) | **Cambrian Open License / MIT** | Open research & commercial use per Cambrian Open terms |
| **ESMC-6B** & **ESMFold2-Experimental** (`ef2inv`) | `vprot-ef2inv`, `vprot-esmfold2` (`ef2`, `ef2.1`) | [Biohub (`biohub/ESMC-6B`, `ESMFold2-*`)](https://biohub.org/acceptable-use-policy/) | **Biohub ESM Model Terms & AUP** | Requires end-user compliance with Biohub AUP |
| **ProGen2** (`small` / `medium` / `base` / `large` / `xlarge`) | `vprot-progen2` | [Salesforce Research (`progen`)](https://github.com/salesforce/progen/blob/main/progen2/LICENSE.txt) | **BSD 3-Clause** | Permissive |
| **ESM-IF1** (`esm_if1_gvp4_t16_142M_UR50`) | `vprot-esm-if1` | [Meta FAIR (`facebookresearch/esm`)](https://github.com/facebookresearch/esm/blob/main/LICENSE) | **MIT** | Permissive |
| **Caliby** (`caliby.ckpt`) | `vprot-caliby` | [ProteinDesignLab (`caliby`)](https://github.com/ProteinDesignLab/caliby/blob/main/LICENSE) | **MIT** | Permissive |
| **RFdiffusion v1** (`Base_ckpt`, `Complex_base_ckpt`) & **RFdiffusion3** (`rfd3_latest`) | `vprot-rfdiff1`, `vprot-rfd3`, `vprot-rf3` | [RosettaCommons / IPD (`RFdiffusion`, `foundry`)](https://github.com/RosettaCommons/foundry/blob/main/LICENSE.md) | **BSD 3-Clause** | Covers both code and model weights |
| **PXDesign** (`pxdesign_v0.1.0.pt`) & **Protenix-2** | `vprot-pxdesign`, `vprot-protenix2` | [ByteDance (`PXDesign`, `Protenix`)](https://github.com/bytedance/PXDesign/blob/main/LICENSE) | **Apache 2.0** | Permissive |
| **Genie 3** (`step=600000.ckpt`) | `vprot-genie3` | [AlQuraishi Lab (`aqlaboratory/genie3`)](https://github.com/aqlaboratory/genie3/blob/main/LICENSE) | **Apache 2.0** | Permissive |
| **Proteina-Complexa** (`complexa.ckpt`, `complexa_ae.ckpt`) | `vprot-complexa` | [NVIDIA BioNeMo (`NV-Proteina-Complexa`)](https://huggingface.co/nvidia/NV-Proteina-Complexa-Protein-Target-160M-v1/blob/main/LICENSE) | **NVIDIA Open Model License** | Code Apache 2.0; weights under NVIDIA Open Model License |
| **AtlasFold / AtlasFold-M** & **AtlasLM-3B** | `vprot-atlasfold` | [Seonghwan Seo (`atlasfold`)](https://github.com/SeonghwanSeo/atlasfold/blob/main/LICENSE) | **MIT** | Covers code, weights, and datasets |
| **Chai-1**, **OpenFold3 / OpenBind-0**, **IntelliFold-2**, **Mol-1**, **Helico** | `vprot-chai1`, `vprot-openfold3`, `vprot-openbind0`, `vprot-intellifold2`, `vprot-mol1`, `vprot-helico` | [`af3-any-model`](https://huggingface.co/sokrypton/af3-any-model) / upstream repos | **Apache 2.0** | Native `cf-af3` checkpoints |
| **OpenDDE** & **OpenDDE-v2** | `vprot-opendde`, `vprot-opendde2` | [Aureka / `af3-any-model`](https://huggingface.co/sokrypton/af3-any-model) | **OpenDDE-v2 Community License** | Hosted third-party service requires prior notice to Aureka |
| **Mosaic** *(multi-backend)* | `vprot-mosaic` | [Escalante Bio (`mosaic`)](https://github.com/escalante-bio/mosaic/blob/main/LICENSE) | **MIT** *(code)* + backend weights | Uses Boltz-2 (MIT), OpenFold3/Protenix-2 (Apache 2.0), or AF2 (CC BY 4.0) |
| **AlphaFold 3** *(optional; only if explicitly run via `cf-af3 --model=af3`)* | `vprot-af3` (`cf-af3`) | [Google DeepMind AF3](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) | **Non-Commercial Academic Only** | Not bundled; gated behind `--accept-model-terms=alphafold3` |
| **IgLM** *(optional; only if `--ablm-model iglm`)* | `vprot-germinal` | Johns Hopkins University | **Non-Commercial Academic Only** | Not bundled; `vProt` defaults to pure-NumPy `germline` (no IgLM / no PyRosetta) |

## Third-Party Code & Hosting Restrictions

- **BindCraft2** (`third_party/BindCraft2`): Governed by the **BindCraft2 Source-Available License (Hosting-Restricted)**. Free for internal academic and commercial use; offering BindCraft2 (e.g., via `vprot serve`) as a hosted/SaaS service to third parties requires a commercial hosting license from the University of Zurich / Pacesa Lab.
- **TurboCraft2** (`vprot/design/bindcraft2/async_stage.py`): Adapted from TurboCraft2 and governed by the **AriaxBio Source-Available License 1.0** (`LICENSES/AriaxBio-SAL-1.0.txt`).
- **Other submodules & upstream weights:** Submodules (`RFantibody`, `boltzgen`, `colabfold-cuda`, `colabfold-metal`, `germinal`, `germinal-multi`), optional runtime-loaded libraries (`cuequivariance-ops`), and model weights (including NVIDIA Open Model License for Proteina-Complexa, Biohub ESM Model Terms & AUP for `ef2inv`, and OpenDDE-v2 Community License) remain under their own respective licenses — see [`NOTICE`](https://github.com/vbio-project/vprot/blob/main/NOTICE) for full attribution.
