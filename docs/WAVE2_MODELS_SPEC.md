# `vProt` Wave 2 Models — Engineering & Implementation Specification

> **Status:** Implementation-ready design specification (verified against upstream repositories and `anthropics/uplifting-biomolecular-modeling` @ `b25de51`, bioRxiv [`10.64898/2026.11.29.770035`](https://doi.org/10.64898/2026.11.29.770035)).
> **Scope:** The remaining **7 protein structure prediction, structure generation, and differentiable binder hallucination engines** needed to reach full native C++/CUDA parity across Anthropic's biomolecular modeling suite, following Wave 1 (`cf-af3` 9-dialect wiring, `cf-ef2`, `vprot-esmc`, `vprot-progen2`, `vprot-esm-if1`, `vprot-caliby`, `vprot-rfdiff1`, `vprot-af2ig`).

---

## 1. Executive Summary & Cross-Engine Reuse Matrix

Every Wave 2 engine inherits the mandatory `vbio` / `vProt` engineering contract:
1. **Two-Mode Precision Contract:** Default `--fast` (BF16/FP16 Tensor Cores, fused TriMul/FlashPairAttn/SwiGLU epilogues, whole-step CUDA Graphs) paired with opt-in `--exact` (strict IEEE FP32 `CUBLAS_PEDANTIC_MATH`, zero nondeterministic atomics, lossless oracle parity against upstream PyTorch/JAX).
2. **Unified Memory & Serving Stack:** Self-describing `CUDW` v1 16-byte-aligned weight slabs (`csrc/common/cudw_reader.hpp`), growable CUDA VMM virtualized scratch arenas (`csrc/cuda/common/vmm_arena.cuh`), `LruGraphPool` (`csrc/cuda/common/graph_pool.cuh`), native PDB/`.qv` I/O (`csrc/common/pdb_quiver.hpp`), and resident JSON-over-stdio `--serve` daemons (`csrc/common/serve_ipc.hpp`).
3. **Multi-Arch Fatbins:** CUDA 12.9+ targeting `sm_80;89;90;120;121` (Ampere A100, Ada L40S, Hopper H100/H200, Blackwell RTX PRO 6000 / DGX Spark).

### 1.1 Wave 2 Model Overview

| # | `vProt` Engine | Model | Upstream Repo | Pinned Commit (Kit / Latest) | Code License | Weight License & Size | Anthropic Kit H100 Speedup |
|---|---|---|---|---|---|---|---|
| 1 | `vprot-rfd3` | **RFdiffusion3** | `RosettaCommons/foundry` | `4010e3e2` / `9bb95da2` | BSD-3-Clause | BSD-3-Clause (`2.69 GB` `.ckpt`) | 2.1× |
| 2 | `vprot-genie3` | **Genie 3** | `aqlaboratory/genie3` | `d77ae5ac` / `d77ae5ac` | Apache-2.0 | Apache-2.0 (`346.8 MB` `.ckpt`) | 7.5× |
| 3 | `vprot-complexa` | **Proteina-Complexa** | `NVIDIA-BioNeMo/Proteina-Complexa` | `916eaaed` / `618a5a0b` | Apache-2.0 | NVIDIA Open Model License (`2.93 GB` denoiser + `4.10 GB` AE `.ckpt` w/ training state; ~`1.1 GB` FP32 inference weights) | 2.7× |
| 4 | `vprot-pxdesign` | **PXDesign** (`PXDesign-d`) | `bytedance/PXDesign` (+ `bytedance/Protenix`) | `f7884413` (`d18aa1da`) | Apache-2.0 | Apache-2.0 (`~3.7 GB` total kit bundle; `pxdesign_v0.1.0.pt` ~`556 MB` FP32, ~139M params) | 3.0× |
| 5 | `vprot-ef2inv` | **ESMFold2 Binder Design** | `Biohub/esm` (`cookbook/tutorials/binder_design.py`) | `d0207ea3` (`esm` 3.4.0) | MIT (`esm`) + Apache-2.0 (`transformers` fork) | Biohub ESM Model Terms & AUP (`27.9 GiB` total: `ESMC-6B` `23.66 GiB` + 4× `ESMFold2-Exp` `3.02 GiB` + `ccd.pkl`) | 3.0× |
| 6 | `vprot-mosaic` | **Mosaic** | `escalante-bio/mosaic` (+ `jfold` / `joltz`) | `70fec525` / `42724be8` | MIT | Per-backend (Boltz-2 MIT ~`5 GB`, ProteinMPNN MIT `6.7 MB`, Protenix Apache-2.0, AF2 CC-BY-4.0) | 3.1× |
| 7 | `vprot-atlasfold` | **AtlasFold** / **AtlasFold-M** | `SeonghwanSeo/atlasfold` | `992067e6` (`v1.0.0`) / `e7d04210` (`v1.1.3`) | MIT | MIT (`AtlasLM-3B` `6.13 GB` + monomer `859.5 MB` + multimer `881.3 MB`) | 2.8× |

### 1.2 Shared Primitive Reuse Map (`vprot` + `third_party/colabfold-cuda`)

A critical architectural finding from auditing `csrc/cuda/{common,boltzgen,bindcraft2}` and `third_party/colabfold-cuda/{af3,ef2,rfd4p,grad,plm}` is that **most Wave 2 compute kernels already exist in battle-tested native CUDA**:

```mermaid
flowchart LR
  subgraph "Existing vProt & colabfold-cuda Primitives"
    COMMON["csrc/cuda/common/<br/>vmm_arena, graph_pool, tc_ops,<br/>fused_trimul, flash_pair_attn, fused_transition"]
    AF3DIFF["csrc/cuda/boltzgen/ +<br/>colabfold-cuda/af3/src/<br/>Pairformer, AtomAttn, EDM"]
    RFD4P["colabfold-cuda/rfd4p/src/<br/>LocalLatentsTransformer, AE, Flow"]
    GRAD["colabfold-cuda/grad/<br/>ef2trunk, ef2atom, ef2diff, ef2conf,<br/>plm, af3, af2 (freezeParams + det)"]
    ESMC["vprot-esmc (Wave 1) +<br/>colabfold-cuda/plm/esmc.cuh"]
    BC2FFI["csrc/cuda/bindcraft2/<br/>XLA FFI _core + CUDA Graph bridge"]
    CFEF2["colabfold-cuda/cf-ef2 +<br/>cf-af3 (boltz2, protenix2, rf3)"]
  end

  subgraph "Wave 2 Native Engines"
    W_PXD["vprot-pxdesign"]
    W_RFD3["vprot-rfd3"]
    W_ATL["vprot-atlasfold"]
    W_GEN3["vprot-genie3"]
    W_CMPX["vprot-complexa"]
    W_EF2I["vprot-ef2inv"]
    W_MOS["vprot-mosaic"]
  end

  COMMON --> W_PXD & W_RFD3 & W_ATL & W_GEN3 & W_CMPX & W_EF2I & W_MOS
  AF3DIFF --> W_PXD & W_RFD3 & W_ATL
  RFD4P --> W_CMPX
  ESMC --> W_ATL & W_EF2I
  GRAD --> W_EF2I & W_MOS
  CFEF2 --> W_EF2I & W_PXD & W_CMPX & W_MOS
  BC2FFI --> W_MOS
```

| Primitive | `vprot-rfd3` | `vprot-genie3` | `vprot-complexa` | `vprot-pxdesign` | `vprot-ef2inv` | `vprot-mosaic` | `vprot-atlasfold` |
|---|---|---|---|---|---|---|---|
| `csrc/common/{cudw_reader,pdb_quiver,serve_ipc}.hpp` | Direct | Direct | Direct | Direct | Direct | Direct | Direct |
| `csrc/cuda/common/{vmm_arena,graph_pool,tc_ops}.cuh` | Direct | Direct | Direct | Direct | Direct | Direct | Direct |
| `csrc/cuda/common/fused_trimul.cuh` | — *(disabled in RFD3)* | Direct (`c_z=128, hid=128`) | — *(disabled in Complexa)* | — *(no trunk Pairformer)* | — *(uses `grad/af3.cuh`)* | Via `grad/` | Direct (`c_z=128`) |
| `csrc/cuda/common/flash_pair_attn.cuh` | Direct (DiT + Pairformer + LocalAtom) | Adapted (ReducedIPA) | Direct (PairBias + QK-LN) | Direct (DiT + AtomAttn) | Via `grad/ef2*.cuh` | Via `grad/` | Direct (TriAttn + DiT + Atom) |
| `csrc/cuda/common/fused_transition.cuh` | Direct (SwiGLU) | Direct (ReLU PairTrans) | Direct (SwiGLU) | Direct (SwiGLU) | Via `grad/` | Via `grad/` | Direct (SwiGLU) |
| `csrc/cuda/boltzgen/` & `cf-af3/src/{diffusion,atom}.cuh` | High reuse (EDM + DiT) | — | — | **Near-identical** (Protenix DiT + AtomEnc/Dec) | — | — | High reuse (Pairformer + EDM) |
| `colabfold-cuda/rfd4p/src/` | — | — | **Direct sibling** (La-Proteina DiT + AE + Flow) | — | — | — | — |
| `colabfold-cuda/grad/{ef2*,plm,af3,af2}.cuh` | — | — | — | — | **Direct backward** (ESMFold2 + ESM-C) | **Direct backward** (Boltz-2 / AF2 / Protenix / EF2) | — |
| `vprot-esmc` / `colabfold-cuda/plm/esmc.cuh` | — | — | — | — | Direct (frozen/diff ESMC-6B) | Direct (ESMC loss) | **Direct** (`AtlasLM-3B` = ESM-C config) |
| `csrc/cuda/bindcraft2/` (XLA FFI `_core`) | — | — | — | — | — | **Direct template** (JAX XLA FFI) | — |
| `csrc/cuda/mpnn/` + `cf-af3` / `cf-ef2` / `vprot-af2ig` | Downstream MPNN + RF3 | Downstream MPNN + AF2 | Reward/refold (AF2, RF3) + MPNN | Downstream MPNN + `cf-af3 --model=protenix2` + `vprot-af2ig` | Hero critics (`cf-ef2`) | Differentiable MPNN loss + refold | — |

---

## 2. Model-by-Model Engineering Specifications

---

### Model 1: `RFdiffusion3` (`vprot-rfd3`)

#### 2.1.1 Upstream Provenance, Licensing & Weights
- **Upstream Repository:** `https://github.com/RosettaCommons/foundry` (`models/rfd3/`)
- **Pinned Commits:**
  - Anthropic `uplifting-biomolecular-modeling` kit pin: `4010e3e2e7350edada3e25a45c908c6bf407df4d` (`v0.2.0-13-g4010e3e`, `rc-foundry` `0.2.1.dev13`)
  - Upstream `main` head inspected: `9bb95da2defaf4c690d18b5e710d59fb17ae1f1b` (adds batched padded denoiser/sampler `batched_denoiser.py` / `batched_sampler.py`)
- **Code License:** BSD 3-Clause (`LICENSE.md`, Institute for Protein Design, University of Washington).
- **Weight License:** BSD 3-Clause (explicitly covered in `LICENSE.md`: *"This copyright and license covers both the source code and model weights referenced for download in the README file"*).
- **Checkpoint URL & Size:**
  - URL: `https://files.ipd.uw.edu/pub/rfd3/rfd3_foundry_2025_12_01_remapped.ckpt` (installed as `rfd3_latest.ckpt`)
  - Size: `2,690,316,669` bytes (`2.51 GiB` raw PyTorch Lightning checkpoint containing EMA + optimizer/metadata; inference weights are ~`168M` parameters → `~672 MB` FP32 / `~336 MB` BF16 in `.cudw`).
  - SHA-256: `9b3f85923e0d51e9453e15cdd2f8c666e7ce096a60577f57d11bbc54ae6d67c1`.

#### 2.1.2 Architecture Breakdown (Verified from `rfd3_net.yaml`, `edm.yaml`, `symmetry.yaml`, `RFD3.py`, `RFD3_diffusion_module.py`)
RFD3 replaces AF3's heavy 48-block Pairformer trunk with a **2-block lightweight Pairformer** (with **both triangle multiplication and triangle attention disabled**) and concentrates compute in a U-Net-like all-atom EDM diffusion denoiser (~168M params). Every protein residue is represented as **14 atoms** (4 backbone + 10 side-chain, extending shorter side chains with virtual atoms placed at Cβ); small molecules and nucleic acids are atomized (1 atom per token).

| Component | Exact Configuration | Key Operations & Details |
|---|---|---|
| **Global Channels** | `c_s = 384`, `c_z = 128`, `c_token = 768`, `c_atom = 128`, `c_atompair = 16`, `c_t_embed = 256` | All-atom coordinate tensor `X_L: [B, N_atom, 3]`, token count `I`, atom count `L`. |
| **TokenInitializer** *(runs once per design)* | `n_pairformer_blocks = 2`, `n_head = 16`, `kq_norm = True`, `use_triangle_mult = False`, `use_triangle_attn = False`, `atom_transformer.n_blocks = 0` | Encodes 1D token features (`ref_motif_token_type: 3`, `restype: 32`, `ref_plddt: 1`, `is_non_loopy: 1`), 1D atom features (`ref_atom_name_chars: 256`, `ref_element: 128`, `ref_charge: 1`, `ref_mask: 1`, `ref_is_motif_atom_with_fixed_coord: 1`, `ref_is_motif_atom_unindexed: 1`, `has_zero_occupancy: 1`, `ref_pos: 3`, `ref_atomwise_rasa: 3`, `active_donor: 1`, `active_acceptor: 1`, `is_atom_level_hotspot: 1`), `RelativePositionEncodingWithIndexRemoval(r_max=32, s_max=2)`, and `Downcast` cross-attention (`4` heads, `c_model=128`, `kq_norm=True`). |
| **EDM Input/Output Scaling** | `sigma_data = 16.0`, `f_pred = "edm"` | `R_noisy = X_noisy / sqrt(t^2 + 16^2)`; `X_out = (16^2/(16^2+t^2))*X_noisy + (16*t/sqrt(16^2+t^2))*R_update`; time Fourier embedding `0.25 * log(clamp(t, 1e-20)/16.0)` masked where `t == 0`. |
| **AtomAttentionEncoder** | `n_blocks = 3`, `n_head = 4`, `kq_norm = True`, `n_attn_seq_neighbours = 2`, `n_attn_keys = 128` | Sparse local atom attention over `K=128` nearest/flanking atom keys with `P_LL` (`c_atompair=16`) pair bias + `Downcast` cross-attention (`L -> I`). |
| **DiffusionTokenEncoder** | `n_pairformer_blocks = 2`, `n_head = 16`, `kq_norm = True`, `use_triangle_mult = False`, `use_triangle_attn = False`, `use_distogram = True`, `use_self = True` | Encodes self-conditioning coordinates (`X_sc`) + pairwise distogram into `(S_I, Z_II)` with `n_recycle = 2` (self-conditioning recycle during training/rollout). |
| **DiffusionTransformer** | `n_block = 18`, `c_token = 768`, `n_head = 16`, `kq_norm = True`, `use_local_token_attention = False` | AdaLN-Zero conditioned on `S_I` + time embedding, global token `AttentionPairBias` (16 heads × `d_head=48`, QK RMSNorm) + SwiGLU transition. |
| **AtomAttentionDecoder** | `n_blocks = 3`, `n_head = 4`, `kq_norm = True`, `Upcast(method=cross_attention, n_split=3, c_model=128, n_head=4)` | Cross-attention upcast (`I -> L`, split into 3 heads/groups) + 3 local atom transformer blocks + linear coordinate head `R_update_L: [B, L, 3]`. |
| **EDM Sampler & Conditioning** | Default: `num_timesteps = 100`, `s_min = 4e-4`, `s_max = 160`, `p = 7`, `gamma_0 = 0.8`, `gamma_min = 1.0`, `noise_scale = 1.003`, `step_scale = 1.5`. Symmetry: `num_timesteps = 200`, `gamma_0 = 0.6`, `sym_step_frac = 0.9`. | Supports indexed & unindexed motifs (`ref_is_motif_atom_unindexed`), atom-level hotspots, RASA burial, H-bond donor/acceptor conditioning, cyclic/dihedral/tetrahedral/octahedral/icosahedral symmetry, and optional CFG (`cfg_scale = 1.5`, zeroing `ref_atomwise_rasa`, `active_donor`, `active_acceptor` in the unconditional branch). |

#### 2.1.3 Primitive Reuse Map
- **Direct reuse:** `csrc/cuda/common/{vmm_arena,graph_pool,tc_ops,flash_pair_attn,fused_transition}.cuh` and `csrc/common/{cudw_reader,pdb_quiver,serve_ipc}.hpp`.
- **Adapted from `csrc/cuda/boltzgen/`:**
  - `boltzgen_diffusion.cu`: EDM schedule, AdaLN-Zero DiT blocks (`c_token=768, 16 heads`), whole-step CUDA Graph capture (`LruGraphPool`), batched multi-design diffusion (`B` designs concurrently sharing resident weights). Add **QK RMSNorm** (`kq_norm=True`) to `flash_pair_attn.cuh` / DiT attention kernel.
  - `boltz_ops.cuh`: Fourier time embedding, SwiGLU transition, LayerNorm/RMSNorm epilogues.
- **New RFD3-specific kernels (~4 small kernels):**
  1. `rfd3_local_atom_attn.cuh`: gather-based sparse `K=128` local atom attention with `P_LL` (`c_atompair=16`) bias and QK-norm (note: RFD3 uses dynamic distance/sequence-neighbor gather indices rather than BoltzGen's fixed 32×128 block windows).
  2. `rfd3_upcast_downcast.cuh`: token↔atom `GatedCrossAttention` (`n_head=4, c_model=128, n_split=3`) with `atom_to_token_map` scatter/gather.
  3. `rfd3_symmetry.cuh`: point-group frame symmetrization applied during first `sym_step_frac=0.9` of denoising steps.
  4. `rfd3_pairformer_light.cuh`: 2-block `AttentionPairBias` + SwiGLU (no TriMul, no TriAttn).

#### 2.1.4 File Layout, `.cudw` Packer & FP32 Oracle Gate
- **Proposed Layout (`csrc/cuda/rfd3/`):**
  - `csrc/cuda/rfd3/CMakeLists.txt` (targets `vprot_rfd3`, `vprot-rfd3`)
  - `csrc/cuda/rfd3/rfd3_types.hpp` (config, contig/motif/symmetry/CFG spec structs, AtomWorks JSON feature loader)
  - `csrc/cuda/rfd3/rfd3_weights.cuh` (`CUDW` v1 weight struct + BF16 shadow slabs)
  - `csrc/cuda/rfd3/rfd3_kernels.cuh` (QK-RMSNorm, sparse `K=128` local atom attention, cross-attention upcast/downcast, symmetry projection)
  - `csrc/cuda/rfd3/rfd3_engine.cu` (`TokenInitializer` + `RFD3DiffusionModule` + EDM/CFG/Symmetry sampler + `LruGraphPool` capture)
  - `csrc/cuda/rfd3/rfd3_main.cu` (CLI + `--serve` JSON-over-stdio daemon: `ping`, `design`, `trim`, `quit`)
  - `scripts/pack_rfd3.py` (strips Lightning optimizer/non-EMA tensors from `rfd3_latest.ckpt`, packs `ema.params` into `weights/rfd3/rfd3_latest.cudw`, ~672 MB FP32, keeping norms/biases FP32 and optional `--bf16` flag)
  - `tests/oracle_rfd3.py`
- **FP32 Oracle Verification Fixture & Pass Criteria:**
  - Fixtures: (1) Unconditional monomer (`L=80`), (2) Protein binder with hotspots (`contig="80,/0,A18-132"`, PD-L1 target PDB), (3) Small-molecule/H-bond motif scaffolding (`active_donor`/`active_acceptor`/`ref_atomwise_rasa` with CFG off & on), (4) C3 cyclic symmetry (`num_timesteps=200`).
  - Pass criteria (matched input features + fixed Gaussian noise `ε` from `oracle_rfd3.py`):
    - `TokenInitializer` `(S_I, Z_II, Q_L, C_L)` max abs diff `< 1e-4` (`--exact` FP32) / `< 2e-2` (`--fast` BF16).
    - Single-step denoiser output `X_out_L` all-atom RMSD `< 0.01 Å` (`--exact` FP32) / `< 0.05 Å` (`--fast` BF16) at `σ ∈ {16.0, 1.0}`.
    - Full 100-step rollout (`--exact` with deterministic RNG trace): all-atom RMSD `< 0.05 Å` vs stock PyTorch FP32; `--fast` produces valid peptide geometry (mean Cα–Cα `3.80 ± 0.05 Å`, zero steric clashes `< 1.5 Å`).

---

### Model 2: `Genie 3` (`vprot-genie3`)

#### 2.2.1 Upstream Provenance, Licensing & Weights
- **Upstream Repository:** `https://github.com/aqlaboratory/genie3`
- **Pinned Commit:** `d77ae5ac04212ff1e8b29b585859a3244c614804` (identical in Anthropic kit `PINS.json` and current `main`; version `0.0.1`).
- **Code License:** Apache-2.0 (`LICENSE`).
- **Weight License:** Apache-2.0 (Hugging Face `yeqinglin/genie3`).
- **Checkpoint URL & Size:**
  - Repo: `https://huggingface.co/yeqinglin/genie3` (revision `9ae31ebb8c56eebdc05ab282a8fd3f6a6d2a03a2`)
  - Primary V1 checkpoint: `pretrained/v1/checkpoints/step=600000.ckpt` — `346,849,270` bytes (`330.8 MiB`, SHA-256 `57039afcd4e5a66e58c52ba1ece256bc311a4294a31c37fca7301dd3a4c4479e`) + `pretrained/v1/config.yaml` (`772` bytes).
  - Legacy checkpoint (optional): `pretrained/legacy/checkpoints/step=400000.ckpt`.
  - Parameter count: compact (~`30–40M` active inference params → `~130 MB` FP32 / `~65 MB` BF16 `.cudw`).

#### 2.2.2 Architecture Breakdown (Verified from `config/common.py`, `config/model/v1.py`, `model/implementation/v1.py`, `latent/transformer.py`, `structure_net.py`, `ddpm.py`, `ddim.py`)
Genie 3 models all-atom proteins as **branched polymers** (`prot_rep_mode = "atom14"`, with optional `calpha` mode), where every backbone/side-chain unit is represented as an SE(3) rigid frame `T = (R, t)` updated by Invariant Point Attention (IPA).

| Component | Exact Configuration | Key Operations & Details |
|---|---|---|
| **Global Dimensions** | `c_s = 384`, `c_z = 128`, `max_n_chain = 4`, `max_n_token = 2048`, `n_timestep = 1000` | Very small footprint; fits easily in L2/VRAM even at `B=16–32` concurrent designs. |
| **V1SingleFeatureNet** | `c_s_input = 1158 -> c_s = 384` (no bias), `c_pos_emb = 256`, `c_chain_emb = 64`, `c_timestep_emb = 512` | Concatenates sinusoidal `token_index` (256), `residue_index` (256), `chain_index` (64), `timestep` (512), sequence/atomization/motif/target/hotspot flags → single `Linear(1158, 384, bias=False)`. |
| **V1PairFeatureNet** | `c_z = 128`, `max_relative_index = 32`, `max_relative_chain = 2`, 65-bin noisy & conditional distograms (`0.0–32.0 Å`) | Sums: outer projection of `s_i, s_j`, relative pos/chain encoding, noisy structure template (`65`-bin one-hot distance + pairwise frame quaternion `rot_to_quat(R_i^T R_j)` `[4]` + 4 mask channels), and conditional motif/target template (`65`-bin dist + pairwise quaternion + 2 mask channels). |
| **LatentTransformer** (`pair_transform_net`) | `n_pair_transform_layer = 5`, `n_global_token = 10`, `c_hidden_mul = 128`, `pair_transition_n = 4`, `c_hidden_ipa = 16`, `n_head_ipa = 12` | Prepends 10 learnable global tokens to `(s, p)`. Each block: (1) `ReducedInvariantPointAttention(384, 128, 16, 12)` (pair-biased attention without 3D point terms) + LayerNorm + 1-layer `StructureTransition`; (2) Single→Pair outer sum `p += W_p(W_pi(s_i) + W_pj(s_j))`; (3) `TriMulOut(128, 128)` + `TriMulIn(128, 128)` (**no triangle attention!**) + `PairTransition(128, n=4)`. |
| **SequenceNet** | `c_s = 384 -> c_hidden = 256 -> 20` | 2-layer MLP predicting per-residue amino acid logits for joint sequence/side-chain co-design (`predict_sequence`, `predict_sidechain`). |
| **StructureNet** | `n_structure_layer = 8`, `n_structure_block = 1`, `c_hidden_ipa = 16`, `n_head_ipa = 12`, `n_qk_point = 4`, `n_v_point = 8`, `n_structure_transition_layer = 1` | Classic OpenFold-style SE(3)-equivariant `InvariantPointAttention` over rigid frames `fi` (12 heads, 4 query/key 3D points, 8 value 3D points per head) + LayerNorm + `StructureTransition` + `BackboneUpdate(c_s -> 6)` quaternion/translation frame composition `fi = fi.compose(delta)`. Returns predicted positions `fi.trans`. |
| **Diffusion & Sampling** | Cosine `beta` schedule over `N = 1000` steps (`clip(beta, 0, 0.999)`). Default DDIM sampler: `n_sample_step = 100`, `eta = 1.0`, `noise_scale = 1.0`, `direction_scale` configurable. | Supports unconditional generation, motif scaffolding (multi-motif groups `cond_group`), binder design (target coordinates + hotspots), iterative side-chain decoding (`all`/`max_entropy`/`min_entropy`), and optional beam search guided by ColabFold/AF2 reward (`vprot-af2` / `cf-af2`). |

#### 2.2.3 Primitive Reuse Map
- **Direct reuse:**
  - `csrc/cuda/common/fused_trimul.cuh`: **100% match** for `LatentTransformer`'s `TriMulOut(c_z=128, c_hid=128)` and `TriMulIn(c_z=128, c_hid=128)` (the #1 runtime bottleneck in Genie 3, explaining Anthropic's 7.5× speedup!).
  - `csrc/cuda/common/fused_transition.cuh`: ReLU `PairTransition(128, 4×)` (`RELU=true` template arm already exists!).
  - `csrc/cuda/common/{vmm_arena,graph_pool,tc_ops}.cuh`: whole-step CUDA Graph capture for all 100 DDIM steps + batched sampling `B=8..32`.
- **New Genie-3-specific kernels (~3 clean kernels):**
  1. `genie3_ipa.cuh`: Fused Flash-style **Invariant Point Attention** (`c_s=384, c_z=128, n_head=12, c_hid=16, n_qk_pt=4, n_v_pt=8`) + `ReducedIPA` (reusing the same QKV/pair-bias warp layout, adding 3D point transformation `R_i p + t_i` and squared L2 point distance `-0.5 * gamma_h * ||p_q - p_k||^2` in registers). Note: `third_party/colabfold-cuda/af2/` also provides an IPA reference (`structure.cuh`) that can be consulted read-only.
  2. `genie3_frames.cuh`: Rigid frame construction from noisy/conditional coords (`compute_noisy_structure_frames`), pairwise quaternion encoding (`rot_to_quat`), and `BackboneUpdate` quaternion composition.
  3. `genie3_ddim.cuh`: Cosine schedule, DDPM/DDIM reverse step, branched-polymer atom14 frame assembly.

#### 2.2.4 File Layout, `.cudw` Packer & FP32 Oracle Gate
- **Proposed Layout (`csrc/cuda/genie3/`):**
  - `csrc/cuda/genie3/CMakeLists.txt` (targets `vprot_genie3`, `vprot-genie3`)
  - `csrc/cuda/genie3/genie3_types.hpp` (unconditional, motif-scaffold, and binder specs + branched-polymer topology)
  - `csrc/cuda/genie3/genie3_weights.cuh` (`CUDW` v1 loader + BF16 shadows)
  - `csrc/cuda/genie3/genie3_frames.cuh` (SE(3) rigid frames, `rot_to_quat`, 65-bin distogram embedder)
  - `csrc/cuda/genie3/genie3_ipa.cuh` (fused IPA + ReducedIPA + `BackboneUpdate`)
  - `csrc/cuda/genie3/genie3_engine.cu` (`V1Denoiser` + 100-step DDIM/DDPM sampler + `LruGraphPool` + batched `B` rollout)
  - `csrc/cuda/genie3/genie3_main.cu` (CLI + `--serve` daemon: `ping`, `design`, `trim`, `quit`)
  - `scripts/pack_genie3.py` (extracts `state_dict` / EMA weights from `step=600000.ckpt` into `weights/genie3/genie3_v1.cudw`)
  - `tests/oracle_genie3.py`
- **FP32 Oracle Verification Fixture & Pass Criteria:**
  - Fixtures: (1) Unconditional monomer (`L=100`, `atom14`), (2) Multi-motif scaffolding (`2` motifs with `cond_group`), (3) Binder design against target chain (`L_target=120, L_binder=80`).
  - Pass criteria (matched `xl` and `t`):
    - Single-step `V1Denoiser` outputs (`fi.trans`, `sequence_logits`): max abs diff `< 1e-4` (`--exact` FP32) / `< 1e-2` (`--fast` BF16), `Cα` RMSD `< 0.005 Å` (`--exact`).
    - Full 100-step deterministic DDIM rollout (`eta=0.0` or fixed noise trace): `Cα` RMSD `< 0.02 Å` (`--exact` FP32); `--fast` BF16 achieves `> 99.5%` sequence logit cosine similarity and valid bond geometry.

---

### Model 3: `Proteina-Complexa` (`vprot-complexa`)

#### 2.3.1 Upstream Provenance, Licensing & Weights
- **Upstream Repository:** `https://github.com/NVIDIA-BioNeMo/Proteina-Complexa`
- **Pinned Commits:**
  - Anthropic kit pin: `916eaaedce5b07c205efb6ef32370c01d366591e` (`v1.1.0`, 2026-05-22)
  - Upstream `main` head inspected: `618a5a0b34a5b038e8c124315f395273d71537ff` (2026-11-11)
- **Code License:** Apache-2.0 (`licenses/license_code.txt`).
- **Weight License:** **NVIDIA Open Model License Agreement** (`licenses/license_weights.txt` — commercially usable, derivative models permitted, no ownership claims on outputs).
- **Checkpoint URLs & Sizes:**
  - Source: Hugging Face `nvidia/NV-Proteina-Complexa-Protein-Target-160M-v1` (rev `ffed199e32612b98ffa04f4640d34d37b137fca5`) and NVIDIA NGC (`proteina_complexa`, `proteina_complexa_ligand`, `proteina_complexa_ame`).
  - Protein Binder pair (primary target):
    - `complexa.ckpt` (160M denoiser): `2,934,289,381` bytes (`2.73 GiB` Lightning ckpt; SHA-256 `589db1741f29838c7961386f6b873087238c72682e56189b89e0ae02610c19e9`) → `~640 MB` FP32 inference weights in `.cudw`.
    - `complexa_ae.ckpt` (autoencoder, `nn_130m` / `nn_60m` class): `4,100,101,779` bytes (`3.82 GiB` Lightning ckpt; SHA-256 `35f8865efd269995eeaf1670e1c1085acfe2988c40abdeda8e09a0e15eb40816`) → `~260–520 MB` FP32 inference weights in `.cudw` (decoder-only needed for pure generation; encoder needed for partial flow / motif encoding).
  - Optional variants: `complexa_ligand.ckpt` + `complexa_ligand_ae.ckpt` (small-molecule binder), `complexa_ame.ckpt` + `complexa_ame_ae.ckpt` (motif scaffolding).

#### 2.3.2 Architecture Breakdown (Verified from `configs/nn/local_latents_score_nn_160M_binder.yaml`, `configs/nn_ae/nn_130m.yaml`, `configs/pipeline/model_sampling.yaml`, `src/proteinfoundation/nn/README.md`)
Proteina-Complexa extends **La-Proteina** with **compact concat conditioning**: target/motif/ligand residues are appended to the binder sequence (`[B, N_binder + N_cond, D]`), processed through a pair-biased DiT (`LocalLatentsTransformer`) with **no triangle updates**, and trimmed back to `N_binder`. It performs **product-space flow matching** jointly over explicit Cα coordinates (`R^3`, in **nanometers**) and continuous per-residue side-chain/sequence latents (`R^8`), decoded to full Atom37 coordinates + 20-AA sequence by a frozen `DecoderTransformer`.

| Component | Exact Configuration | Key Operations & Details |
|---|---|---|
| **Denoiser (`LocalLatentsTransformer`, 160M)** | `nlayers = 14`, `token_dim = 768`, `nheads = 12` (`d_head = 64`), `dim_cond = 256`, `pair_repr_dim = 256`, `use_qkln = True`, `parallel_mha_transition = False`, `update_pair_repr = False`, `use_tri_mult = False` | Sequential AdaLN-Zero blocks: (1) Pair-biased MHA with per-head QK LayerNorm + sigmoid gate; (2) AdaLN-Zero SwiGLU Transition. Outputs velocity (`v`) or clean (`x_1`) prediction for `bb_ca` (`[N, 3]`) and `local_latents` (`[N, 8]`). |
| **Input Sequence & Pair Features** | `idx_emb_dim = 256`, `t_emb_dim = 256`, `seq_sep_dim = 127`, `xt_pair_dist_dim = 30` (`0.1–3.0 nm`), `x_sc_pair_dist_dim = 30` (`0.1–3.0 nm`) | Seq feats: `xt_bb_ca`, `xt_local_latents`, `x_sc_bb_ca`, `x_sc_local_latents`, optional target/motif coords (`Atom37` in nm) & `res_type`, `hotspot_mask_seq`, `res_seq_pdb_idx`. Pair feats: `rel_seq_sep`, noisy & self-cond Cα distance bins, target pair dists, `chain_idx_pair`, `hotspot_mask_pair`. Cond feats: sinusoidal time embeddings for both `bb_ca` and `local_latents`. |
| **Frozen Autoencoder (`DecoderTransformer` / `EncoderTransformer`)** | `latent_z_dim = 8`; `nn_130m`: `nlayers = 12`, `token_dim = 768`, `nheads = 12`, `pair_repr_dim = 256`, `dim_cond = 128`, `use_qkln = True`, `update_pair_repr = False`, `abs_coors = False` (`nn_30m`: 10L/384d; `nn_60m`: 12L/512d) | Decoder takes `(ca_coors_nm, z_latent_seq)` + `(rel_seq_sep, ca_coors_nm_pair_dists)` and outputs 37-atom local coordinates relative to Cα (`[N, 37, 3]`) + 20-class amino acid logits (`[N, 20]`). Packer reads exact `nlayers`/`token_dim` from checkpoint hyperparameters into `.cudw` metadata. |
| **Product-Space Flow Matcher & Sampler** | `bb_ca`: `log` schedule (`p=2.0`), `gt = 1/t` (`p=1.0`), `sampling_mode = sc` (`sc_scale_noise=0.1, sc_scale_score=1.0, t_lim_ode=0.98, t_lim_ode_below=0.02`); `local_latents`: `power` schedule (`p=2.0`), `gt = tan` (`p=1.0`), `sampling_mode = sc`. `n_recycle = 0`. | Two-modality SDE/ODE Euler-Maruyama integration (`N_steps` typically 100–400, self-conditioning `x_sc` enabled). Supports best-of-N and tree/beam test-time search scoring via resident `vprot-af2` / `vprot-rf3` / `vprot-mpnn`. |

#### 2.3.3 Primitive Reuse Map
- **Direct sibling in `third_party/colabfold-cuda/rfd4p/src/`:**
  - `RFD4-Proteina` (`cf-rfd4p`) was co-developed by IPD + NVIDIA directly on top of the La-Proteina / Proteina-Complexa `LocalLatentsTransformer` + `AutoEncoder` + `ProductSpaceFlowMatcher` architecture!
  - Specifically, `rfd4p/src/trunk.cuh` (AdaLN-Zero, pair-biased QK-norm attention, SwiGLU), `rfd4p/src/ae.cuh` (latent-to-Atom37+sequence decoder), and `rfd4p/src/sampler.cuh` (dual-modality `bb_ca` + `local_latents` flow-matching SDE/ODE integrator) map almost 1-to-1 onto `vprot-complexa` (with `vprot-complexa` being **simpler** because `update_pair_repr = False`, `use_tri_mult = False`, and `n_recycle = 0`!).
- **Direct `vprot` common reuse:**
  - `csrc/cuda/common/{vmm_arena,graph_pool,tc_ops,flash_pair_attn,fused_transition}.cuh` — whole-step CUDA Graph capture for both the 14-layer denoiser step and 12-layer AE decoder.
  - **Test-time compute search bridge:** Native Python/REST orchestrator in `vprot/design/complexa/` can drive resident `vprot-complexa serve` + `vprot-af2` / `vprot-af2ig` / `vprot-rf3` / `vprot-mpnn` with zero process respawn (eliminating the ~20 s AF2 rebuild bottleneck NVIDIA fixed in v1.1.0!).

#### 2.3.4 File Layout, `.cudw` Packer & FP32 Oracle Gate
- **Proposed Layout (`csrc/cuda/complexa/`):**
  - `csrc/cuda/complexa/CMakeLists.txt` (targets `vprot_complexa`, `vprot-complexa`)
  - `csrc/cuda/complexa/complexa_types.hpp` (protein/ligand/motif concat spec, `bb_ca`/`local_latents` schedules)
  - `csrc/cuda/complexa/complexa_weights.cuh` (unified `.cudw` loader for denoiser + AE decoder/encoder; auto-detects `nlayers`, `token_dim`, `nheads` from tensor shapes)
  - `csrc/cuda/complexa/complexa_featurizer.cuh` (compact target/motif concat, nm distance binning, `rel_seq_sep`, sinusoidal time embeddings)
  - `csrc/cuda/complexa/complexa_dit.cuh` (shared 14L denoiser & 12L AE `PairBiasAttn` + QK-LN + AdaLN-Zero + SwiGLU block, reusing `flash_pair_attn.cuh` & `fused_transition.cuh`)
  - `csrc/cuda/complexa/complexa_engine.cu` (product-space SDE/ODE flow-matching rollout + AE decode + `LruGraphPool` capture + batched `B` sampling)
  - `csrc/cuda/complexa/complexa_main.cu` (CLI + `--serve` daemon: `ping`, `design`, `decode`, `trim`, `quit`)
  - `scripts/pack_complexa.py` (extracts EMA weights from `complexa.ckpt` and `complexa_ae.ckpt` → `weights/complexa/complexa_binder.cudw` + `complexa_ae.cudw`, stripping ~5.9 GB of Lightning optimizer state!)
  - `tests/oracle_complexa.py`
- **FP32 Oracle Verification Fixture & Pass Criteria:**
  - Fixtures: (1) Protein binder (`L_target=115` PD-L1 with 3 hotspots, `L_binder=80`), (2) Unconditional monomer (`L=100`), (3) AE decode from fixed `(ca_nm, z_latent)` tensors.
  - Pass criteria:
    - Single-step denoiser velocity `(v_ca, v_latent)` max abs diff `< 1e-4` (`--exact` FP32) / `< 1e-2` (`--fast` BF16).
    - AE decoder output (`atom37_nm`, `aa_logits`): Atom37 RMSD `< 0.002 Å`, 100% greedy AA match (`--exact` FP32); `< 0.01 Å` & `> 99.5%` AA match (`--fast` BF16).
    - Full 100-step deterministic ODE (`sc_scale_noise=0`) rollout: Cα RMSD `< 0.02 Å` (`--exact` FP32).

---

### Model 4: `PXDesign` (`vprot-pxdesign`)

#### 2.4.1 Upstream Provenance, Licensing & Weights
- **Upstream Repositories:**
  - `https://github.com/bytedance/PXDesign` (pinned commit `f788441313c84c3074fe9596ac2433f96b15c763`, `v0.1.0`)
  - Companion `https://github.com/bytedance/Protenix` (pinned commit `d18aa1daadd02a001b32bc7fa2278fc8a2f8f025`, tag `v0.5.0+pxd`)
  - Companion `https://github.com/bytedance/PXDesignBench` (`v0.1.2`, commit `f6d0d72496c23ca1374df5943754f3454ae8c549`)
- **Code License:** Apache-2.0 (`LICENSE`; omit `Helvetica-Regular.ttf` and `TimesNewRoman.ttf` server fonts, matching Anthropic's kit).
- **Weight License:** Apache-2.0 (`pxdesign_v0.1.0.pt` + Protenix v0.5.0 checkpoints).
- **Checkpoint URLs & Sizes:**
  - Primary generator `pxdesign_v0.1.0.pt`: `https://pxdesign.tos-cn-beijing.volces.com/release_model/pxdesign_v0.1.0.pt` (SHA-256 `b075867bae942dc0c6487173736922b0e2913308c1ba542d227418b6e176478d`, ~139.03M params → `~556 MB` FP32 / `~278 MB` BF16 in `.cudw`).
  - Downstream refold checkpoints (already supported by Wave 1 `cf-af3 --model=protenix2` + `vprot-af2ig` + `vprot-mpnn`): `protenix_base_default_v0.5.0.pt` (`1.47 GB`), `protenix_mini_default_v0.5.0.pt` (`537 MB`), `protenix_mini_tmpl_v0.5.0.pt` (`537 MB`).

#### 2.4.2 Architecture Breakdown (Verified from `pxdesign/configs/configs_base.py`, `pxdesign/model/{pxdesign,embedders,generator}.py`)
**Key Discovery:** At inference, `PXDesign-d` (`ProtenixDesign`) runs **zero Pairformer trunk blocks** (`s_trunk = zeros([N_token, 384])`). Target geometry is injected via a single `Embedding(65, 128)` lookup (`ConditionTemplateEmbedder`) into `z_trunk`, and all generative compute happens inside a **Protenix/AF3-identical `DiffusionModule`**!

| Component | Exact Configuration | Key Operations & Details |
|---|---|---|
| **Design Tokens & Featurization** | `max_atoms_per_token = 24`, special binder residue token `[xpb]` (4 backbone atoms `N, Cα, C, O`), `restype = 32 + 4 = 36` | Target chains retain full all-atom representation (protein/DNA/RNA/ligand); binder chain is represented by `[xpb]` tokens with hotspot binary flag (`hotspot: 1`), `plddt: 1`, `add_feat1: 4`, `add_feat2: 4`. |
| **InputFeatureEmbedderDesign** | `c_atom = 128`, `c_atompair = 16`, `c_token = 384`, `c_s_inputs = 449` | Protenix `AtomAttentionEncoder(has_coords=False)` (3 blocks) → concat `[a (384), restype (36), plddt (1), hotspot (1), add_feat1 (4), add_feat2 (4)] = 430` → `Linear(430, 449)` → `s_inputs`. |
| **ConditionTemplateEmbedder** | `c_templ_in = 65`, `c_z = 128` | `z_trunk = Embedding(65, 128)(pair_mask * (1 + conditional_templ))` encoding soft-conditioned target pairwise Cβ distances (0 = masked/binder pairs, 1..64 = distance bins). `s_trunk = 0`. |
| **DiffusionModule** *(identical to Protenix/AF3)* | `sigma_data = 16.0`, `c_token = 768`, `c_atom = 128`, `c_atompair = 16`, `c_z = 128`, `c_s = 384`, `c_s_inputs = 449` | `DiffusionConditioning` (RelativePositionEncoding `r_max=32, s_max=2` + Fourier time embedding + 2-block Transition) → **`AtomAttentionEncoder` (4 blocks, 4 heads)** (32×128 local atom windows) → **`DiffusionTransformer` (16 blocks, 16 heads, `d_head=48`)** → **`AtomAttentionDecoder` (4 blocks, 4 heads)** → coordinate update. |
| **EDM Sampler (`piecewise_65`)** | `N_step = 400`, `N_sample = 100` (chunked `sample_diffusion_chunk_size = 10`), `s_max = 160.0`, `s_min = 4e-4`, `rho = 7`, `sigma_data = 16.0`, `gamma0 = 1.0`, `gamma_min = 0.01`, `noise_scale_lambda = 1.003` | Uses ByteDance's piecewise step-scale schedule `eta_schedule = {"type": "piecewise_65", "min": 1.0, "max": 2.5}` (switches `step_scale_eta` at step threshold 65% of trajectory) + `centre_random_augmentation` per step. |
| **End-to-End Pipeline** | `PXDesign-d` → `ProteinMPNN` → `Protenix` + `AF2-IG` filter | Sequence assignment and confidence filtering reuse Wave 1 `vprot-mpnn`, `cf-af3 --model=protenix2`, and `vprot-af2ig` directly in one resident serving workflow! |

#### 2.4.3 Primitive Reuse Map
- **Highest reuse of all Wave 2 generative models (~90% direct kernel reuse!):**
  - `csrc/cuda/boltzgen/boltzgen_diffusion.cu` + `third_party/colabfold-cuda/af3/src/{diffusion.cuh,atom.cuh}`: The 4-block `AtomAttentionEncoder`, 16-block `DiffusionTransformer` (`c_token=768, 16 heads`), and 4-block `AtomAttentionDecoder` are **topologically identical** to BoltzGen/Protenix/AF3 (only block counts differ: 4/16/4 vs 3/24/3!).
  - `csrc/cuda/common/{vmm_arena,graph_pool,tc_ops,flash_pair_attn,fused_transition}.cuh`: Whole-step CUDA Graph capture over all 400 EDM steps with batched `B = 16..32` samples (solving PXDesign's default `chunk_size=10` bottleneck noted in Anthropic's kit README).
  - **Only ~300 LOC of new model-specific code:** `InputFeatureEmbedderDesign` (`Linear(430, 449)`), `ConditionTemplateEmbedder` (`Embedding(65, 128)`), `[xpb]` 4-atom backbone tokenizer/featurizer, and `piecewise_65` `eta` schedule in the EDM loop.

#### 2.4.4 File Layout, `.cudw` Packer & FP32 Oracle Gate
- **Proposed Layout (`csrc/cuda/pxdesign/`):**
  - `csrc/cuda/pxdesign/CMakeLists.txt` (targets `vprot_pxdesign`, `vprot-pxdesign`)
  - `csrc/cuda/pxdesign/pxdesign_types.hpp` (target CIF/PDB + hotspot + binder-length spec)
  - `csrc/cuda/pxdesign/pxdesign_weights.cuh` (`CUDW` v1 loader + BF16 shadow slabs)
  - `csrc/cuda/pxdesign/pxdesign_embedder.cu` (`InputFeatureEmbedderDesign` + `ConditionTemplateEmbedder`, reusing `boltz_ops.cuh` / `af3/src/atom.cuh`)
  - `csrc/cuda/pxdesign/pxdesign_engine.cu` (4/16/4 `DiffusionModule` + 400-step `piecewise_65` EDM sampler + `LruGraphPool` + batched `B`)
  - `csrc/cuda/pxdesign/pxdesign_main.cu` (CLI + `--serve` daemon: `ping`, `design`, `trim`, `quit`)
  - `scripts/pack_pxdesign.py` (packs `pxdesign_v0.1.0.pt` → `weights/pxdesign/pxdesign_v0.1.0.cudw`, ~556 MB FP32; strips unused training `sequence_head`/`design_distogram_head` unless `--include-aux`)
  - `tests/oracle_pxdesign.py`
- **FP32 Oracle Verification Fixture & Pass Criteria:**
  - Fixtures: (1) Target protein + hotspots (`L_target=120, L_binder=80`), (2) Multi-chain target + small-molecule ligand (`L_target=150, L_binder=75`).
  - Pass criteria (matched input dict + fixed noise `ε`):
    - `DesignConditionEmbedder` `(s_inputs, z)` max abs diff `< 1e-5` (`--exact` FP32).
    - Single EDM denoising step at `σ ∈ {16.0, 0.5}`: all-atom RMSD `< 0.005 Å` (`--exact` FP32) / `< 0.03 Å` (`--fast` BF16).
    - Full 400-step deterministic rollout with recorded noise trace: backbone RMSD `< 0.02 Å` (`--exact` FP32); `--fast` BF16 runs `B=16` in `< 5 s` on A100/L40S/H100 with zero clashes.

---

### Model 5: `ESMFold2 Binder Design` (`vprot-ef2inv`)

#### 2.5.1 Upstream Provenance, Licensing & Weights
- **Upstream Repositories:**
  - `https://github.com/Biohub/esm` (pinned commit `d0207ea3c8cbf072679ece3bb332787d25e06852`, `esm` `3.4.0`, file `cookbook/tutorials/binder_design.py`)
  - Biohub `transformers` fork `4.57.6` (commit `ef32577f`)
- **Code License:** MIT (`Biohub/esm`), Apache-2.0 (`transformers` fork).
- **Weight License:** Biohub ESM Model Terms & Acceptable Use Policy (`https://huggingface.co/biohub`, `https://biohub.org/acceptable-use-policy/`).
- **Checkpoints & Sizes (Verified from `ef2inv/stock/PINS.json`, total `27.9 GiB`):**
  1. `biohub/ESMC-6B` (rev `45b0fa5d7fb0`, `23.66 GiB`): 80 layers, `d_model = 2560`, shared across all folding models AND the pseudo-perplexity LM loss (`REUSE_ESMC = True`).
  2. `biohub/ESMFold2-Experimental-Fast` (rev `04dec820ede9`, `0.67 GiB`): 24-layer pair trunk — **inversion model 1 + hero critic 1**.
  3. `biohub/ESMFold2-Experimental-Fast-Cutoff2025` (rev `74b88548bf19`, `0.67 GiB`): 24-layer pair trunk — **inversion model 2 + hero critic 2**.
  4. `biohub/ESMFold2-Experimental` (rev `0515a1177d6e`, `0.84 GiB`): 48-layer pair trunk — **hero critic 3** (final scoring only).
  5. `biohub/ESMFold2-Experimental-Cutoff2025` (rev `56f94f5c1069`, `0.84 GiB`): 48-layer pair trunk — **hero critic 4** (final scoring only).
  6. `biohub/ESMFold2` (rev `1ebf0e3481a5`, `1.26 GiB`): only `ccd.pkl` is read (reused from `vprot`/`cf-ef2` local CCD).

#### 2.5.2 Architecture & Optimization Breakdown (Verified from `cookbook/tutorials/binder_design.py` & `EF2INV-0003`)
`ef2inv` performs **150-step gradient-guided hallucination** directly through ESM-C 6B + ESMFold2-Experimental-Fast (24-layer pair trunk) onto continuous sequence logits `logits ∈ R^{B × L_binder × 20}` (supporting both *de novo* minibinders `60–200` aa and antibody CDR-grafting prompts like `trastuzumab_framework_vhvl` / `atezolizumab_framework_vhvl` via `gradient_mask`).

| Stage | Exact Specification | Mathematical & Engineering Details |
|---|---|---|
| **Sequence Parameterization** | `design = softmax(logits / T, dim=-1)` over `AA_DIMS = 20` (optional Cysteine masking via `CYS_IDX`) | Cosine temperature anneal over `STEPS = 150`: `T(step) = 0.01 + 0.99 * 0.5 * (1 + cos(π * (step+1)/150))`. Optimizer: `SGD([logits], lr = 0.1 * T)` with L2-normalized masked gradient combining structure & PLM gradients. |
| **Differentiable Forward Pass (Structure)** | Randomly alternates per step between `ESMFold2-Experimental-Fast` and `ESMFold2-Experimental-Fast-Cutoff2025` (`num_loops = 1`, 24 pair-update blocks, `P = 256`) | Continuous binder `design` multiplies `ESMC-6B` embedding table (`design @ E_embed`), flows through **all 80 layers of ESMC-6B** → 37/81-state softmax-weighted `Shim` (`pair_mlp`: `[s_i * s_j \| s_i - s_j]`) → 24 pair-update blocks (TriMulOut + TriMulIn + PairTransition, **no triangle attention**) → symmetric distogram head `(z + z^T) W + b`. Diffusion sampling (`num_sampling_steps = 50`) + confidence head (`iPTM`) only run when `T < 0.05` (no grad needed through sampler). |
| **Structural Design Losses** | `LOSS_WEIGHTS = {intra_contact: 0.5, inter_contact: 0.5, glob: 0.2, epitope: 0.5}` | All computed directly on `distogram_logits`: (1) `intra_contact`: binned entropy within cutoff, `masked_min_k` per binder residue; (2) `inter_contact`: binned entropy between binder & target; (3) `glob`: expected distance radius-of-gyration / globularity; (4) `epitope`: `masked_min_k(k=5)` contact measure to 1-indexed `target_hotspot_ids`. |
| **Differentiable PLM Loss** | `compute_esmc_pseudoperplexity_nll`: `ESMC-6B` masked pseudo-perplexity over `LM_MASK_PASSES = 4`, `ESMC_MASK_FRACTION = 0.15`, `LM_LOSS_BATCH_SIZE = 128` | Straight-through estimator (`_straight_through`) with 15% masked mutable positions fed through `ESMC-6B` + `lm_head`. Combined grad: `norm(g_struct) + λ * norm(g_plm)` where `λ = 0.05` (antibody) or `0.15` (minibinder). |
| **Critical Upstream Fix (`EF2INV-0003`)** | Differentiable RoPE backward in ESM-C | Upstream Biohub `esm` 3.4.0 called `flash-attn`'s Triton rotary kernel which dropped `grad_fn` on `q, k`! Our native CUDA `vprot-ef2inv` MUST backpropagate through RoPE rotations (`grad/plm.cuh` already implements exact RoPE backward!). Provide `--compat-drop-rope-grad` only for `off` reproduction. |
| **Final Hero Critic Scoring** | 4 critics (`EF2-Exp-Fast`, `EF2-Exp-Fast-2025`, `EF2-Exp`, `EF2-Exp-2025`), `num_loops = 3`, `num_sampling_steps = 200` | Runs forward-only on `best_sequences` (selected by highest `iPTM` during `T < 0.05` tail) to produce `design.pdb` + `critics.json`. |

#### 2.5.3 Primitive Reuse Map
- **EXTRAORDINARY REUSE — ~85% of the full forward+backward CUDA graph ALREADY EXISTS in `third_party/colabfold-cuda/`:**
  - `third_party/colabfold-cuda/grad/plm.cuh`: Full differentiable forward + backward of **ESM-C** (including exact RoPE backward, QK-LN, SwiGLU, `lm_head`, and `freezeParams()` skipping weight-gradient GEMMs)!
  - `third_party/colabfold-cuda/grad/ef2trunk.cuh`: Full differentiable forward + backward of **ESMFold2's LM `Shim`** (multi-layer combine, `[s_i * s_j | s_i - s_j]` pair MLP recomputed blockwise on backward, `parcae` / experimental recycle loop, 24-block TriMul+Transition pair stack via `grad/af3.cuh`, and distogram head)!
  - `third_party/colabfold-cuda/grad/core.cuh`: `freezeParams()` (1.37× FP32 / 1.17× BF16 backward speedup), `setDeterministic(true)` (fixed-point `FixedSum` reductions for bitwise reproducibility), activation recomputation (`grad/ef2trunk.cuh` saves only pair loop boundary states), and CUDA Graph capture!
  - `third_party/colabfold-cuda/cf-ef2` (wired in Wave 1): Runs the final `T < 0.05` confidence/structure steps AND all 4 hero critic refolds natively (and shares resident quantized/FP16 `ESMC-6B` weights so 6B weights fit comfortably even on 40–48 GB GPUs!).
- **What `vprot-ef2inv` adds (~600 LOC):**
  1. Continuous-logit embedding matmul (`softmax(logits / T) @ E_embed`) + straight-through masked ESMC pseudo-perplexity forward/backward (`n_passes = 4`).
  2. Differentiable distogram losses (`intra_contact`, `inter_contact`, `glob`, `epitope` with `masked_min_k` backward) in pure CUDA (`ef2inv_losses.cuh`).
  3. Cosine-temperature SGD optimizer loop + replicate switching (`Fast` vs `Fast-Cutoff2025`) + `cf-ef2` critic scoring handoff.

#### 2.5.4 File Layout, `.cudw` Packer & FP32 Oracle Gate
- **Proposed Layout (`csrc/cuda/ef2inv/`):**
  - `csrc/cuda/ef2inv/CMakeLists.txt` (targets `vprot_ef2inv`, `vprot-ef2inv`)
  - `csrc/cuda/ef2inv/ef2inv_types.hpp` (target seq, hotspots, minibinder/antibody prompt templates, loss weights, step schedule)
  - `csrc/cuda/ef2inv/ef2inv_losses.cuh` (CUDA forward + exact backward of `binned_entropy`, `masked_min_k`, `intra_contact`, `inter_contact`, `glob`, `epitope`, `esmc_pseudoperplexity_nll`, L2 `normalized_gradient_tensor`)
  - `csrc/cuda/ef2inv/ef2inv_engine.cu` (wraps `third_party/colabfold-cuda/grad/{plm.cuh,ef2trunk.cuh}` with `freezeParams` + `setDeterministic` + `VmmArena`, plus `cf-ef2` critic scoring)
  - `csrc/cuda/ef2inv/ef2inv_main.cu` (CLI + `--serve` daemon: `ping`, `design`, `trim`, `quit`)
  - `scripts/pack_ef2inv.py` (converts HF `biohub/ESMC-6B` + 4× `ESMFold2-Experimental*` safetensors into `.cudw` or LocalFold-compatible slabs under `weights/ef2inv/`, with BF16/FP16 master option to cut `ESMC-6B` from `23.66 GiB` FP32 to `11.8 GiB` BF16 / `6.4 GiB` INT8-cached)
  - `tests/oracle_ef2inv.py`
- **FP32 Oracle Verification Fixture & Pass Criteria:**
  - Fixtures: (1) Short PD-L1 minibinder (`L_target=115, L_binder=40`, hotspots `Y39, M98`), (2) Trastuzumab scFv CDR-H3 mask (`gradient_mask` partial mutability).
  - Pass criteria (against Biohub PyTorch FP32 with `EF2INV-0003` RoPE fix enabled):
    - Single-step `distogram_logits` max abs diff `< 1e-4` (`--exact` FP32).
    - Single-step `structure_grad` (`∂L_struct / ∂logits`) and `plm_grad` (`∂L_plm / ∂logits`): cosine similarity `> 0.99999` (`--exact` FP32) and `> 0.99` (`--fast` BF16 vs FP32 oracle); finite-difference gradient check passes to `< 1e-5` in FP64 (`gradcheck.cuh`).
    - 10-step deterministic SGD trajectory (`--exact`): logits max abs diff `< 5e-4`, identical top-1 sequence.

---

### Model 6: `Mosaic` (`vprot-mosaic`)

#### 2.6.1 Upstream Provenance, Licensing & Weights
- **Upstream Repositories:**
  - `https://github.com/escalante-bio/mosaic`
    - Anthropic kit pin: `70fec525` (`v0.1.0`, bundled with `nboyd/joltz @ ed0f0425` and `escalante-bio/boltz @ 1acc397b`)
    - Current `main` head inspected: `42724be8d00d0e15ccefdd611142fdc4e870ab9f` (2026-12-12, migrates backends to `escalante-bio/jfold`, adding `protenij`, `jopenfold3`, `esmjfold2`, `atlasfold`, `rfd4-proteina`)
- **Code License:** MIT (`LICENSE`).
- **Weight Licenses & Sizes:**
  - **Boltz-2** (canonical Mosaic kit backend): MIT, `boltz2_conf.ckpt` (`521,023,231` params, SHA-256 `090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`, `~5 GB` with `mols.tar` CCD).
  - **ProteinMPNN / SolubleMPNN / AbMPNN** (bundled in `src/mosaic/proteinmpnn/weights/`): MIT (`6.68 MB`, `6.68 MB`, `20.06 MB`).
  - **Optional Multi-Model Backends:** AlphaFold2 (CC-BY-4.0), Protenix (`Apache-2.0`), OpenFold3 (`Apache-2.0`), ESMFold2 (Biohub Terms), AtlasFold (MIT), ESM-C / ESM-2 (MIT).

#### 2.6.2 Architecture Breakdown (Verified from `src/mosaic/{optimizers,structure_prediction}.py`, `src/mosaic/losses/*.py`, `src/mosaic/models/*.py`)
Unlike single-model engines, **Mosaic is a composable differentiable design framework** over a continuous relaxed sequence `x ∈ Δ^{N × 20}` (probability simplex). Users assemble a `LinearCombination` of `LossTerm`s spanning one or more structure predictors (multi-model / multi-state / off-target negative design!) plus sequence priors (`ProteinMPNN`, `ESMC`, `AbLang`, `TrigramLL`, `StabilityModel`), then optimize via:

| Component | Exact Upstream Mechanisms | Details |
|---|---|---|
| **Optimizers (`src/mosaic/optimizers.py`)** | `simplex_APGM` (default, `n_steps=150, stepsize=0.1, momentum=0.9`), `batched_simplex_APGM`, `biohub_optimizer`, `gradient_MCMC`, `batch_greedy_descent` | `simplex_APGM` runs Nesterov accelerated gradient descent with Euclidean projection `projection_simplex(V, z=1)` onto the 20-AA simplex per residue; supports 2-stage annealing (soft PSSM → discrete refinement). |
| **Differentiable Structure Losses (`losses/structure_prediction.py`)** | `WithinBinderContact`, `BinderTargetContact`, `DistogramRadiusOfGyration`, `MAERadiusOfGyration`, `HelixLoss`, `PLDDTLoss`, `WithinBinderPAE`, `BinderTargetPAE`, `TargetBinderPAE`, `IPTMLoss`, `DistogramIPTMProxy`, `BinderTargetIPTM`, `BinderPTMLoss`, `BinderTargetIPSAE`, `TargetBinderIPSAE`, `IPSAE_min`, `ActualRadiusOfGyration`, `pTMEnergy` | All computed from standardized `StructureModelOutput` (`distogram_logits`, `pae_logits`, `plddt_logits`, `backbone_coordinates`, `PAE_BINS = 0.25..31.75 step 0.5`). |
| **Auxiliary Sequence Losses** | `InverseFoldingSequenceRecovery(ProteinMPNN, temp=0.01)`, `FixedStructureInverseFoldingLL`, `ESMCPseudoLikelihood`, `ESM2PseudoLikelihood`, `AbLangPseudoLikelihood`, `TrigramLL`, `StabilityModel`, `NoCys`, `ClippedGradient` | Differentiated jointly with structure-model losses (e.g., Boltz-2 complex loss + Boltz-2 monomer loss + 5× SolubleMPNN + ESM-C + TrigramLL). |
| **Why Stock Mosaic Is Slow** | XLA compilation (2–10 min cold) + JAX BF16 Evoformer/Pairformer backward lacks fused TriMul/FlashPairAttn + activation checkpointing thrashing | Anthropic's kit gets `3.1×` on Boltz-2 alone by replacing JAX's Pairformer kernels; our native CUDA `grad/` library is already `3.7×–4.5×` faster than eager/compiled PyTorch and `1.6×–3.9×` faster than JAX with **zero JIT compile time**! |

#### 2.6.3 Primitive Reuse Map (Two-Tier Native Architecture)
Because Mosaic's power lies in **arbitrary user-composed Python/JAX objectives**, we recommend a **two-tier architecture** mirroring our shipped `BindCraft2` / `Germinal` pattern (`csrc/cuda/bindcraft2/`):

1. **Tier A — `vprot_mosaic_ffi` (Drop-In Native CUDA XLA FFI Custom Calls for JAX/Equinox `mosaic`):**
   - Directly follows `csrc/cuda/bindcraft2/src/bc2_design_trunk.cu` (`nanobind` + `XLA_FFI_Handler*` registered via `jax.ffi.register_ffi_target` with CUDA Graph command-buffer compatibility).
   - Wraps `third_party/colabfold-cuda/grad/` differentiable trunks with `freezeParams()` + `setDeterministic(true)` + `VmmArena` (`ARENA.growable()`):
     - **`vprot_boltz2_trunk_{fwd,bwd}`** (`grad/af3.cuh`, `family=boltz2`) — accelerates Boltz-2 Pairformer + MSA + Template + Distogram/Confidence backward in Mosaic's `Boltz2` model!
     - **`vprot_protenix_trunk_{fwd,bwd}`** (`grad/af3.cuh`, `family=protenix2`) — accelerates Mosaic's `Protenix` backend!
     - **`vprot_of3_trunk_{fwd,bwd}`** (`grad/af3.cuh`, `family=openbind0`) — accelerates Mosaic's `OpenFold3` backend!
     - **`vprot_ef2_trunk_{fwd,bwd}`** (`grad/ef2trunk.cuh` + `grad/plm.cuh`) — accelerates Mosaic's `ESMFold2` backend!
     - **`vprot_af2_trunk_{fwd,bwd}`** — **already shipped** in `csrc/cuda/bindcraft2/` (`bc2_af2_design_{fwd,bwd}`)!
   - Keeps 100% of Mosaic's composable Python/JAX loss ecosystem (`LinearCombination`, `simplex_APGM`, custom user scripts) intact while offloading `> 95%` of FLOPs to zero-compile native CUDA Graphs!
2. **Tier B — Standalone Zero-JAX `vprot-mosaic` CLI & `--serve` Daemon (Canonical Minibinder Preset):**
   - Pure C++/CUDA binary executing the canonical Boltz-2 + ProteinMPNN + `simplex_APGM` minibinder recipe (the exact Adaptyv Nipah winning & Anthropic kit recipe: `BinderTargetContact + WithinBinderContact + DistogramRg + HelixLoss + PLDDTLoss + BinderTargetPAE + InverseFoldingSequenceRecovery`) with resident `cf-af3 --model=boltz2` refolding and zero Python/JAX overhead.

#### 2.6.4 File Layout, `.cudw` Packer & FP32 Oracle Gate
- **Proposed Layout (`csrc/cuda/mosaic/` + `vprot/design/mosaic/`):**
  - `csrc/cuda/mosaic/CMakeLists.txt` (targets `vprot_mosaic_core`, `vprot_mosaic_ffi` nanobind extension, `vprot-mosaic` standalone binary)
  - `csrc/cuda/mosaic/include/mosaic_trunks.hpp` (unified differentiable trunk pool for Boltz-2, Protenix-2, OpenFold3, AF2, ESMFold2 via `colabfold-cuda/grad/`)
  - `csrc/cuda/mosaic/src/mosaic_trunks.cu` (resident frozen weight pools, `LruGraphPool` fwd/bwd graph capture, `VmmArena`, graded activation keep tiers)
  - `csrc/cuda/mosaic/src/mosaic_ffi.cpp` (`nanobind` XLA FFI registration matching `csrc/cuda/bindcraft2/src/bindings.cpp`)
  - `csrc/cuda/mosaic/src/mosaic_losses.cuh` (standalone CUDA forward+backward for `BinderTargetContact`, `WithinBinderContact`, `DistogramRg`, `HelixLoss`, `PLDDTLoss`, `PAE/iPTM/iPSAE`, `simplex_APGM` projector)
  - `csrc/cuda/mosaic/src/mosaic_main.cu` (standalone zero-JAX CLI + `--serve` daemon: `ping`, `design`, `trim`, `quit`)
  - `vprot/design/mosaic/accelerate.py` (monkey-patches / wraps `mosaic.models.{boltz2,af2,protenix,openfold3,esmfold2}` to dispatch through `vprot_mosaic_ffi`, mirroring `vprot.design.bindcraft2`)
  - `scripts/pack_mosaic.py` (reuses existing `boltz2` / `protenix2` / `mpnn` weight bundles; packs `boltz2_conf.ckpt` → `weights/mosaic/boltz2_grad.cudw` or symlinks LocalFold float32/int8 bundle)
  - `tests/oracle_mosaic.py`
- **FP32 Oracle Verification Fixture & Pass Criteria:**
  - Fixtures: (1) Barstar target (`L_target=89`, `L_binder=80`, no MSA, Anthropic kit demo), (2) PD-L1 target (`L_target=115`, `L_binder=75`, with epitope hotspots + SolubleMPNN).
  - Pass criteria (against stock JAX `mosaic` with `jax.default_matmul_precision('highest')` FP32):
    - Boltz-2 trunk `(s, z, distogram, pae, plddt)` forward max abs diff `< 1e-4` (`--exact` FP32).
    - Input PSSM gradient `∂L / ∂x` (`[80, 20]`) cosine similarity `> 0.9999` (`--exact` FP32) and `> 0.95` (`--fast` BF16 vs FP32 reference; note: `grad/README.md` documents ~12–15% relative BF16 drift over 48 blocks in both JAX and CUDA, so BF16 is gated against FP32).
    - Bitwise determinism check (`setDeterministic(true)`): `0 / (80 × 20)` differing bits across repeated runs and CUDA Graph replays.

---

### Model 7: `AtlasFold` / `AtlasFold-M` (`vprot-atlasfold`)

#### 2.7.1 Upstream Provenance, Licensing & Weights
- **Upstream Repository:** `https://github.com/SeonghwanSeo/atlasfold` (bioRxiv [`10.64898/2026.09.04.749352`](https://www.biorxiv.org/content/10.64898/2026.09.04.749352v2))
- **Pinned Commits:**
  - Anthropic kit pin: `992067e67df29b665c501e0d2e9ead9dd4ba9b69` (tag `v1.0.0`)
  - Upstream `main` head inspected: `e7d0421006f112c36f66b64c6a890e4ff11bb3cb` (tag `v1.1.3`, raises max templates to 3)
- **Code & Weight License:** **MIT** (explicitly covers code, weights, and datasets).
- **Checkpoints & Sizes (Verified from `atlasfold/stock/PINS.json`, total `7.87 GB`):**
  1. `SeonghwanSeo/atlaslm-3b-base` (rev `109c9290c7e7`): `weights/atlaslm_3b_base.pth` — `6,128,042,331` bytes (`5.71 GiB`, SHA-256 `8097cc4a234853f19ca97435844829d84fe7f13215c900e74659fa9682cc0ddb`). *(Optional `atlaslm-600m-base`: `d_model=1152, n_heads=18, n_layers=36`.)*
  2. `SeonghwanSeo/atlasfold-260703` (rev `d6e6193bb51e`, monomer): `weights/atlasfold-260703.pth` — `859,549,307` bytes (`819.7 MiB`, SHA-256 `cbadb227d40e801a3d268d6e884e6ed3c6b9fb89d558739fcf5970492732e5ea`).
  3. `SeonghwanSeo/atlasfold-m-260725` (rev `f6e129729927`, multimer): `weights/atlasfold-m-260725.pth` — `881,306,737` bytes (`840.5 MiB`, SHA-256 `210e3e9cfaac92d276ae44910d9b66d0673ecd5c225261e64dccf58c8dfe123a`).

#### 2.7.2 Architecture Breakdown (Verified from `src/atlaslm/{model,pretrained,layers/transformer_stack}.py`, `src/atlasfold/configs/{atlasfold,atlasfold_multimer}.py`, `src/atlasfold/model/{model,model_multimer,network/*}.py`)
**Key Discovery:** `AtlasLM-3B` is **architecturally 100% identical to ESM-C** (`Reference: "https://github.com/evolutionaryscale/esm"`), except AtlasFold reads **both** all 49 hidden states (weighted sum via `lm_layer_weights`) **and** all 48 layers' per-head attention maps (`proj_lm_attn[l]: LinearNoBias(36, 128)` summed into `z_lm`)!

| Component | Monomer (`atlasfold-260703`) | Multimer (`atlasfold-m-260725`) | Key Operations & Details |
|---|---|---|---|
| **Frozen PLM (`AtlasLM-3B`)** | `d_model = 2304`, `n_heads = 36` (`d_head = 64`), `n_layers = 48`, `vocab = 64`, `expansion_ratio = 8/3` (`ffn = 6144`), `qk_layernorm = True`, `bias = False`, RoPE, `residue_scaling = sqrt(48/36)` | Identical (`AtlasLM-3B` shared resident!) | Emits `hidden_states[0..48]` → `softmax(lm_layer_weights)` weighted sum → `LN` → 2-layer ReLU MLP (`2304 -> 768 -> 768`) = `s_lm`. Emits attention weights `A_l: [L, L, 36]` → `sum_l Linear(36 -> 128)(A_l)` → `LN` + 2-layer ReLU MLP = `z_lm`. (Multimer runs `mlm_prob = 0.2` / monomer `0.15` mask recycling.) |
| **Input & Recycling** | `channel_s = 384`, `channel_s_lm = 768`, `channel_z = 128`, `RelativePositionEncoding(r_max=32, s_max=2)`, `num_recycles = 4` (5 passes) | Same + `num_recycles = 10` (11 passes) + **`TemplateModule`** (`2` blocks, `channel_template = 64`, `num_tri_heads = 4`, 39 dist bins `3.25–50.75 Å`, up to 3 templates) | `s_init = Linear(21, 384)`, `z_init = Linear(21, 256)` outer sum + `z_rel_pos`. Recycle adds `Linear(LN(s))` and `Linear(LN(z))`. |
| **LMStack** | `num_lm_blocks = 4`, `channel_s = 768`, `channel_z = 128`, `num_heads = 16`, `num_tri_heads = 4` | Identical | Full `PairBlock`: `PairwiseProdDiff` (`[s_i - s_j \| s_i * s_j]` → `z`), `TriMulOut/In`, `TriAttnStart/End`, `PairTransition(4×)`, `SelfAttention(pair_bias)` + `SingleTransition(4×)`. Projects `s_lm (768) -> s (384)` and `z_lm -> z`. |
| **PairformerStack** (`main_stack`) | `num_blocks = 48`, `channel_s = 384`, `channel_z = 128`, `num_heads = 16`, `num_tri_heads = 4`, **`num_pair_to_single_blocks = 12`** | Identical | First **36 blocks** are **pair-only** (`TriMulOut/In + TriAttnStart/End + PairTransition`); only the **last 12 blocks** update `s` (`pair_to_single = True`)! Saves ~25% of trunk compute vs full 48-block AF3 Pairformer. |
| **DiffusionHead** (`atom14`) | `channel_a = 768`, `channel_atom = 96`, `channel_cond = 384`, `num_blocks = 12` (`16` heads), `num_atom_blocks = 3` (`2` heads, `d_head = 48`), `channel_atompair = 14`, local window `W = 4, max_r = 4` | Identical | AF3 EDM denoiser (`sigma_data = 16`, `sigma_min = 4e-4`, `sigma_max = 160`, `rho = 7`, `gamma_0 = 0.8`, `gamma_min = 1.0`, `noise_scale = 1.003`, `step_scale = 1.5`). Default steps: monomer `20` (`L<=512`) / `30` (`L<=1024`) / `100` (`L>1024`), multimer `200`, `num_samples = 5`. |
| **Distogram & Confidence Heads** | Distogram: `64` bins (`2–22 Å`). Confidence: **`2` PairBlocks**, `50` pLDDT bins, `64` PAE bins (`max=32 Å`). | Confidence: **`4` PairBlocks**, adds `64` PDE bins (`max=32 Å`), computes `pTM` / `ipTM` / ranking score. | Runs on each diffusion sample's predicted Cβ distogram (`39` bins, `3.25–50.75 Å`). |

#### 2.7.3 Primitive Reuse Map
- **`AtlasLM-3B` → Direct reuse of Wave 1 `vprot-esmc` (`csrc/cuda/plm/`):**
  - Identical SwiGLU/QK-LN/RoPE/residue-scaling transformer! Add one small **fused attention-projection epilogue** inside `esmc` attention (`attn_probs[h, i, j] @ W_proj_lm_attn[l, h, c] -> z_lm[i, j, c]`) that accumulates directly into `z_lm[L, L, 128]` **on-the-fly per layer without ever materializing all `[48, 36, L, L]` attention tensors** (saving `27.6 GB` of VRAM at `L = 2048`!).
  - Supports INT8 weight-only resident storage for `AtlasLM-3B` (cutting `6.13 GB` → `3.1 GB`, matching `cf-ef2`'s `ESMC-6B` pattern).
- **Trunk (`LMStack` + 48-block `PairformerStack` + `TemplateModule` + `ConfidenceHead`):**
  - **100% direct reuse** of `csrc/cuda/common/{fused_trimul,flash_pair_attn,fused_transition}.cuh` (and `third_party/colabfold-cuda/af3/src/{pairtrack.cuh,fusedtriangle.cuh,flash.cuh}` for Hopper `sm_90` / Blackwell `sm_120` persistent kernels!).
  - `PairwiseProdDiff` (`[s_i - s_j | s_i * s_j]`) is a single ~40-line fused kernel (identical to `ef2/src/shim.cuh`).
- **DiffusionHead (`atom14`, 3/12/3):**
  - Direct reuse of `csrc/cuda/boltzgen/boltzgen_diffusion.cu` (12-block `DiffusionTransformer` `c_a=768, 16 heads` + EDM sampler + `LruGraphPool` capture) paired with a specialized `atom14` local-window (`W=4` residues × `14` atoms = `56` query atoms × `168` key atoms, `c_atom=96, 2 heads`) kernel.

#### 2.7.4 File Layout, `.cudw` Packer & FP32 Oracle Gate
- **Proposed Layout (`csrc/cuda/atlasfold/`):**
  - `csrc/cuda/atlasfold/CMakeLists.txt` (targets `vprot_atlasfold`, `vprot-atlasfold`)
  - `csrc/cuda/atlasfold/atlasfold_types.hpp` (monomer/multimer configs, template input, `SamplingConfig`)
  - `csrc/cuda/atlasfold/atlasfold_weights.cuh` (separate `atlaslm_3b.cudw` shared between monomer & multimer + `atlasfold_monomer.cudw` / `atlasfold_multimer.cudw`)
  - `csrc/cuda/atlasfold/atlaslm_runner.cu` (reuses `csrc/cuda/plm/` ESM-C kernels + fused on-the-fly `attn -> z_lm` accumulation)
  - `csrc/cuda/atlasfold/atlasfold_trunk.cu` (`LMStack` 4B + `PairformerStack` 48B + `TemplateModule` 2B + `ConfidenceHead` 2B/4B reusing `fused_trimul.cuh`, `flash_pair_attn.cuh`, `fused_transition.cuh`)
  - `csrc/cuda/atlasfold/atlasfold_diffusion.cu` (`atom14` `AtomEncoder`/`AtomDecoder` 3B + `DiffusionTransformer` 12B + EDM sampler + `LruGraphPool` + batched 5-sample rollout)
  - `csrc/cuda/atlasfold/atlasfold_main.cu` (CLI `monomer|multimer|serve` + JSON-over-stdio daemon: `ping`, `fold`, `trim`, `quit`)
  - `scripts/pack_atlasfold.py` (packs `atlaslm_3b_base.pth` → `weights/atlasfold/atlaslm_3b.cudw`, `atlasfold-260703.pth` → `atlasfold_monomer.cudw`, `atlasfold-m-260725.pth` → `atlasfold_multimer.cudw`)
  - `tests/oracle_atlasfold.py`
- **FP32 Oracle Verification Fixture & Pass Criteria:**
  - Fixtures: (1) Monomer `6MRR` (`L=68`) and `5CAJ` (`L=261`), (2) Multimer `1BRS` barnase–barstar (`110:89`, Anthropic kit example, expected `avg_plddt ≈ 98`), (3) Multimer with 1 crystal template.
  - Pass criteria:
    - `AtlasLM-3B` `(s_lm, z_lm)` max abs diff `< 1e-4` (`--exact` FP32) / `< 1e-2` (`--fast` BF16).
    - Trunk `(s, z, distogram)` max abs diff `< 1e-4` (`--exact` FP32); single EDM denoiser step all-atom RMSD `< 0.005 Å` (`--exact`).
    - End-to-end folded `1BRS` complex (`--exact` and `--fast`): `Cα` RMSD to crystal `< 1.0 Å`, `|Δavg_plddt| < 0.1` (`--exact`) / `< 0.5` (`--fast`), `|ΔipTM| < 2e-3`.

---

## 3. Recommended Wave 2 Swarm Launch Plan

### 3.1 Non-Overlapping Parallel Author Tracks

To maximize parallelism with **zero file-ownership conflicts**, split Wave 2 into **5 independent author tracks** plus **1 integrator/wiring track** and **1 GPU Slurm verifier** (mirroring Wave 1's proven architecture):

| Priority / Wave | Track Name | Model(s) Owned | Exclusive Owned Paths (Write) | Read-Only Dependencies | Complexity & Est. Effort |
|---|---|---|---|---|---|
| **P1 (Fastest Win)** | `pxdesign-author` | **`vprot-pxdesign`** | `csrc/cuda/pxdesign/`, `scripts/pack_pxdesign.py`, `tests/oracle_pxdesign.py` | `csrc/cuda/{common,boltzgen}/`, `third_party/colabfold-cuda/af3/src/` | **Low–Medium** (~1,500 LOC; ~90% diffusion reuse from BoltzGen/AF3) |
| **P1 (Fastest Win)** | `genie3-author` | **`vprot-genie3`** | `csrc/cuda/genie3/`, `scripts/pack_genie3.py`, `tests/oracle_genie3.py` | `csrc/cuda/common/` (`fused_trimul`, `fused_transition`), `third_party/colabfold-cuda/af2/` | **Medium** (~1,800 LOC; compact 331 MB ckpt, 7.5× speedup upside) |
| **P1 (High Impact)** | `atlasfold-author` | **`vprot-atlasfold`** | `csrc/cuda/atlasfold/`, `scripts/pack_atlasfold.py`, `tests/oracle_atlasfold.py` | `csrc/cuda/{common,plm,boltzgen}/` (`vprot-esmc` reuse!) | **Medium–High** (~2,600 LOC; shares ESM-C + Pairformer + EDM; MIT) |
| **P2 (All-Atom Gen)** | `rfd3-author` | **`vprot-rfd3`** | `csrc/cuda/rfd3/`, `scripts/pack_rfd3.py`, `tests/oracle_rfd3.py` | `csrc/cuda/{common,boltzgen}/` | **High** (~3,000 LOC; sparse `K=128` gather atom attn, cross-attn upcast/downcast, symmetry, CFG, AtomWorks featurizer) |
| **P2 (Flow Gen)** | `complexa-author` | **`vprot-complexa`** | `csrc/cuda/complexa/`, `vprot/design/complexa/`, `scripts/pack_complexa.py`, `tests/oracle_complexa.py` | `csrc/cuda/common/`, `third_party/colabfold-cuda/rfd4p/src/` | **Medium–High** (~2,400 LOC; direct sibling of `cf-rfd4p`, dual-modality flow matching + AE + search orchestrator) |
| **P3 (Diff Halluc.)** | `diff-halluc-author` *(or split 2A/2B)* | **`vprot-ef2inv`** + **`vprot-mosaic`** | `csrc/cuda/ef2inv/`, `csrc/cuda/mosaic/`, `vprot/design/mosaic/`, `scripts/pack_{ef2inv,mosaic}.py`, `tests/oracle_{ef2inv,mosaic}.py` | `third_party/colabfold-cuda/grad/` (`ef2trunk`, `plm`, `af3`, `af2`), `csrc/cuda/bindcraft2/`, `csrc/cuda/mpnn/` | **High** (~3,200 LOC combined; both share `colabfold-cuda/grad/` backward engine + `freezeParams` + `setDeterministic`) |
| **P4 (Integration)** | `wave2-wire` | Serving, CLI, root `CMakeLists.txt` | `CMakeLists.txt`, `vprot/serve/{vram_manager,workers,server}.py`, `vprot/client.py`, `tests/test_wave2_wiring.py` | Daemon `--serve` JSON specs posted by all 6 tracks | **Low–Medium** (run once author tracks finalize `--serve` schemas) |
| **Continuous** | `verifier` | GPU parity, build & regression gate | `tmp/swarm_verify/`, `documentation/<date>.md` | All `tests/oracle_*.py` | Continuous per-track GPU parity sign-off |

> [!TIP]
> **Optimal 2-Batch Scheduling (Respecting GPU & Quota Budgets):**
> - **Wave 2A (Launch immediately after Wave 1 merges):** `pxdesign-author`, `genie3-author`, `atlasfold-author`, `complexa-author` + `verifier` — all 4 are forward-only inference/generation engines with high kernel reuse (`boltzgen`, `rfd4p`, `esmc`, `fused_trimul`) and permissive licenses (MIT / Apache-2.0 / NVIDIA Open Model).
> - **Wave 2B (Launch once Wave 2A lands):** `rfd3-author` (most intricate featurization: AtomWorks all-atom + symmetry + CFG), `ef2inv-author` + `mosaic-author` (split into 2 dedicated differentiable-grad authors sharing `colabfold-cuda/grad/` read-only), and `wave2-wire` (root `CMakeLists.txt` + `vprot serve` `/v1/fold` & `/v1/design` endpoints + `VProtClient` updates).

### 3.2 Standardized `--serve` IPC Protocol Across All Wave 2 Daemons

To prevent schema drift with `wave2-wire` (`vprot/serve/workers.py`), every Wave 2 native binary MUST implement `csrc/common/serve_ipc.hpp` JSON-over-stdio with these exact operations:

| Engine | CLI Daemon Invocation | Supported JSON `op`s | Core Request Fields | Core Response Fields |
|---|---|---|---|---|
| `vprot-rfd3` | `vprot-rfd3 serve --weights <cudw> [--exact]` | `ping`, `design`, `trim`, `quit` | `spec_json`, `input_pdb`, `n_designs`, `steps`, `seed`, `symmetry`, `cfg_scale` | `pdbs[]`, `cifs[]`, `metrics[]`, `elapsed_ms` |
| `vprot-genie3` | `vprot-genie3 serve --weights <cudw> [--exact]` | `ping`, `design`, `trim`, `quit` | `mode` (`uncond\|motif\|binder`), `length`, `target_pdb`, `hotspots`, `steps`, `n_designs`, `seed`, `predict_sequence` | `pdbs[]`, `sequences[]`, `elapsed_ms` |
| `vprot-complexa` | `vprot-complexa serve --weights <denoiser.cudw> --ae <ae.cudw> [--exact]` | `ping`, `design`, `decode`, `trim`, `quit` | `target_pdb`, `hotspots`, `binder_length`, `steps`, `n_designs`, `seed` | `pdbs[]`, `sequences[]`, `elapsed_ms` |
| `vprot-pxdesign` | `vprot-pxdesign serve --weights <cudw> [--exact]` | `ping`, `design`, `trim`, `quit` | `target_cif`, `hotspots`, `binder_length`, `steps`, `n_designs`, `seed` | `pdbs[]`, `cifs[]`, `elapsed_ms` |
| `vprot-ef2inv` | `vprot-ef2inv serve --esmc <cudw> --ef2 <dir> [--exact]` | `ping`, `design`, `trim`, `quit` | `target_sequence`, `hotspots`, `prompt` (`minibinder\|trastuzumab_framework_vhvl\|...`), `binder_len`, `steps`, `seed` | `best_sequence`, `pdb`, `critics`, `trajectory_summary`, `elapsed_ms` |
| `vprot-mosaic` | `vprot-mosaic serve --backend boltz2 --weights <dir> [--exact]` | `ping`, `design`, `trim`, `quit` | `target_sequence`, `msa_a3m`, `binder_length`, `epitope`, `loss_weights`, `steps`, `seed` | `best_sequence`, `pssm`, `refold_iptm`, `pdb`, `elapsed_ms` |
| `vprot-atlasfold` | `vprot-atlasfold serve --lm <lm.cudw> --weights <fold.cudw> --mode monomer\|multimer [--exact]` | `ping`, `fold`, `trim`, `quit` | `sequences[]`, `templates[]`, `num_recycles`, `num_samples`, `num_steps`, `seed` | `cifs[]`, `best_cif`, `avg_plddt`, `ptm`, `iptm`, `pae`, `elapsed_ms` |

### 3.3 Shared Quality & Verification Checklist (Mandatory for Every Track)
1. **Cache & Weight Storage Hygiene:** Redirect `TMPDIR`, `HF_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `TORCH_HOME` to workspace `tmp/` (never pollute user home directories). Store all packed checkpoints under `weights/<model>/`.
2. **Standalone Build Isolation:** Each author builds in `build_<model>/` via `csrc/cuda/<model>/CMakeLists.txt` (targeting `sm_80;89;90;120`) without touching root `CMakeLists.txt`; leave a concise integration patch note for `wave2-wire`.
3. **Strict Dual-Mode Verification:** Every track MUST pass its `tests/oracle_<model>.py` on GPU in both `--exact` (FP32 `CUBLAS_PEDANTIC_MATH`, deterministic) and `--fast` (BF16 Tensor Cores + CUDA Graphs + `VmmArena` `trim` reclamation check) before handoff.
4. **License & Third-Party Notice Hygiene:** Keep `NOTICE` and `docs/licensing.md` updated for every newly integrated weight license (especially `NVIDIA Open Model License` for Proteina-Complexa and `Biohub ESM Model Terms` for `ef2inv`, which require end-user acceptance on download).
