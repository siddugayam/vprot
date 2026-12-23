# vProt Apple Silicon Metal Backend (`csrc/metal/`)

`vProt` provides a complete, standalone **native Apple Silicon Metal backend** (`arm64`, M1–M4) covering every engine in the suite:

- **v0.2 Core Suite:** `ProteinMPNN` / `SolubleMPNN` / `AbMPNN` (`vprot-mpnn`), `BoltzIF` (`vprot-boltzif`), `BoltzGen-1` (`vprot-boltzgen`), `RFantibody` (`vprot-rfdiff`, `vprot-rf2`, `vprot-rfab`, `vprot-test-se3`), `vprot-relax` (Amber99SB L-BFGS), `BindCraft2`, `Germinal`, `Germinal-multi`, `cf-af2` / `cf-af3` (via `third_party/colabfold-metal`), and resident `vprot serve` daemons.
- **v0.3 Model Expansion (13/13 Native Metal Engines + `cf-ef2`):** `ESM-C` (`vprot-esmc`), `ProGen2` (`vprot-progen2`), `ESM-IF1` (`vprot-esm-if1`), `Caliby` (`vprot-caliby`), `RFdiffusion v1` (`vprot-rfdiff1`), `AF2 Initial Guess` (`vprot-af2ig` / `_core_af2ig`), `PXDesign` (`vprot-pxdesign`), `RFdiffusion3` (`vprot-rfd3`), `Genie 3` (`vprot-genie3`), `Proteina-Complexa` (`vprot-complexa`), `AtlasFold` + `AtlasLM-3B` (`vprot-atlasfold`), `ESMFold2 Binder Design` (`vprot-ef2inv`), `Mosaic` (`vprot-mosaic` Tier B CLI/serve + Tier A JAX XLA FFI `_core`), and `ESMFold2` (`cf-ef2` via `third_party/colabfold-metal`).

It reuses the exact same `.cudw` packed weight format, shared C++20 headers (`csrc/common/{cudw_reader.hpp,pdb_quiver.hpp,serve_ipc.hpp}`), and Python orchestration (`vprot/`) as the CUDA backend, while requiring **only Xcode Command Line Tools** (no full `Xcode.app`, no CUDA, no PyRosetta, no DGL).

---

## 1. Architecture & Design Choices

| Component | Path | Metal Strategy |
|---|---|---|
| **Runtime MSL & Context** | `csrc/metal/common/{metal_ctx.hpp,metal_ctx.mm,common_math.metal,common_ops.metal,embed_msl.py}` | Embeds `.metal` shader sources into C++ string literals at build time (`embed_msl.py` automatically resolves `#include "common_math.metal"` with include-once guards) and compiles them via `newLibraryWithSource:` at runtime (`MTLMathModeSafe` on macOS 15+ for `--exact`), eliminating the full `Xcode.app` / `xcrun metal` dependency. |
| **Shared Math & PRNG Layer** | `csrc/metal/common/{common_math.metal,common_ops.metal}` | Canonical inline MSL math/PRNG prelude (`vprot_erf_exact` `<= 1 ULP`, `vprot_gelu_exact`, `vprot_gelu_exact_grad`, `vprot_sigmoid`, `vprot_sigmoid_safe`, `vprot_silu`, `vprot_philox4x32_10`, `vprot_box_muller`, `vprot_splitmix64`) and shared kernels (`rmsnorm_f32_kernel`, `swiglu_split_{f32,f16}_kernel`, `swiglu_pair_f32_kernel`) deduplicated across 9 v0.3 engine directories (12 binaries, `~400` duplicate MSL lines removed). |
| **Unified Memory Arenas** | `csrc/metal/common/metal_ctx.hpp` | Zero-copy `MTLResourceStorageModeShared` flat weight slabs and bump-allocated scratch arenas (`MetalArena` / `ChunkedArena`) with `recommendedMaxWorkingSetSize` and `currentAllocatedSize` reporting for `vprot serve` VRAM budgets. |
| **GEMM & Micro-Kernels** | `csrc/metal/common/metal_ctx.mm` | Cached `MPSMatrixMultiplication` plans (`FP32` and `FP16->FP32`) paired with fused small-`M` (`M <= 16`) simdgroup-reduction kernels inside a single `MTLComputeCommandEncoder` (zero encoder switches + fused bias/ReLU/GELU). |
| **pLMs & Sequence Scoring** | `csrc/metal/plm/` | Native Metal `vprot-esmc` (`300M`/`600M`/`6B` with RoPE + SwiGLU + multi-chain `seq_ids`) and `vprot-progen2` (causal attention + KV-cache decode + bidirectional scoring) with resident `--serve` daemons (`POST /v1/embed`). |
| **Inverse Folding** | `csrc/metal/mpnn/`, `csrc/metal/boltzgen/boltzif_*`, `csrc/metal/invfold/` | Standalone `vprot-mpnn` (single-state & tied multi-state `AbMPNN`), `vprot-boltzif` (all-atom protein/ligand/NA), `vprot-esm-if1` (GVP-Transformer), and `vprot-caliby` (Potts MPNN) with native `--serve` JSON-stdio daemons. |
| **Diffusion & Flow Matching** | `csrc/metal/{boltzgen,rfantibody,rfdiff1,pxdesign,genie3,complexa,rfd3}/` | Native Metal `vprot-boltzgen`, `vprot-rfab` (`RFdiffusion_Ab` + `RF2_Ab` + zero-DGL SE(3)-Transformer), `vprot-rfdiff1`, `vprot-pxdesign`, `vprot-genie3`, `vprot-complexa` (flow-matching + 12L AE decoder), and `vprot-rfd3` (all-atom diffusion + C3 symmetry + CFG). |
| **Structure Prediction & Folding** | `csrc/metal/atlasfold/`, `third_party/colabfold-metal/` | Native Metal `vprot-atlasfold` (`AtlasLM-3B` + Monomer/Multimer/TemplateModule) plus resident Metal `cf-af2`, `cf-af3` (11 dialects incl. `boltz2`), and `cf-ef2` (`ESMFold2`), all auto-discovered on macOS by `vprot/runtime.py`. |
| **Differentiable Design & Scoring** | `csrc/metal/{bindcraft2,af2ig,ef2inv,mosaic}/` | Native Metal AF2-Multimer/PTM (`vprot/design/bindcraft2/_core*.so`), AF2 Initial Guess (`vprot/design/af2ig/_core_af2ig*.so`), `vprot-ef2inv` (differentiable ESMC + 24L ESMFold2 trunk), and `vprot-mosaic` (Tier B CLI/serve + Tier A JAX CPU-platform XLA FFI `vprot/design/mosaic/_core*.so`), all with zero floating-point atomics and watchdog-safe command buffer flushing. |
| **Amber99SB Physics** | `csrc/metal/relax/relax_main.mm` | Native Metal heavy-atom Amber99SB L-BFGS relaxer (`vprot-relax`) built on `third_party/colabfold-metal` kernels with `--serve` IPC. |

### Two-Mode Precision Contract on Metal

- **`--exact`**: Strict IEEE FP32 (`MTLMathModeSafe` + FP32 `MPSMatrixMultiplication` + FP32 norms/accumulators), verified against upstream PyTorch/JAX CPU FP32 (`allow_tf32=False`) oracles.
- **`--fast` (default)**: Uses fused small-`M` FP16-weight kernels (`M <= 16`) and FP16 `MPSMatrixMultiplication` where verified faster and accurate (`N >= 512, K >= 256, >= 128M MACs` in general linear ops; single-output zero-dual-write FP16 forward in `bc2_af2_forward`).
- **Differentiable multi-block backward (`BindCraft2`, `Germinal`, `vprot-ef2inv`, `vprot-mosaic`)**: Intentionally executes backward rematerialization in strict FP32 on Metal (`grad cos = 0.999997..1.000000`). Apple Silicon MPS does not expose native BF16 GEMM, and empirical testing on `hPDL1` (`L=194, nr=1`) showed that mixing an FP16 forward tape with FP32 backward rematerialization degraded 48-block Evoformer gradient cosine (`-0.15`) with no wall-time speedup (`0.98×`).

---

## 2. Installation & Build (macOS Apple Silicon)

**Prerequisites:** macOS 14+ on Apple Silicon (M1–M4), Xcode Command Line Tools (`xcode-select --install`), CMake ≥ 3.24, Python 3.12+.

```bash
# 1. Clone with submodules and install Python package + JAX CPU host runtime
git clone --recursive https://github.com/vbio-project/vprot.git
cd vprot
pip install -e ".[dev]" "jax>=0.11"

# 2. Build all 20 CMake Metal binaries + 3 nanobind XLA FFI/Metal extensions + colabfold-metal (cf-af2/cf-af3/cf-ef2)
bash vprot/_build/build_ext.sh --all

# Or build individual components:
#   cmake -S . -B build && cmake --build build -j4   # all 20 build/vprot-* Metal binaries
#   bash vprot/_build/build_ext.sh                        # _core (BindCraft2), _core_af2ig, mosaic/_core
#   bash third_party/colabfold-metal/build.sh featurise af2 af3 ef2

# 3. Download & pack model weights (identical .cudw format to CUDA; never bundled)
vprot weights setup --engine all

# 4. Verify Metal GPU, all 23 native binaries (20 vprot-* + 3 cf-*), and engines
vprot info
vprot engines
```

---

## 3. Strict IEEE FP32 Oracle Parity (`--exact` vs Upstream PyTorch / JAX CPU)

All parity tests were verified locally on an Apple M4 Pro (48 GB unified memory, macOS 15.6, AppleClang 17.0.0) against upstream PyTorch (`allow_tf32=False`) or JAX CPU FP32 reference outputs.

### v0.2 Core Engines

| Engine / Case | Shape / Configuration | Verified Parity Metrics |
|---|---|---|
| **ProteinMPNN VHH** (`nb_des_0.pdb`) | `L=364, B=4, K=48` | `E_idx` `17472/17472`, `h_V` `2.71e-6`, `h_E` `6.44e-6`, `logits` `1.55e-5`, greedy **`1456/1456` (100%)** |
| **ProteinMPNN Fab** (`ab_des_0.pdb`) | `L=478, B=4, K=48` | `E_idx` `22944/22944`, `h_V` `1.73e-6`, `h_E` `8.58e-6`, `logits` `2.00e-5`, greedy **`1912/1912` (100%)** |
| **AbMPNN Multistate** (`abmpnn.cudw`) | `S=2, G=12` (`[1,1]` & `[1,0.5]`) | Greedy probs **`0.000e+00`**, greedy **`12/12` (100%)**; `T=0.2` step-0 probs `3.27e-5` |
| **BoltzIF Protein** (`1brs.yaml`) | `M=1536, N=197, Nv=195` | `s_inputs` `4.77e-7`, `s_enc` `1.18e-6`, `z_enc` `3.52e-6`, `logits` `1.72e-5`, greedy **`197/197` (100%)**, `B=8` `0.000e+00` |
| **BoltzIF Protein+Ligand** (`4g37.yaml`) | `M=4256, N=576, Nv=560` | `s_inputs` `1.73e-6`, `s_enc` `3.53e-5`, `z_enc` `5.72e-5`, `logits` `1.91e-5`, greedy **`576/576` (100%)**, `B=8` `0.000e+00` |
| **BoltzGen-1** (`vprot-boltzgen`) | All 12 stages (MSA, 48-block Pairformer, AtomEnc/Dec, EDM) | Strict FP32 lossless parity verified across all 12 stages vs CPU PyTorch |
| **RFantibody** (`vprot-rfab`) | SE(3)-Transformer, `RF2_Ab`, `RFdiffusion_Ab` | Strict FP32 parity verified across SE(3), `RF2_Ab`, and `RFdiffusion_Ab` vs CPU PyTorch |
| **Amber99SB Relax** (`vprot-relax`) | `hPDL1` (`115 aa`, heavy-atom L-BFGS) | Exact force/energy parity; `+1462.2 → -2784.5 kcal/mol`, `0` violations, `0.40 Å` RMSD |
| **BindCraft2 / Germinal (`_core` FP32)** | `model_1_multimer_v3 (nr=1)` vs JAX CPU | **`CA RMSD = 0.000018 Å`**, **`|ΔL| = 0.000e+00`**, **`grad cos = 1.000000`** (`relL2 = 3.59e-4`) |
| **BindCraft2 / Germinal (`_core` PTM + Replay)** | `model_1_ptm` (2-chain + template), `BINDER_ALONE`, 2-state | `CA RMSD = 0.002046 Å`, `|ΔpLDDT| = 4.89e-6`, `|ΔiPTM| = 2.98e-8`; `B=2` vs `B=1` `0.000e+00`; 2-state `g1+g2 == g12` **`0.000e+00`** (`cos = 1.00000000`) |
| **Metal AF2 Forward FP16 (`bc2_af2_forward`)** | `model_1_multimer_v3`, `L=180` (`nr=0` / `nr=3`) | `nr=0`: `mean|ΔpLDDT| = 1.08e-4`, `CA RMSD = 0.045 Å`; `nr=3`: `mean|ΔpLDDT| = 4.37e-4`, `CA RMSD = 0.208 Å` |

### v0.3 Model Expansion Engines (13/13 Verified)

| Engine | Oracle Reference & Case | `--exact` Verified Parity | `--fast` Verified Parity |
|---|---|---|---|
| **`vprot-esmc`** | PyTorch 2.16 CPU FP32 (`T=51` + multi-chain `seq_ids`) | hidden `max_abs=1.028e-6` (`cos=1.00000000`), logits `1.411e-4`, `argmax=100% (51/51)`; multi-chain hidden `6.855e-7` | hidden `cos=0.99999987`, logits `cos=0.99999999`, `argmax=100%` |
| **`vprot-progen2`** | PyTorch 2.16 CPU FP32 (`T=40` + 8-step KV-cache) | hidden `6.676e-5`, logits `1.411e-4` (`cos=1.00000000`), `argmax=100% (40/40)`, KV greedy `8/8` (`1.068e-4`) | hidden `cos=0.99999987`, logits `cos=0.99999999`, KV greedy `8/8` |
| **`vprot-esm-if1`** | PyTorch 2.16 CPU FP32 (`5YH2` chain C, `L=395`) | `enc_p99=6.844e-5`, `logits_p99=3.891e-4` (`cos=1.0000000`), `ll_diff=3.576e-7`, `argmax=100%`, `greedy=100%` | `logits_cos=0.9999999`, `ll_diff=3.219e-5`, `argmax=99.75%`, `greedy=100%` |
| **`vprot-caliby`** | PyTorch 2.16 CPU FP32 (`5YH2` chain C, `L=395, K=48`) | `eidx=100%`, `h_err=6.914e-6`, `J_err=7.153e-6`, `logits_err=1.216e-5`, `Ui_err=1.079e-5` (`cos=1.0000000`) | `eidx=100%`, `h_err=7.749e-6`, `J_err=4.659e-4` (`cos=1.0000000`) |
| **`vprot-rfdiff1`** | PyTorch 2.16 CPU FP32 (`base` & `complex_base`, `L=72`) | `base`: `s50=0.00207 Å`, `s49=0.00549 Å` (`cos=0.999999999`); `complex`: `s50=0.00193 Å`, `s49=0.00178 Å` (`cos=1.000000000`, `0.0%` t2d flips) | `base`: `s49=0.00645 Å`; `complex`: `s49=0.00559 Å` |
| **`vprot-af2ig`** | Eager JAX 0.12.1 CPU FP32 (`model_1_ptm`, `L=34`, binder `14`) | `pass-0`: `ca_rmsd=9.24e-6 Å`, `plddt_diff=0.0`; `rec=1`: `ca_rmsd=2.36e-5 Å`, `pae_inter_diff=0.0`, `atom37_cos=1.0000000` | `rec=1`: `ca_rmsd=0.0224 Å`, `atom37_cos=0.999996`, `pae_inter_diff=8.70e-4` |
| **`vprot-pxdesign`** | PyTorch 2.16 CPU FP32 (`N_tok=32, N_atom=148, B=2`) | `s_inputs=7.15e-7`, `z_trunk=0.0`, `pair_z rel=1.29e-7`; `t=16` `coord_rmsd=1.87e-5 Å`; `t=0.5` `1.58e-6 Å` (`cos=1.00000000`) | `t=16` `coord_rmsd=2.42e-5 Å`; `t=0.5` `1.14e-6 Å` (`cos=1.00000000`) |
| **`vprot-rfd3`** | RefRFD3 FP32 (4 fixtures: uncond, binder+CFG, C3 sym, `I=140`) | `step rmsd=5.55e-6..1.04e-5 Å`, `rollout=2.09e-4..3.19e-4 Å`, `c3_sym_err=2.12e-5 Å`, `seq_argmax=100%` (4/4) | `step rmsd=5.50e-6..6.70e-6 Å`, `rollout=2.18e-4..3.45e-4 Å`, `c3_sym_err=0.0 Å` |
| **`vprot-genie3`** | PyTorch 2.16 CPU FP32 (`uncond`, `motif`, `binder`, 100-step DDIM) | `uncond` `1.733e-6 Å`, `motif` `4.413e-6 Å`, `binder` `2.090e-6 Å` (`cos=1.00000000`); 100-step DDIM (`L=48`) `kabsch_rmsd=9.74e-3 Å` | `uncond` `1.451e-4 Å`, `motif` `4.547e-4 Å`, `binder` `2.119e-6 Å` |
| **`vprot-complexa`** | PyTorch 2.16 CPU FP32 (`B=2, N_b=24, N_t=20`, 12L AE + 10-step ODE) | `v_ca_sc=4.65e-6`, `v_lat_sc=2.74e-6`, `dec_atom37_rmsd=3.01e-6 Å`, `dec_aa=100% (48/48)`, `ode10_ca_rmsd=9.81e-6 Å` (`cos=1.00000000`) | denoiser `cos>=0.99999991`, `dec_atom37_rmsd=1.33e-3 Å`, `dec_aa=100%`, `ode10_ca_rmsd=8.19e-3 Å` |
| **`vprot-atlasfold`** | PyTorch 2.16 CPU FP32 (`AtlasLM-3B`, `6MRR` `L=68`, `1BRS` `L=199`, template) | Monomer Diff `0.000004 Å`, `ptm_err=6.12e-8`; Multimer Diff `0.000003 Å`, `iptm_err=2.49e-7`; Template `z rel=1.29e-6` (`cos=1.0000000`) | Monomer Diff `0.001684 Å`, `ptm_err=1.94e-6`; Multimer Diff `0.001481 Å`, `iptm_err=3.38e-5` |
| **`vprot-ef2inv`** | PyTorch 2.16 CPU FP32 (`300M` ESMC + 24L EF2 trunk, minibinder & Ab CDR) | `distogram=1.58e-4..1.75e-4`, `struct_grad=4.32e-7..1.27e-6`, `plm_grad=1.63e-7..2.14e-7` (`cos=1.00000000`, `top1=True`); FD gradcheck PASS | `distogram cos=0.99999975`, `struct_grad cos=0.999992..0.999998`, `plm_grad cos=1.00000000` |
| **`vprot-mosaic`** | Native FD `verify` (`Lb=24, rec=1`, `af3am-boltz2`) + JAX XLA FFI `custom_vjp` | `trunk_pair_rel_rms=3.62e-7`, `distogram_rel_rms=2.84e-7`, `pssm_grad_cos=0.9999970`, `det_diff_bits=0`; Tier A JAX `grad_cos=1.0` (`max_abs=1.79e-7`) | `bf16_grad_cosine=0.9999997`, `passed=true` |

### Determinism & Statistical Parity Suite (`tests/test_metal_v03_statistical_parity.py`)

Verified post-consolidation across all v0.3 Metal engines on Apple M4 Pro:

- **Deterministic reproducibility (`8/8` engines):** Exact `0.0` run-to-run diff on `vprot-esmc`, `vprot-progen2` (greedy), `vprot-esm-if1` (greedy), `vprot-caliby` (Potts score), `vprot-af2ig`, `vprot-ef2inv`, `vprot-mosaic --det`, and `vprot-atlasfold` (`mlm_prob=0`).
- **Stochastic statistical parity (`8/8` engines, `N=8` seeds each):**
  - **Same-seed reproducibility (`seed=42` twice):** Exact `0.0` RMSD / identical sequences on `8/8` engines in both `--exact` and `--fast`.
  - **Cross-seed independence:** Sequence engines (`progen2`, `esm-if1`, `caliby`) produce `8/8` unique samples (mean pairwise Hamming `0.816..0.914`, lag-1 autocorr `|r1| <= 0.57`); structure engines (`rfdiff1`, `pxdesign`, `genie3`, `complexa`, `rfd3`) span pairwise Kabsch CA RMSD `0.30..12.38 Å` with `Rg` lag-1 autocorr `|r1| <= 0.29` (zero RNG collapse or aliasing).
  - **`--exact` vs `--fast` distributional parity:** All physical and sequence observables (`CA-CA`, `Rg`, clashes, NLL/Potts/perplexity, Shannon entropy) passed two-sample Kolmogorov–Smirnov (`p = 0.9801..1.0000`) and Mann–Whitney U (`p = 0.5976..1.0000`).

---

## 4. Verified Apple M4 Pro Benchmarks (48 GB Unified Memory)

All benchmarks were measured sequentially on a warm Apple M4 Pro (48 GB unified memory, 36.0 GiB Metal working set, macOS 15.6) with zero GPU contention:

### Interactive, Scoring & Serving Workloads (Sub-Second to Seconds)

| Workload | Cold CLI | Warm `--serve` / Native Metal | Peak GPU Mem | Notes |
|---|---:|---:|---:|---|
| **`vprot-mpnn` (`hPDL1`, `L=115`, `B=1`)** | — | **`43.5 ms`** `--fast` vs `61.6 ms` `--exact` (`1.42×`) | `10.0 MiB` | `B=64`: `163.2 ms` (`392.1 seq/s`); `B=128`: `300.7 ms` (`425.7 seq/s`) |
| **`vprot-mpnn` (VHH `L=364`, `B=1`)** | `143.7 ms` | **`80.7 ms`** (`1.78×`) | `~18 MiB` | Resident `--serve` daemon via `VProtServer` HTTP/stdio |
| **`vprot-mpnn multistate` (`AbMPNN`, `S=2, B=4`)** | — | **`152.5 ms`** | `~18 MiB` | Tied multi-state resident daemon |
| **`vprot-boltzif` (`1brs`, `M=1536, N=197`)** | `113.9 ms` | **`35.5 ms`** (`B=1`, `36.3 ms` `--serve`, `3.14×`) | `~134 MiB` | Scales to **`1,455–1,523 seq/s`** at `B=128` (`84–88 ms/batch`) |
| **`vprot-esmc` (`300M`, `L=256`, `--fast`)** | — | **`71.65 ms/seq`** (`14.0 seq/s`) | — | Resident `--serve` (`embed`/`score`) verified |
| **`vprot-progen2` (`small`, `T=258`, `--fast`)** | — | **`23.98 ms/seq`** prefill (`41.7 seq/s`) | — | KV-cache decode **`516.7 tok/s`** |
| **`vprot-esm-if1` (`5YH2` chain C, `L=395`)** | — | **`1,306 ms`** `--fast` (`1,274 ms` `--serve`) | — | `1,774 ms` `--exact` |
| **`vprot-caliby` (`5YH2` chain C, `L=395, K=48`)** | — | **`106 ms`** `--fast` (`112 ms` `--exact`) | — | Resident `--serve` (`644 ms` full round-trip) |
| **`vprot-af2ig` (`model_1_ptm`, `L=34`, `rec=1`)** | — | **`336.14 ms`** `--fast` (`348.55 ms` `--exact`) | — | vs `28,168 ms` eager JAX CPU (`~81×` faster); `--serve` `390.63 ms` |
| **`vprot-rfdiff1` (`L=72`)** | — | **`211–214 ms/step`** `--fast` (`218 ms/step` `--exact`) | — | `--serve` (`L=30`, 5 steps): `654.9 ms` |
| **`vprot-pxdesign` (`N_tok=32, N_atom=148, B=2`)** | — | **`15.94 ms/step`** `--fast` (`16.63 ms/step` `--exact`) | — | `--serve` (2 PDBs): `cond=39.73 ms`, `edm=129.43 ms` |
| **`vprot-complexa` (`--serve`, `n_b=32, n_t=120`)** | — | **`336.5 ms`** design / **`8.26 ms`** AE decode | — | Resident `--serve` (`trim` reclaimed `382.35 MB`) |
| **`vprot-rfd3` (`I=100, L=1400`, 100 steps, `--fast`)** | — | **`6.62 s`** (`66.2 ms/step`) | `448 MB` | `clashes=0`, `ca_rg=12.08` |
| **`vprot-atlasfold` (`--serve --fast`, `AtlasLM-3B`)** | — | **`1.88 s`** monomer (`6MRR`, `L=68`) / **`9.96 s`** multimer (`1BRS`, `L=199`) | — | `6MRR` `pLDDT=0.8729 pTM=0.8080`; `1BRS` `pLDDT=0.9756 ipTM=0.9401` |
| **`vprot-relax` (`hPDL1`, 115 aa)** | — | **`255.5 ms/struct`** median (`3.91 struct/s`) | `0.45 MiB` | `226.9–290.6 ms` range over 10× warm `--serve` calls, `0` violations |
| **`cf-af2` (`model_1_ptm`, int8, 68 aa)** | `4.23 s` (MSL compile) | **`98.4–102.4 ms/pass`** (`~0.4 s` / 4 passes) | — | pLDDT `85.35`, pTM `0.6083` |
| **`cf-af3` (`boltz2`, int8, 68 aa, 200 diff steps)** | — | **`9.12 s`** (`trunk 3.26 s`, `diff 5.66 s`, `conf 69 ms`) | — | pLDDT `96.53`, pTM `0.8198` |

### Heavy Generation & Differentiable Design Workloads (Honest Long-Horizon Findings)

| Pipeline | Workload | Measured Wall Time | Peak GPU Mem | Notes |
|---|---|---:|---:|---|
| **`vprot-genie3` (`--fast`)** | `N=100, B=4`, 100-step DDIM | **`25.5 s/design`** | `638.2 MiB` | Single step (`N=64, B=2`): `334.8 ms` `--fast` vs `808.4 ms` `--exact` |
| **`vprot-mosaic` (Tier B `bench`)** | Barstar `169 tok, rec=1` (`af3am-boltz2`) | **`25.61 s/step`** `--fast` / **`27.39 s/step`** `--exact` | `1,295 MB` | Tier A JAX XLA FFI `custom_vjp` (`Lb=24`): `1.73 s`; `--serve` 6 steps: `17.2 s` |
| **`vprot-ef2inv` (`--serve`)** | 300M ESMC + 24L EF2 trunk differentiable design | **`2.40 s`** (serve oracle trajectory) | — | Watchdog-safe periodic `flush_batch()`, `trim` reclaimed `256.0 MB` |
| **`vprot-boltzgen` + `BoltzIF`** | `3ivq` cyclotide (`M=1600, N=176`, `rec=3`, `steps=200`, `4 designs × 4 seqs`) | **`73.5 s`** native GPU (`~18.4 s/design`; `trunk 11.3 s`, `EDM 61.4 s`, `BoltzIF 173 ms`) | `3.70 GiB` | Practical for local interactive prototyping on Apple Silicon. |
| **`vprot-rfab` VHH** | `h-NbBCII10` + `rsv_site3` (`L=368`, `T=50`, `rec=10`, `2 designs × 2 seqs`) | **`17.0 min`** (`RFdiff 6.24 s/step`, `MPNN 256 ms`, `RF2 9.8 s/rec`) | `3.90 GiB` | 0 crashes, 0 intermediate PDBs; multi-trajectory production runs suit CUDA GPUs. |
| **`vprot-rfab` Fab H+L** | `hu-4D5-8_Fv` + `rsv_site3` (`L=467`, 6 CDRs, `T=50`, `rec=10`, `2×2`) | **`27.5 min`** (`RFdiff 10.1 s/step`, `MPNN 328 ms`, `RF2 15.9 s/rec`) | `5.13 GiB` | 0 crashes, 0 intermediate PDBs. |
| **`BindCraft2` (`_core`)** | `hPDL1` (`L=180`), `nr=0` FP16 fwd / `nr=3` refold / `nr=1` FP32 design step | **`5.28–5.69 s`** (`nr=0` FP16) / **`23.2 s`** (`nr=3` FP16) / **`25.0 s`** (`nr=1` FP32 step; `30.9 min` for 90-step traj) | `1.50 GiB` (flat, 0 leaks) | Strict FP32 backward; ideal for local debugging and single-trajectory prototyping; use CUDA GPUs for large multi-trajectory screening campaigns. |
| **`Germinal` (`K=1`) & `Germinal-multi` (`K=2`)** | Full 3-stage antibody hallucination (`L=242`) → tied `AbMPNN` → blind AF2 refold + `vprot-relax` | **`28.8 min`** (`K=1`, 70 steps) / **`37.8 min`** (`K=2` PCGrad, 43 steps) | `2.2–2.4 GiB` | Complete end-to-end zero-PyRosetta execution on a laptop; multi-seed production campaigns remain best suited for CUDA GPUs. |
