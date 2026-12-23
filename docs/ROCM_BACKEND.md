# vProt AMD ROCm / HIP Backend (`csrc/rocm/`)

`vProt` provides a complete, native **AMD ROCm / HIP backend** targeting CDNA and RDNA GPUs via multi-architecture fatbins (`gfx908;gfx90a;gfx942;gfx1100` — Instinct MI100, MI210/MI250X, MI300X/MI325X, and Radeon RX 7900 XTX) covering every engine in the suite:

- **v0.2 Core Suite:** `ProteinMPNN` / `SolubleMPNN` / `AbMPNN` (`vprot-mpnn`), `BoltzIF` (`vprot-boltzif`), `BoltzGen-1` (`vprot-boltzgen`), `RFantibody` (`vprot-rfdiff`, `vprot-rf2`, `vprot-rfab`, `vprot-test-se3`), `vprot-relax` (Amber99SB L-BFGS), `BindCraft2`, `Germinal`, `Germinal-multi`, and resident `vprot serve` daemons.
- **v0.3 Model Expansion (13/13 Native HIP Engines):** `ESM-C` (`vprot-esmc`), `ProGen2` (`vprot-progen2`), `ESM-IF1` (`vprot-esm-if1`), `Caliby` (`vprot-caliby`), `RFdiffusion v1` (`vprot-rfdiff1`), `AF2 Initial Guess` (`vprot-af2ig` / `_core_af2ig`), `PXDesign` (`vprot-pxdesign`), `RFdiffusion3` (`vprot-rfd3`), `Genie 3` (`vprot-genie3`), `Proteina-Complexa` (`vprot-complexa`), `AtlasFold` + `AtlasLM-3B` (`vprot-atlasfold`), `ESMFold2 Binder Design` (`vprot-ef2inv`), and `Mosaic` (`vprot-mosaic` Tier B CLI/serve + Tier A JAX CPU-platform XLA FFI `_core`).

It reuses the **exact same `.cudw` packed weights**, shared C++17 headers (`csrc/common/{cudw_reader.hpp,pdb_quiver.hpp,serve_ipc.hpp}`), `vprot serve` HTTP/SSE server, and Python orchestration (`vprot/`) as the CUDA and Metal backends, without modifying or regressing `csrc/cuda/` or `csrc/metal/`.

---

## 1. Architecture & Design Choices

| Component | Path | ROCm / HIP Strategy |
|---|---|---|
| **Wavefront-Agnostic Primitives** | `csrc/rocm/common/wave_ops.hpp` | Zero `warpSize == 32` assumptions and zero 32-bit `0xffffffff` masks. Uses `warpSize`-aware shuffles (`vprot_warp_reduce_{sum,max}`, `vprot_block_reduce_{sum,max}` with `kMaxWavesPerBlock = 32`, 64-bit `vprot_ballot`) so every kernel runs identically on CDNA wave64 (`gfx908/90a/942`) and RDNA wave32 (`gfx1100`). |
| **Thin Portability & Architecture Dispatch** | `csrc/rocm/common/{hip_compat.hpp,cuda_utils.cuh}` | Lightweight HIP/rocBLAS aliases + runtime `rocm_arch_info()` / `rocm_prefer_fp16_fast()` detection (auto-selecting FP16 Matrix Cores on CDNA1 `gfx908` / RDNA and full-rate BF16 MFMA on CDNA2 `gfx90a` / CDNA3 `gfx942`, overridable via `VPROT_ROCM_FAST_DTYPE=fp16\|bf16`). |
| **PTX-Free GEMM & Pairformer Ops** | `csrc/rocm/common/{rocblas_ops.hpp,tc_ops.cuh,fused_trimul.cuh,flash_pair_attn.cuh,fused_transition.cuh,fp8_gemm.cuh}` | Replaces NVIDIA `mma.sync` inline PTX with deterministic `rocBLAS` (`rocblas_atomics_not_allowed`), `rocSOLVER` (for Genie 3 Bar-Itzhack 4×4 `eigh`), and wave64/wave32-safe fused epilogue/normalization kernels. |
| **HIP Arena & Graph Capture** | `csrc/rocm/common/{hip_arena.hpp,graph_pool.cuh}` | `VmmArena` / `DeviceArena` with HIP VMM (`hipMemAddressReserve`/`hipMemCreate` where supported) plus clean `hipMalloc` fallback exposing identical `trim_physical()` / `VmmStats` for `vprot serve`, paired with `LruGraphPool` (`hipStreamBeginCapture` / `hipGraphLaunch` + `VPROT_NO_GRAPH=1` fallback). |
| **pLMs & Inverse Folding** | `csrc/rocm/{plm,invfold,boltzgen}/`, `csrc/cuda/mpnn/` | Native HIP `vprot-esmc`, `vprot-progen2`, `vprot-esm-if1` (with FP64 host dihedral intermediates), `vprot-caliby`, `vprot-boltzif`, and wave64-safe `vprot-mpnn`. |
| **Diffusion & Flow Matching** | `csrc/rocm/{boltzgen,rfantibody,rfdiff1,pxdesign,genie3,complexa,rfd3}/` | Native HIP `vprot-boltzgen`, `vprot-rfab` (zero-atomic deterministic SE(3)-Transformer CSR scatter + `RF2_Ab` + `RFdiffusion_Ab`), `vprot-rfdiff1`, `vprot-pxdesign`, `vprot-genie3`, `vprot-complexa`, and `vprot-rfd3`. |
| **Structure Prediction & Amber99SB Physics** | `csrc/rocm/{atlasfold,relax}/` | Native HIP `vprot-atlasfold` (`AtlasLM-3B` native BF16 slab + Monomer/Multimer/TemplateModule) and non-cooperative 2-pass `vprot-relax` (heavy-atom Amber99SB L-BFGS with HIP Graphs). |
| **Differentiable Design & XLA FFI** | `csrc/rocm/{bindcraft2,af2ig,ef2inv,mosaic}/` | Strict IEEE FP32 multi-block rematerialized backward with zero floating-point atomics. For JAX (`JAX_PLATFORMS=cpu`) extensions (`BindCraft2 _core*.so`, `AF2IG _core_af2ig*.so`, `Mosaic _core*.so`), uses the proven **CPU-platform XLA FFI targeting the HIP GPU** pattern (host XLA buffers → `hipMemcpy` → native HIP/rocBLAS kernels → `hipMemcpy` back), avoiding fragile ROCm JAX wheel dependencies on `gfx908`. |

### Two-Mode Precision Contract on ROCm

- **`--exact`**: Strict IEEE FP32 (`rocblas_sgemm` with `rocblas_atomics_not_allowed`, FP32 norms/accumulators, zero floating-point atomics), verified against upstream PyTorch/JAX CPU FP32 (`allow_tf32=False`) oracles with `0.0` (`diff_bits == 0`) run-to-run determinism.
- **`--fast` (default)**:
  - **CDNA1 (`gfx908`, MI100) & RDNA (`gfx1100`)**: Uses full-rate **FP16 Matrix Cores** (`rocblas_datatype_f16_r` inputs, `rocblas_datatype_f32_r` accumulation) because CDNA1 has narrower BF16 MFMA (`16×16×4`) and no FP8.
  - **CDNA2 (`gfx90a`, MI210/MI250X) & CDNA3 (`gfx942`, MI300X/MI325X)**: Uses full-rate **BF16 MFMA** (`rocblas_datatype_bf16_r` inputs, `rocblas_datatype_f32_r` accumulation).
  - Override at runtime with `VPROT_ROCM_FAST_DTYPE=fp16` or `VPROT_ROCM_FAST_DTYPE=bf16`.
- **Differentiable multi-block backward (`BindCraft2`, `vprot-ef2inv`, `vprot-mosaic`)**: Executes backward rematerialization in strict IEEE FP32 with zero floating-point atomics so `grad_cosine >= 0.9999` and `det_diff_bits == 0`.

---

## 2. Installation & Build (Linux AMD ROCm)

**Prerequisites:** Linux with ROCm 6.x / 7.x (`hip`, `rocblas`, `rocsolver`, `amdclang++`), CMake ≥ 3.24, Python 3.12+.

```bash
# 1. Clone with submodules and install Python package + JAX CPU host runtime
git clone --recursive https://github.com/vbio-project/vprot.git
cd vprot
pip install -e ".[dev]" "jax>=0.11"

# 2. Build all 21 native ROCm/HIP binaries (4-arch fatbin: gfx908;gfx90a;gfx942;gfx1100)
#    plus all 3 nanobind / XLA FFI extensions (BindCraft2 _core, AF2IG _core_af2ig, Mosaic _core)
bash vprot/_build/build_ext.sh --rocm --all

# Or configure and build standalone with CMake (customizing target architectures as needed):
#   cmake -S . -B build -DVPROT_ENABLE_ROCM=ON \
#     -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
#     -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/amdclang++" \
#     -DCMAKE_HIP_COMPILER="$ROCM_PATH/bin/amdclang++" \
#     -DCMAKE_HIP_ARCHITECTURES="gfx908;gfx90a;gfx942;gfx1100"
#   cmake --build build -j4

# 3. Download & pack model weights (identical .cudw format to CUDA and Metal; never bundled)
vprot weights setup --engine all

# 4. Verify AMD ROCm GPU detection (`rocm-smi` / `amd-smi`), binaries, and engines
vprot info
vprot engines
```

---

## 3. Strict IEEE FP32 Oracle Parity (`--exact` & `--fast` on AMD Instinct MI100 `gfx908`)

All parity checks were verified on an AMD Instinct MI100 (`gfx908`, 32 GB HBM2, CDNA1 wave64) against strict IEEE FP32 upstream PyTorch (`allow_tf32=False`) or JAX CPU (`JAX_PLATFORMS=cpu`) reference outputs.

### v0.2 Core Engines

| Engine / Case | Shape / Configuration | Verified `--exact` / `--fast` Parity & Determinism |
|---|---|---|
| **`vprot-mpnn`** | `ab_des_0.pdb` (`L=478, B=4, K=48`, ProteinMPNN / AbMPNN) | `E_idx=22944/22944`, `h_V=4.89e-6`, `h_E=1.00e-5`, `log_probs=5.98e-5`, `sample_logits=4.84e-5`, `S_sample=1912/1912` (100%), **`diff_bits=0`**, `--serve` PASS (`352.16 MiB` trimmed) |
| **`vprot-relax`** | `pdl1.pdb`, `il3.pdb`, `nb_heavy.pdb` (Amber99SB L-BFGS) | `pdl1`: `4046.77 → -6411.15 kcal/mol`, `rmsd=0.4054 Å`, `viol=0` (HIP Graph vs eager `0.00366 Å`); `il3`: `431.18 → -3027.95 kcal/mol`, `viol=0`; `--serve` PASS |
| **`vprot-boltzif`** | `1brs` (`M=1536, N=197`) & `4g37` (`M=4256, N=575`) | `1brs`: `s_inputs=1.71e-6`, `s_enc=1.10e-6`, `z_enc=2.98e-6`, `logits=2.67e-5`, greedy **`197/197` (100%)**; `4g37`: `s_inputs=1.04e-6`, `logits=1.62e-5`, greedy **`575/575` (100%)**, `B=8` `100%`, **`diff_bits=0`**, `--serve` PASS |
| **`vprot-boltzgen`** | `3ivq` (`M=1600, N=176, rec=1`) | 11/11 `--exact` stages PASS (`r_update=4e-6 Å`, `x_denoised=4.5e-5 Å`, `graph_vs_eager=0.0`); `--fast` `cos=0.99986` (`graph_vs_eager=0.0`); **`diff_bits=0`**, `--serve` PASS |
| **`vprot-test-se3`** | `rf2` & `rfdiff` SE(3)-Transformer layers | `basis=5.96e-8`, `out0=8.35e-7`, `out1=2.38e-7` (`cos=1.00000000`); zero-atomic CSR scatter **`diff_bits=0`** |
| **`vprot-rf2`** | `L=478, rec=1` (21/21 checks) | `final CA_RMSD=0.00052 Å`, `pLDDT Δ=1.19e-6`, `i_pAE Δ=5.34e-5`, **`diff_bits=0`**; `--fast` `pLDDT=0.8950`, `i_pAE=16.21`, Kabsch `0.65 Å` |
| **`vprot-rfdiff`** | `L=364` (`s50`, `s49`, `t2d`, HIP Graph) | `s50=0.00025 Å`, `s49=0.00024 Å`, `t2d mean=6.28e-6`, `graph_vs_eager=0.0`, **`diff_bits=0`**; `--fast --cuda-graph` Kabsch `0.0039 Å` (`cos=1.000000`) |
| **`vprot-rfab`** | End-to-end resident VHH/Fab pipeline (`--serve`) | `--serve` PASS (`has_rfdiff=True, has_mpnn=True, bf16-fast, 1210 MiB`): `rf2` `pLDDT=0.90192`, `i_pAE=17.9532` (`29.8 s`), `trim` reclaimed `2080.88 MiB` |
| **`BindCraft2` (`_core`)** | CPU-platform XLA FFI targeting HIP GPU (`model_1_multimer_v3`, `L=28`) | MI100: `fwd CA_RMSD=3.61e-5 Å`, `plddt=1.30e-6`, `pae=6.10e-7`, `distogram=5.51e-7`, 4/4 `jax.vjp` heads **`cos=1.000000`** (`rel_l2=8.3e-5..1.28e-3`), `--exact` vs `--fast` `grad_cos=1.000000`, **`det_diff_bits=0`**, `ws 279.4 → 0.0 MiB`; MI210 (BF16): `fwd CA_RMSD=4.72e-5 Å`, 4/4 VJP `cos=0.999999..1.000000`, `grad_cos=1.000000`, **`det_diff_bits=0`** |

### v0.3 Model Expansion Engines (13 Native HIP Engines)

| Engine | Oracle Reference & Case | `--exact` Verified Parity (MI100 `gfx908`) | `--fast` (FP16) & Determinism |
|---|---|---|---|
| **`vprot-esmc`** | PyTorch CPU FP32 (`T=51` + multi-chain) | `hidden=7.75e-7`, `logits=7.11e-5` (`cos=1.00000000`, `argmax=100%`), multi-chain `1.04e-6` | `cos=0.99999991`, `argmax=100%`, **`diff_bits=0`**, `--serve` PASS |
| **`vprot-progen2`** | PyTorch CPU FP32 (`T=40` + 8-step KV) | `hidden=8.01e-5`, `logits=1.68e-4`, `kv_logits=1.14e-4` (`cos=1.00000000`, `kv_greedy=8/8`) | `cos=0.99999991`, `kv_greedy=8/8`, **`diff_bits=0`**, `--serve` PASS |
| **`vprot-esm-if1`** | PyTorch CPU FP32 (`5YH2` chain C, `L=395`) | `log_p99=1.77e-3`, `ll_diff=9.66e-6`, `argmax=100%`, `greedy=100%`, `cos=1.0000000` | `cos=0.9999995`, **`diff_bits=0`**, `--serve` PASS |
| **`vprot-caliby`** | PyTorch CPU FP32 (`5YH2` chain C, `L=395, K=48`) | `eidx=100%`, `h_err=1.75e-5`, `J_err=1.50e-5`, `cos=1.0000000` | `cos>=0.9999995`, **`diff_bits=0`**, `--serve` PASS (`2252 MiB` trimmed) |
| **`vprot-rfdiff1`** | PyTorch CPU FP32 (`base` & `complex_base`) | `base`: `s49=0.0030 Å`; `complex_base`: `0.0018 Å`, `cos=1.0000000`, `graph_vs_eager=3.82e-6` | `cos=0.9999974`, **`diff_bits=0`**, `--serve` PASS (`1024 MiB` trimmed) |
| **`vprot-af2ig`** | Non-JIT JAX CPU FP32 (`model_1_ptm`, `L=34`) | `pass0`: `CA_RMSD=1.53e-5 Å`, `plddt=1.72e-5`, `pae=5.34e-5`; `rec1`: `CA_RMSD=7.87e-6 Å`, `plddt=8.11e-6`, `pae=6.87e-5` (MI210 4-arch `_core_af2ig.so`) | `rec1` BF16 `CA_RMSD=6.26e-3 Å`; daemon `--exact` vs `--fast`: `0.00717 Å` (MI100) / `0.00637 Å` (MI210), **`det_diff_bits=0`**, `--serve` PASS |
| **`vprot-pxdesign`** | PyTorch CPU FP32 (`N_tok=32, N_atom=148, B=2`) | `s_inputs=7.15e-7`, `z_trunk=0.0`, `pair_z rel=5.80e-7`, `t=16` `2.07e-5 Å`, `t=0.5` `1.47e-6 Å` (`cos=1.00000000`) | `--fast --graph`: `t=16` `2.09e-2 Å` (`cos=0.9999963`), `t=0.5` `7.19e-4 Å`, `graph_vs_eager=0.0`, **`diff_bits=0`**, `--serve` PASS |
| **`vprot-rfd3`** | RefRFD3 FP32 (4 fixtures incl. C3 sym, CFG) | `step=1.89e-6..1.14e-5 Å`, `seq_argmax=100%`, `c3_sym_err=2.11e-5 Å`, `--no-graph` exact match | 3/3 `--fast` PASS, `0/14` byte diffs, `--serve` PASS (`89.17 MiB` trimmed) |
| **`vprot-genie3`** | PyTorch CPU FP32 (`uncond`, `motif`, 100-step DDIM) | Sign-aligned `rocsolver` `eigh`: `CA RMSD=1.620e-6 Å` (`cos=1.00000000`); 100-step DDIM `Kabsch=0.042 Å`, `CA-CA=3.8599 Å` (exact ref match) | `--fast` PASS, **`diff_bits=0`**, `--serve` PASS |
| **`vprot-complexa`** | PyTorch CPU FP32 (`B=2, N_b=24, N_t=20`, 12L AE + ODE) | `v_ca_sc=5.25e-6`, `dec_atom37_rmsd=6.24e-6 Å`, `dec_aa=100%`, `ode10_ca_rmsd=9.70e-6 Å` (`cos=1.00000000`) | `--fast --graph`: `dec_atom37=1.66e-3 Å`, `ode10=1.06e-2 Å`, `graph_vs_eager=0.0`, **`diff_bits=0`**, `--serve` PASS |
| **`vprot-atlasfold`** | PyTorch CPU FP32 (`AtlasLM-3B`, `6MRR` `L=68`) | LM `5.24e-6`, Trunk `1.09e-6..1.92e-6`, Diff `0.000004 Å`, Conf `ptm_err=1.94e-7` | Diff `0.00165 Å`, `ptm_err=8.08e-5`, **`diff_bits=0`**, `--serve` PASS (`1872.3 ms`) |
| **`vprot-ef2inv`** | PyTorch CPU FP32 (`300M` ESMC + 24L EF2, minibinder & Ab CDR) | `struct_grad=8.05e-7..1.01e-6`, `plm_grad=5.36e-7..9.31e-7`, `traj=2.00e-6..2.24e-6`, `distogram cos=1.00000000`; GPU FD gradcheck `0.999991/0.999896` | `--fast` PASS, `--compat-drop-rope-grad` `5.13e-7`, **`diff_bits=0`** (4/4), `--serve` PASS (`256 MiB` trimmed) |
| **`vprot-mosaic`** | Native FD `verify` (`af3am-boltz2`) + Tier A JAX XLA FFI | `trunk_pair_rel_rms=3.48e-7`, `trunk_single_rel_rms=9.45e-7`, `distogram_rel_rms=2.51e-7`, `pssm_grad_cos=0.9999987`; Tier A JAX `loss_diff=1.91e-6`, `grad_cos=1.00000012`, `grad_max_abs=1.19e-7` | `bf16_grad_cos=0.99999979`, **`det_diff_bits=0`**, `--serve` PASS (`128 MiB` trimmed) |

### Multi-Arch Fatbin & Statistical Parity Suite (`tests/test_rocm_v03_statistical_parity.py`)

Verified across the unified 4-arch fatbins (`amdgcn-amd-amdhsa--gfx{908,90a,942,1100}`) in `build/`:

- **MI100 (`gfx908`, FP16 `--fast`) statistical parity (`102.99 s` full sweep + `47.12 s` 8/8 deterministic sweep):**
  - **Deterministic reproducibility (`8/8` standalone v0.3 engines):** Exact `0.0` run-to-run diff on `vprot-esmc`, `vprot-progen2` (greedy), `vprot-esm-if1` (greedy), `vprot-caliby` (Potts score), `vprot-ef2inv`, `vprot-mosaic --det`, `vprot-atlasfold` (`mlm_prob=0`), and `vprot-af2ig` (`rep_rmsd=0.0`, `pae_rep_diff=0.0`, `--exact` vs `--fast` RMSD `0.007165 Å`).
  - **Stochastic statistical parity (`8/8` engines, `N=8` seeds each):**
    - **Same-seed reproducibility (`seed=42` twice):** Exact `0.0` RMSD / identical sequences on `8/8` engines in both `--exact` and `--fast`.
    - **Cross-seed independence:** Sequence engines (`vprot-progen2`, `vprot-esm-if1`, `vprot-caliby`) produce `8/8` unique samples (mean pairwise Hamming `0.8155..0.9143`); structure engines (`vprot-rfdiff1`, `vprot-pxdesign`, `vprot-genie3`, `vprot-complexa`, `vprot-rfd3`) span pairwise Kabsch CA RMSD `0.20..12.38 Å` with `0.0` steric clashes on `rfdiff1`/`genie3`/`rfd3` (zero RNG collapse or aliasing).
    - **`--exact` vs `--fast` distributional parity:** All physical and sequence observables (`CA-CA`, `Rg`, clashes, NLL/Potts/perplexity, Shannon entropy) passed two-sample Kolmogorov–Smirnov (`p = 0.9801..1.0000`) and Mann–Whitney U (`p >= 0.5976`).
- **MI210 (`gfx90a`, BF16 `--fast`) fatbin & statistical parity (`220.6 s` full sweep + `53.96 s` 8/8 deterministic sweep):**
  - **VMM / HIP Graph self-test (`vprot-test-vmm`):** `ok=true`, `warp_size=64`, `graph_replay_max_err=0.0`, `reclaimed_mb=128.00`, `driver_vram_recovered_mb=128.00`, `graph_pool_hits=4`.
  - **Deterministic reproducibility (`8/8` standalone v0.3 engines):** Exact `0.0` run-to-run diff on `vprot-esmc`, `vprot-progen2`, `vprot-esm-if1`, `vprot-caliby`, `vprot-ef2inv`, `vprot-mosaic`, `vprot-atlasfold`, and `vprot-af2ig` (`rep_rmsd=0.0`, `pae_rep_diff=0.0`, `--exact` vs `--fast` RMSD `0.006367 Å`).
  - **Stochastic statistical parity (`8/8` engines, `N=8` seeds each, `--exact` FP32 vs `--fast` BF16):** Exact `0.0` same-seed reproducibility and `8/8` unique cross-seed samples on all 8 engines; sequence mean pairwise Hamming `0.8155..0.9143` (KS `p = 0.2827..0.9801`); structure pairwise Kabsch CA RMSD `0.20..12.38 Å` with `0.0` clashes on `rfdiff1`/`genie3`/`rfd3` (KS `p = 0.6601..1.0000`).
  - **MI210 Phase 1 & 3/3 XLA FFI 4-arch fatbins (BF16):** `vprot-boltzgen --fast` `9.65 ms/step` (`graph_vs_eager=0.0`), `vprot-boltzif` `decode=6.95 ms`, `vprot-rf2 --fast` `pLDDT=0.894955`, `vprot-mosaic` Tier B `bf16_grad_cos=0.999999877` + Tier A `fast_grad_cos=0.999998` (`det_diff_bits=0`, `trim=128.0 MiB`), `BindCraft2 _core.so` 4/4 VJP `cos=0.999999..1.000000` (`det_diff_bits=0`), and `_core_af2ig.so` `rec1 exact CA_RMSD=7.87e-6 Å` (`det_diff_bits=0`).

---

## 4. Verified AMD Instinct MI100 (`gfx908`) & MI210 (`gfx90a`) Benchmarks

All latencies below were measured on dedicated AMD Instinct GPUs (MI100 32 GB HBM2 CDNA1 `gfx908` with FP16 `--fast`, and MI210 64 GB HBM2e CDNA2 `gfx90a` with native BF16 `--fast`) with zero GPU contention:

| Workload | MI100 (`gfx908`, FP16 `--fast`) | MI210 (`gfx90a`, BF16 `--fast`) | Notes |
|---|---:|---:|---|
| **`vprot-mpnn` (`L=478, K=48, B=64`, FP32)** | **`243.97 ms/batch`** (`262.3 seq/s`) | — | Strict IEEE FP32 (`3.81 ms/seq`), `--serve` trim `352.16 MiB` |
| **`vprot-esmc` (`300M`, `L=256`, `--fast`)** | **`29.78 ms/seq`** (`33.6 seq/s`) | **`28.00 ms/seq`** (`35.7 seq/s`) | HIP Graph (`graph_hits=11` / `21`), resident `--serve` (`64 MiB` trimmed) |
| **`vprot-progen2` (`small`, `L=256`, `--fast`)** | **`7.39 ms/seq`** prefill (`135.4 seq/s`) | — | KV-cache decode **`569.6 tok/s`** |
| **`vprot-caliby` (`--serve`, `L=395, K=48`)** | **`286 ms`** | — | Full resident Potts prediction + DLMC sampling |
| **`vprot-boltzgen` (`3ivq`, `M=1600, N=176`, `rec=1`)** | **`10.72 ms/step`** `--fast` / **`31.66 ms/step`** `--exact` | **`9.65 ms/step`** (`--fast`) | HIP Graph enabled (`graph_vs_eager=0.0` on both) |
| **`vprot-pxdesign` (`N_tok=32, N_atom=148, B=2`)** | **`8.35 ms/step`** (`--exact`) | — | `--serve` (2 PDBs): `cond=786.7 ms`, `edm=750.2 ms` |
| **`vprot-rfd3` (`I=100, L=1400`, 100 steps, `--fast`)** | **`3.116 s`** (`31.2 ms/step`) | **`5.683 s`** (`56.8 ms/step`) | `graph_hits=98`, `0` steric clashes (`vmm_mb=462.23` on MI210) |
| **`vprot-genie3` (`--fast`)** | **`35.5 ms/step`** | — | 100-step DDIM (`L=48`, `--exact --graph`): `1.80 s` |
| **`vprot-complexa` (`--serve`)** | **`882.9 ms`** | — | Resident flow-matching + 12L AE decode (`393.7 MiB` trimmed) |
| **`vprot-atlasfold` (`--serve --fast`, `6MRR`, `L=68`)** | **`1,872.3 ms`** | — | `AtlasLM-3B` + monomer diffusion + confidence |
| **`vprot-relax` (`il3.pdb` warm `--serve` / `pdl1.pdb`)** | **`250.8 ms`** (`il3`) / **`1,567.7 ms`** (`pdl1`) | — | Heavy-atom Amber99SB L-BFGS, `0` violations |
