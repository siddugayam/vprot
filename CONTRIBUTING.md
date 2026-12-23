# Contributing to vProt (`vbio-project/vprot`)

Welcome! `vProt` is building the open-source, high-throughput GPU inference and design engine for protein foundation models. Contributions of all sizes — new model adapters, CUDA/HIP/Metal kernels, featurizers, biophysical metrics, benchmarks, tests, and docs — are warmly encouraged.

## High-Impact Areas to Contribute

1. **New Protein Model Ports:** `ESM-C`, `IgLM`, `AbLang`, `LigandMPNN`, `OpenFold3`, `Chai-1`, `Protenix`, `RFD4-Proteina`.
2. **Serving & Virtualized Memory (`v0.2`):** CUDA VMM (`cuMemCreate`/`cuMemMap`) arena, target prefix caching, continuous length-bucketed batching, REST/SSE endpoints.
3. **Hardware Backends:** AMD ROCm/HIP (`MI300X`), Apple Silicon Metal kernel optimizations (fused FlashAttention / `csrc/metal/`), and FP8 Tensor Core optimizations for Hopper/Blackwell (`sm_90`/`sm_120`).
4. **Featurizers & Biophysics:** Native C++ mmCIF/YAML featurizers, zero-PyRosetta interface metrics, and Mol\* browser UI (`vprot ui`).

## Engineering Standards

Every new kernel or model port must uphold two core invariants:
- **Strict Oracle Parity (`--exact`):** Include a deterministic parity test comparing against the upstream PyTorch/JAX reference in strict IEEE FP32 (e.g., RMSD, log-prob max diff, `pLDDT`/`i_pAE`/`i_pTM`) before claiming speedups.
- **Paired Reproducible Benchmarks:** Measure wall-clock latency, throughput, and peak GPU VRAM on the same GPU and inputs in isolated processes.

## Local Development Setup

```bash
git clone --recursive https://github.com/vbio-project/vprot.git
cd vprot
pip install -e ".[dev]" "jax>=0.11,<0.12"

# Run the CPU test suite (matches GitHub Actions CI)
JAX_PLATFORMS=cpu pytest -v \
  tests/test_smoke.py tests/test_hub.py tests/test_germinal.py tests/test_weights.py tests/test_serve.py \
  tests/bindcraft2/test_prebuilt_fetch.py tests/bindcraft2/test_weight_mapping.py \
  tests/bindcraft2/test_benchmark_metadata.py
```

For native C++/CUDA development (requires CMake >= 3.24 and CUDA 12.9+ or 13.0+):

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;89;90;120"
cmake --build build -j
```

For native Apple Silicon Metal development (macOS 14+ arm64, Xcode Command Line Tools only, CMake >= 3.24):

```bash
# Build all native Metal binaries + Metal BindCraft2/Germinal _core extension
bash vprot/_build/build_ext.sh --with-vprot-bins
# Add --all to also build third_party/colabfold-metal (cf-af2 / cf-af3 / cf-ef2)
```

## Licensing

Original contributions to `vProt` are licensed under the **Apache License 2.0** ([LICENSE](LICENSE)). Do not vendor GPL or non-commercial upstream code into `csrc/` or `vprot/`; keep upstream references as submodules under `third_party/` with attribution in [NOTICE](NOTICE).
