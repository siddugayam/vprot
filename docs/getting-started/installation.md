# Installation

## NVIDIA CUDA (Prebuilt Binaries — No Local `nvcc` Required)

Prebuilt `manylinux_2_28` binaries (static `libcudart`, SHA-256 verified) are published automatically on GitHub Releases (`native-<hash>`) for `x86_64` and `aarch64` (DGX Spark `sm_121`) across CUDA 12 and CUDA 13:

```bash
# 1. Clone with submodules and install Python package (Python 3.12+)
git clone --recursive https://github.com/vbio-project/vprot.git
cd vprot
pip install -e ".[cuda12]"    # or ".[cuda13]" on CUDA 13 / DGX Spark

# 2. Fetch SHA-256-verified prebuilt native binaries for ALL engines (or compile locally if unavailable)
vprot fetch --all             # or: bash vprot/_build/build_ext.sh --all

# 3. Download & pack model weights for any engine (or --engine all)
vprot weights status
vprot weights setup --engine vprot-germinal   # or vprot-rfantibody, vprot-boltzgen, vprot-bindcraft2, all

# 4. Verify GPU, native binaries, and registered engines
vprot info
vprot engines
```

## Building Native CUDA Binaries from Source

Requires CMake >= 3.24 and CUDA Toolkit 12.x or 13.x:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;89;90;120;121"
cmake --build build -j
```

For `vprot-bindcraft2` / `vprot-germinal` differentiable AF2 extensions (`_core`) and `cf-af2`/`cf-af3`:

```bash
pip install -e third_party/BindCraft2 -e ".[cuda12,dev]"
bash vprot/_build/build_ext.sh --from-source --with-cf-af2
```

## Apple Silicon (macOS Metal)

All `vProt` engines ship with a native **Apple Silicon Metal** backend (`csrc/metal/`) requiring **only Xcode Command Line Tools** (no full Xcode, CUDA, or PyRosetta):

```bash
# Prerequisites: macOS 14+ (Apple Silicon M1-M4), Xcode Command Line Tools, CMake >= 3.24, Python 3.12
git clone --recursive https://github.com/vbio-project/vprot.git
cd vprot
pip install -e ".[dev]" "jax>=0.11,<0.12"

# Build all native Metal binaries + BindCraft2/Germinal _core + colabfold-metal (cf-af2 / cf-af3)
bash vprot/_build/build_ext.sh --all

# Download & pack weights (reuses the exact same .cudw format as CUDA)
vprot weights setup --engine all

# Verify Metal GPU, native binaries, and registered engines
vprot info
vprot engines
```

See [Apple Silicon (Metal)](../METAL_BACKEND.md) for architecture details, parity gates, and M4 Pro benchmarks.

## Managing Model Weights

`vProt` does not bundle or redistribute any model checkpoints. `vprot weights setup` downloads official checkpoints directly from each upstream host, prints the upstream license before downloading, and packs them locally into 256B-aligned `.cudw` slabs:

```bash
vprot weights status
vprot weights setup --engine vprot-rfantibody --dry-run
vprot weights setup --engine vprot-rfantibody
```

See [Model Weights & Licenses](../licensing.md) for the complete license table.
