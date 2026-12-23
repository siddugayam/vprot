# vProt

[![vBio](https://img.shields.io/badge/vBio-vbio.dev-00d294?logoColor=white)](https://vbio.dev/)
[![Documentation](https://img.shields.io/badge/docs-vprot.vbio.dev-4f46e5?logo=materialformkdocs&logoColor=white)](https://vprot.vbio.dev/)
[![License](https://img.shields.io/badge/code%20license-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/vbio-project/vprot/actions/workflows/ci.yml/badge.svg)](https://github.com/vbio-project/vprot/actions/workflows/ci.yml)

**High-throughput, memory-efficient native C++/CUDA, AMD ROCm/HIP, and Apple Silicon Metal inference and design engine for protein foundation models** — part of the **[vBio Project](https://vbio.dev/)**.

`vProt` replaces heavy Python/PyTorch/JAX/DGL/PyRosetta stacks with resident-weight native GPU engines, whole-step CUDA/HIP Graphs, virtualized GPU arenas, and Apple Silicon Metal — delivering multi-× speedups and lower VRAM with **strict IEEE FP32 oracle parity (`--exact`)** across NVIDIA Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120`), DGX Spark (`sm_121`), AMD Instinct / Radeon ROCm (`gfx908`, `gfx90a`, `gfx942`, `gfx1100`), and Apple Silicon (`M1`–`M4`).

> [!CAUTION]
> 1. **License Scope & Weights:** Apache License 2.0 covers **only** original code written for `vProt`. `vProt` never bundles, mirrors, or re-licenses model weights — checkpoints are fetched directly from upstream hosts under their own licenses. See **[Model Weights & Licenses](docs/licensing.md)**, [LICENSE](LICENSE), and [NOTICE](NOTICE).
> 2. **Upstream Model Behavior:** Native reimplementations aim for numerical parity with each upstream oracle and have no bearing on upstream scientific claims.
> 3. **Vibecoded — Issues & PRs Welcome:** Things can break; please [open an issue](https://github.com/vbio-project/vprot/issues) or PR ([CONTRIBUTING.md](CONTRIBUTING.md)).

## Supported Engines (`v0.2.0`)

All engines support `--fast` (default Tensor Core / Matrix Core / MPS) and `--exact` (strict FP32), unified execution (`vprot run`), and resident multi-model serving (`vprot serve`) on **NVIDIA CUDA**, **AMD ROCm / HIP**, and **Apple Silicon Metal**:

| Engine ID | Upstream Reference | Verified Highlights |
|---|---|---|
| **`vprot-rfantibody`** | [RFantibody](https://github.com/RosettaCommons/RFantibody) | Zero-DGL resident 3-stage pipeline (`0.00018 Å` FP32 parity, `2.87×` `--fast`, `2.58×` lower VRAM) |
| **`vprot-mpnn` / `vprot-solublempnn` / `vprot-abmpnn` / `vprot-boltzif`** | ProteinMPNN / SolubleMPNN / AbMPNN / BoltzIF | Inverse folding, single- and tied multi-state; bit-exact FP32 (`0.0` greedy), up to `9,444 seq/s` CUDA / `1,523 seq/s` Metal |
| **`vprot-boltzgen`** | [BoltzGen](https://github.com/HannesStark/boltzgen) | Lossless FP32 (`0.00029 Å`), `4.93×` trunk, `6.75×` EDM (`1,831 designs/min` at `B=16`) |
| **`vprot-bindcraft2`** | [BindCraft2](https://github.com/PacesaLab/BindCraft2) | Differentiable AF2 `_core` + resident `vprot-af2` (54-test CUDA gate; Metal FP32 grad `cos = 1.000000`) |
| **`vprot-germinal`** & **`vprot-germinal-multi`** | [Germinal](https://github.com/SantiagoMille/germinal) & [Germinal-multi](https://github.com/twidatalla/germinal-multi) | 100% PyRosetta-free single/multi-target design (`3.41×–4.67×` vs JAX, `13.2×` `vprot-abmpnn`) |
| **`vprot-relax`** | `colabfold-cuda` / `colabfold-metal` | Zero-dependency GPU Amber99SB relaxer (`93 ms` GPU / `102 ms` HTTP CUDA, `256 ms` Metal, `0` violations) |
| **`vprot-rf2` / `vprot-boltz2` / `vprot-af2`** | RF2_Ab / [Boltz-2](https://github.com/jwohlwend/boltz) / AlphaFold2 | Folding engines exposed through the same Hub: native RF2_Ab, resident `cf-af3 --model=boltz2`, and resident `cf-af2` |

Every row above is available through **`vprot serve`** and the unified Hub **`vprot run --engine <id>`** (plus `vprot engines`, `vprot weights setup --engine <id>`, and the Python `vprot.run` API).

## Benchmarks at a Glance

![vProt Native CUDA Speedups Across Protein Foundation Model Families](docs/assets/vprot_speedups.png)

![Resident Multi-Model Serving: Warm Steady-State HTTP Latency & 4-Arch Soak](docs/assets/vprot_serving_latency.png)

> All charts are reproducibly generated via `python benchmarks/plot_readme_charts.py`. See the **[Full Documentation & Benchmarks](https://vprot.vbio.dev/)** for inverse-folding scaling, Metal vs. CUDA profiles, and strict FP32 parity tables.

## Quick Start

Prebuilt SHA-256-verified CUDA 12/13 binaries (`x86_64` & `aarch64`) require no local `nvcc` (for macOS Metal or building from source, see [Installation](docs/getting-started/installation.md)):

```bash
git clone --recursive https://github.com/vbio-project/vprot.git && cd vprot
pip install -e ".[cuda12]"                      # or ".[cuda13]"
vprot fetch --all                               # prebuilt native binaries
vprot weights setup --engine vprot-rfantibody   # downloads from upstream (prints license)
vprot engines                                   # verify binaries & weights
```

Run a design pipeline or launch the resident multi-model server:

```bash
# Unified Hub CLI
vprot run --engine vprot-rfantibody \
  --target third_party/RFantibody/scripts/examples/example_inputs/rsv_site3.pdb \
  --framework third_party/RFantibody/scripts/examples/example_inputs/h-NbBCII10.pdb \
  --design-loops "H1:7,H2:6,H3:5-13" --hotspots "T305,T456" \
  --num-designs 4 --seqs-per-design 2 --out-dir out_rfab

# Resident Multi-Model Serving (REST + SSE, CUDA VMM + LRU Graph Pools)
vprot serve --host 127.0.0.1 --port 8000 --preload vprot-mpnn,vprot-relax
```

```python
from vprot import VProtClient

with VProtClient("http://127.0.0.1:8000") as client:
    mpnn = client.inverse_fold(pdb_path="vhh.pdb", model="vprot-mpnn", num_seqs=8, temp=0.1)
    rel  = client.relax(pdb_path="complex.pdb", score=True)
```

## Documentation

Full guides, per-engine recipes, serving API reference, and benchmark reports live at **[vprot.vbio.dev](https://vprot.vbio.dev/)** (also browsable directly in [`docs/`](docs/)):

- **[Installation](docs/getting-started/installation.md)** — CUDA 12/13 prebuilts, source builds, Apple Silicon Metal, and weight setup
- **[Quick Start & Hub CLI](docs/getting-started/quickstart.md)** — `vprot run`, Python API, `vprot serve`, and repository layout
- **Engine Guides:** [vProt-RFantibody & MPNN](docs/engines/rfantibody.md) · [vProt-BoltzGen & BoltzIF](docs/engines/boltzgen.md) · [vProt-BindCraft2](docs/engines/bindcraft2.md) · [vProt-Germinal & Relax](docs/engines/germinal.md)
- **[Resident Serving & VMM](docs/SERVING_ARCHITECTURE.md)** · **[AMD ROCm (HIP)](docs/ROCM_BACKEND.md)** · **[Apple Silicon Metal](docs/METAL_BACKEND.md)** · **[Architecture Blueprint](docs/ARCHITECTURE_BLUEPRINT.md)** · **[Roadmap](ROADMAP.md)**
- **[Model Weights & Third-Party Licenses](docs/licensing.md)** — per-model upstream license table & hosting terms

## Acknowledgements

Development, verification, and GPU benchmarking of `vProt` were supported in part by the **University of Pittsburgh Center for Research Computing and Data** (`RRID:SCR_022735`) through the computing resources provided—specifically the HTC cluster, which is supported by NIH award number `S10OD028483`.

## License

`vProt` original code is released under the **Apache License 2.0** ([LICENSE](LICENSE)). Model weights are never bundled or re-licensed and remain governed by their upstream terms (defaults: MIT / CC BY 4.0; optional AF3/IgLM: non-commercial; BindCraft2/TurboCraft2: source-available hosting-restricted) — see **[docs/licensing.md](docs/licensing.md)** and **[NOTICE](NOTICE)**.
