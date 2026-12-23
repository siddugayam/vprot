# Quick Start & Hub CLI

## Unified Hub (`vprot run` & Python API)

Run any native engine from a single CLI or Python API with automatic weight discovery, `--fast` default / `--exact` opt-in precision, `--dry-run`, JSON/YAML job configs, and normalized `vprot_run.json` output summaries. Supported engines cover design (`vprot-rfantibody`, `vprot-boltzgen`, `vprot-bindcraft2`, `vprot-germinal`, `vprot-germinal-multi`), inverse folding (`vprot-mpnn`, `vprot-solublempnn`, `vprot-abmpnn`, `vprot-boltzif`), folding (`vprot-rf2`, `vprot-boltz2`, `vprot-af2`), and relaxation (`vprot-relax`):

```bash
# Inspect registered engines and binary/weight readiness
vprot engines

# vProt-RFantibody (auto-discovers weights under weights/rfantibody/)
vprot run --engine vprot-rfantibody \
  --target third_party/RFantibody/scripts/examples/example_inputs/rsv_site3.pdb \
  --framework third_party/RFantibody/scripts/examples/example_inputs/h-NbBCII10.pdb \
  --design-loops "H1:7,H2:6,H3:5-13" --hotspots "T305,T456" \
  --num-designs 4 --seqs-per-design 2 --out-dir out_rfab

# vProt-BoltzGen -> vProt-BoltzIF -> optional vProt-Boltz2 refolding
vprot run --engine vprot-boltzgen --fixture fixtures/boltzgen_3ivq \
  --num-designs 4 --batch-size 4 --seqs-per-design 4 --out-dir out_bg

# vProt-BindCraft2 differentiable AF2 hallucination
vprot run --engine vprot-bindcraft2 \
  --settings third_party/BindCraft2/examples/pdl1_denovo.json --out-dir out_bc2

# vProt-Germinal (single-target) & vProt-Germinal-Multi (K-target, PyRosetta-free)
vprot run --engine vprot-germinal --target third_party/germinal/pdbs/pdl1.pdb \
  --framework third_party/germinal/pdbs/nb.pdb --hotspots A56 --preset vhh --out-dir out_germ

vprot run --engine vprot-germinal-multi \
  --targets third_party/germinal-multi/pdbs/egfr_diii.pdb third_party/germinal-multi/pdbs/egfr_diii_challenge.pdb \
  --framework third_party/germinal-multi/pdbs/scfv.pdb --hotspots A43,A98,A133 --preset scfv --out-dir out_gmulti

# Standalone native GPU Amber99SB relaxation + PyRosetta-free interface scoring
vprot relax --pdb complex.pdb --out complex_relaxed.pdb --score --amber-de

# Inverse folding through the same unified Hub
vprot run --engine vprot-mpnn --pdb vhh.pdb --num-seqs 8 --temp 0.1 --out-dir out_mpnn
vprot run --engine vprot-abmpnn --pdbs wt.pdb mut.pdb --binder-chain B \
  --design-positions 26-36,54-61 --num-seqs 8 --out-dir out_abmpnn
vprot run --engine vprot-boltzif --fixture fixtures/boltzgen_3ivq --M 1600 --N 176 --out-dir out_if

# Folding and relaxation through the same unified Hub
vprot run --engine vprot-rf2 --pdb complex.pdb --recycles 10 --out-pdb rf2_fold.pdb --out-dir out_rf2
vprot run --engine vprot-boltz2 --sequences chains.json --out-pdb fold.cif --out-dir out_b2
vprot run --engine vprot-af2 --sequences chains.json --out-pdb af2_fold.pdb --out-dir out_af2
vprot run --engine vprot-relax --pdb complex.pdb --out-pdb relaxed.pdb --score --out-dir out_relax
```

From Python:

```python
import vprot

res = vprot.run(
    "vprot-germinal-multi",
    out_dir="out_gmulti",
    targets=[
        "third_party/germinal-multi/pdbs/egfr_diii.pdb",
        "third_party/germinal-multi/pdbs/egfr_diii_challenge.pdb",
    ],
    framework="third_party/germinal-multi/pdbs/scfv.pdb",
    hotspots="A43,A98,A133",
    preset="scfv",
)
```

## Resident Multi-Model Serving (`vprot serve` & `VProtClient`)

Keep `vprot-mpnn`, `vprot-abmpnn`, `vprot-boltzif`, `vprot-relax`, `vprot-rfantibody`, `vprot-boltzgen`, `vprot-rf2`, `vprot-boltz2`, and `vprot-af2` resident in GPU VRAM behind an async HTTP/1.1 + SSE API:

```bash
vprot serve --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.85 \
  --preload vprot-mpnn,vprot-relax \
  --batch-wait-ms 15 --max-batch-size 16
```

```python
from vprot import VProtClient

with VProtClient("http://127.0.0.1:8000") as client:
    # 13.5–31.5 ms warm HTTP inverse folding (avoids ~300 ms/call process & weight-load startup)
    mpnn = client.inverse_fold(pdb_path="vhh.pdb", model="vprot-mpnn", num_seqs=8, temp=0.1)
    ab   = client.inverse_fold(pdbs=["wt.pdb", "mut.pdb"], model="vprot-abmpnn", binder_chain="B", design_positions="26-36")

    # 102 ms warm HTTP (93 ms GPU) Amber99SB relaxation + PyRosetta-free biophysics
    rel  = client.relax(pdb_path="complex.pdb", score=True)

    # Streaming vprot-rfantibody design over Server-Sent Events (SSE)
    for ev in client.design_stream(
        engine="vprot-rfantibody",
        target="rsv.pdb",
        framework="vhh.pdb",
        design_loops="H1:7,H2:6,H3:10-14",
    ):
        print(ev["event"], ev["data"])
```

See [Resident Serving & VMM](../SERVING_ARCHITECTURE.md) for the full REST/SSE reference and security options.

## Repository Layout

```text
vprot/
├── csrc/
│   ├── common/       # Shared backend-agnostic C++ headers (cudw_reader.hpp, serve_ipc.hpp)
│   ├── cuda/         # Native CUDA backends (common/, mpnn/, boltzgen/, rfantibody/, relax/, bindcraft2/)
│   └── metal/        # Native Apple Silicon Metal backends (common/, mpnn/, boltzgen/, rfantibody/, relax/, bindcraft2/)
├── vprot/            # Unified Hub CLI, design/, serve/, _build/ (build_ext.sh, prebuilt helpers), _packers/ (CUDW weight packers)
├── third_party/      # Upstream submodules (RFantibody, boltzgen, BindCraft2, colabfold-cuda, colabfold-metal, germinal, germinal-multi)
├── tests/            # Smoke, serving, deterministic oracle parity, and BindCraft2 test suites
├── benchmarks/       # Paired upstream-vs-vProt throughput, latency & VRAM harnesses
├── LICENSES/         # Upstream / file-specific licenses (AriaxBio-SAL-1.0 for async_stage.py)
└── docs/             # MkDocs documentation, architecture blueprints & benchmark reports
```
