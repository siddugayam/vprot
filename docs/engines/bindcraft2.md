# vProt-BindCraft2

Differentiable AF2-Multimer/PTM hallucination accelerated via `vprot.design.bindcraft2._core` (`nanobind` + XLA FFI + whole-step CUDA Graphs / Apple Silicon Metal) and resident `cf-af2` refolding.

!!! note "Upstream Hosting Restriction"
    `third_party/BindCraft2` is governed by the BindCraft2 Source-Available License (Hosting-Restricted), and `vprot/design/bindcraft2/async_stage.py` is governed by AriaxBio SAL 1.0. Free for internal academic and commercial use; third-party SaaS hosting requires a commercial license. See [Model Weights & Licenses](../licensing.md).

## 1. Install & Build

```bash
# Install BindCraft2 submodule + vProt CUDA 12 (or cuda13 on DGX Spark; omit on macOS Metal)
pip install -e third_party/BindCraft2 -e ".[cuda12,dev]"

# Fetch prebuilt verified native binaries (or pass --from-source to compile locally)
bash vprot/_build/build_ext.sh --from-source --with-cf-af2

# Setup AlphaFold 2 parameters
vprot weights setup --engine vprot-bindcraft2
```

## 2. Verify & Run

```bash
vprot info
vprot bindcraft2 selfcheck

# Run via Unified Hub
vprot run --engine vprot-bindcraft2 \
  --settings third_party/BindCraft2/examples/pdl1_denovo.json \
  --out-dir out_bc2

# Or directly via passthrough CLI
vprot bindcraft2 run --settings third_party/BindCraft2/examples/pdl1_denovo.json
```
