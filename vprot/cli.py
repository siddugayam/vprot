"""Command-line entry point for cuDesign."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from vprot import __version__
from vprot.design.boltzgen.refold_bridge import CF_AF3_DIALECTS, normalize_cf_af3_dialect
from vprot.design.boltzgen.runner import find_colabfold_cuda_binary, run_cf_af3
from vprot.hub import format_command, list_engines, load_job_config, normalize_engine_name, run as hub_run
from vprot.design.rfantibody.runner import find_native_binary, list_available_binaries, run_native_binary
from vprot.runtime import detect_gpus, native_library_env
from vprot.serve.workers import EF2_VARIANTS

_WAVE1_NATIVE_BINARIES: tuple[str, ...] = (
    "vprot-esmc",
    "vprot-progen2",
    "vprot-esm-if1",
    "vprot-caliby",
    "vprot-rfdiff1",
    "vprot-pxdesign",
    "vprot-atlasfold",
    "vprot-genie3",
    "vprot-rfd3",
    "vprot-complexa",
    "vprot-ef2inv",
    "vprot-mosaic",
)


def _build_run_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="vprot run",
        description=(
            "Unified vProt hub: run any vProt engine from one CLI or JSON/YAML config — "
            "design (vprot-rfantibody, vprot-boltzgen, vprot-bindcraft2, vprot-germinal, vprot-germinal-multi), "
            "inverse folding (vprot-mpnn, vprot-solublempnn, vprot-abmpnn, vprot-boltzif), "
            "folding (vprot-rf2, vprot-boltz2, vprot-af2), or relaxation (vprot-relax)."
        ),
    )
    ap.add_argument(
        "--engine",
        "-e",
        type=str,
        default=None,
        help=(
            "Engine ID: vprot-rfantibody, vprot-boltzgen, vprot-bindcraft2, vprot-germinal, "
            "vprot-germinal-multi, vprot-mpnn, vprot-solublempnn, vprot-abmpnn, vprot-boltzif, "
            "vprot-relax, vprot-rf2, vprot-boltz2, or vprot-af2."
        ),
    )
    ap.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help="Optional JSON/YAML job config file; explicit CLI flags override config keys.",
    )
    ap.add_argument("--out-dir", "-o", type=Path, default=None, help="Output directory (required unless in --config)")
    ap.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory for automatic weight discovery")

    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--fast", action="store_true", help="Tensor Core fast mode (default)")
    mode_grp.add_argument("--exact", action="store_true", help="Strict lossless IEEE FP32 mode")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs, resolve weights/commands, and exit without running GPU work")

    # Shared design knobs (None means defer to --config or engine default)
    ap.add_argument("--num-designs", type=int, default=None, help="Number of designs / trajectories to generate")
    ap.add_argument("--seqs-per-design", type=int, default=None, help="Sequences per designed backbone (rfantibody, boltzgen)")
    ap.add_argument("--steps", "-T", type=int, default=None, help="Diffusion steps (rfantibody T=50; boltzgen steps=500)")
    ap.add_argument("--recycles", type=int, default=None, help="Structure/trunk recycles (rfantibody=10; boltzgen=3)")
    ap.add_argument("--temp", type=float, default=None, help="Inverse-folding sampling temperature")
    ap.add_argument("--seed", type=int, default=None, help="Random seed")
    ap.add_argument("--pdb", type=Path, default=None, help="Input PDB for inverse folding, relaxation, or RF2 folding")
    ap.add_argument("--pdbs", type=Path, nargs="+", default=None, help="Two or more state PDBs for multi-state inverse folding")
    ap.add_argument("--out-pdb", type=Path, default=None, help="Output PDB/CIF for relaxation or folding")
    ap.add_argument("--num-seqs", type=int, default=None, help="Number of sequences to sample per inverse-folding request")
    ap.add_argument("--omit", type=str, default=None, help="Amino acids to omit during inverse-folding sampling (default CX)")
    ap.add_argument("--loops", type=str, default=None, help="CDR loop specification for single-state inverse folding")
    ap.add_argument("--chains-to-design", type=str, default=None, help="Comma-separated chain IDs to redesign")
    ap.add_argument("--design-positions", type=str, default=None, help="1-based binder positions/ranges (e.g. 26-36,54-61)")
    ap.add_argument("--sequences", type=str, default=None, help="JSON file (or JSON string) of protein chains for vprot-af2/vprot-boltz2")
    ap.add_argument("--checkpoint", type=str, default=None, help="AF2 checkpoint name (vprot-af2)")
    ap.add_argument("--samples", type=int, default=None, help="Samples per seed (vprot-boltz2)")
    ap.add_argument("--name", type=str, default=None, help="Output/job name (vprot-boltz2)")

    # vProt-RFantibody options
    rfab_grp = ap.add_argument_group("vProt-RFantibody options (--engine vprot-rfantibody)")
    rfab_grp.add_argument("--target", type=Path, default=None, help="Target antigen PDB")
    rfab_grp.add_argument("--framework", type=Path, default=None, help="Antibody/nanobody HLT framework PDB")
    rfab_grp.add_argument("--design-loops", type=str, default=None, help="CDR loop lengths (e.g. 'H1:7,H2:6,H3:5-13')")
    rfab_grp.add_argument("--hotspots", type=str, default=None, help="Target hotspot residues (e.g. 'T305,T456')")
    rfab_grp.add_argument("--forced-lengths", type=str, default=None, help="Optional fixed loop lengths override")
    rfab_grp.add_argument("--out-quiver", type=Path, default=None, help="Output .qv Quiver path (default: <out-dir>/designs.qv)")
    rfab_grp.add_argument("--rfdiff-weights", type=Path, default=None, help="Explicit rfdiffusion_ab.cudw path")
    rfab_grp.add_argument("--mpnn-weights", type=Path, default=None, help="Explicit proteinmpnn_v48_020.cudw path")
    rfab_grp.add_argument("--rf2-weights", type=Path, default=None, help="Explicit rf2_ab.cudw path")
    rfab_grp.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture")
    rfab_grp.add_argument("--init-dir", type=Path, default=None, help="Legacy pre-featurized init directory")
    rfab_grp.add_argument("--template-pdb", type=Path, default=None, help="Legacy HLT template PDB")
    rfab_grp.add_argument("--L", type=int, default=None, help="Legacy sequence length")

    # vProt-BoltzGen options
    bg_grp = ap.add_argument_group("vProt-BoltzGen options (--engine vprot-boltzgen)")
    bg_grp.add_argument("--fixture", type=Path, default=None, help="Pre-featurized BoltzGen fixture directory")
    bg_grp.add_argument("--yaml", dest="yaml_path", type=Path, default=None, help="BoltzGen design YAML")
    bg_grp.add_argument("--mols-dir", type=Path, default=None, help="BoltzGen mols directory (when using --yaml)")
    bg_grp.add_argument("--weights", type=Path, default=None, help="Explicit boltzgen1_diverse.cudw path")
    bg_grp.add_argument("--if-weights", type=Path, default=None, help="Explicit boltzgen1_ifold.cudw path")
    bg_grp.add_argument("--M", type=int, default=None, help="Padded atom count (multiple of 32)")
    bg_grp.add_argument("--N", type=int, default=None, help="Token count")
    bg_grp.add_argument("--S", dest="S_msa", type=int, default=None, help="MSA row count")
    bg_grp.add_argument("--batch-size", type=int, default=None, help="Batched EDM trajectory count")
    bg_grp.add_argument("--greedy", action="store_true", default=None, help="Greedy BoltzIF decoding")
    bg_grp.add_argument("--refold", action="store_true", default=None, help="Refold designed sequences via resident cf-af3 --model=boltz2")
    bg_grp.add_argument("--boltz2-weights", type=Path, default=None, help="Boltz-2 weights directory for cf-af3")
    bg_grp.add_argument("--refold-seeds", type=int, nargs="+", default=None, help="Seeds for Boltz-2 refolding")

    # vProt-BindCraft2 options
    bc2_grp = ap.add_argument_group("vProt-BindCraft2 options (--engine vprot-bindcraft2)")
    bc2_grp.add_argument("--settings", type=Path, default=None, help="BindCraft2 campaign settings JSON")

    # vProt-Germinal & vProt-Germinal-Multi options
    germ_grp = ap.add_argument_group("vProt-Germinal & vProt-Germinal-Multi options (--engine vprot-germinal|vprot-germinal-multi)")
    germ_grp.add_argument("--targets", type=Path, nargs="+", default=None, help="Two or more target PDBs for germinal-multi")
    germ_grp.add_argument("--preset", type=str, choices=["vhh", "scfv"], default=None, help="Antibody preset (vhh or scfv)")
    germ_grp.add_argument("--target-chain", type=str, default=None, help="Target chain ID(s), default 'A'")
    germ_grp.add_argument("--framework-chain", type=str, default=None, help="Framework chain ID(s) in --framework PDB")
    germ_grp.add_argument("--binder-chain", type=str, default=None, help="Output binder chain ID, default 'B'")
    germ_grp.add_argument("--cdr-lengths", type=int, nargs="+", default=None, help="CDR loop lengths (e.g. 11 8 18)")
    germ_grp.add_argument("--fw-lengths", type=int, nargs="+", default=None, help="Framework segment lengths (e.g. 25 17 38 14)")
    germ_grp.add_argument("--logits-steps", type=int, default=None, help="Stage 1 logits optimization steps")
    germ_grp.add_argument("--softmax-steps", type=int, default=None, help="Stage 2 softmax annealing steps")
    germ_grp.add_argument("--search-steps", type=int, default=None, help="Stage 3 PSSM semigreedy steps")
    germ_grp.add_argument("--ablm-model", type=str, default=None, help="AbLM backend: auto, germline, ablang, iglm, or none")
    germ_grp.add_argument("--grad-merge", dest="grad_merge_method", type=str, default=None, help="AF2/AbLM merge: pcgrad, scale, mgda")
    germ_grp.add_argument("--multi-grad-merge", dest="multi_grad_merge_method", type=str, default=None, help="Multi-target merge: pcgrad, sum, mean, mgda")
    germ_grp.add_argument("--max-mpnn-sequences", type=int, default=None, help="Max top AbMPNN sequences to validate per trajectory")
    germ_grp.add_argument("--refold-backend", type=str, choices=["af2", "boltz2"], default=None, help="Blind co-folding backend (af2 or boltz2)")
    germ_grp.add_argument("--af2-weights", type=Path, default=None, help="Explicit AlphaFold2 weights directory")
    germ_grp.add_argument("--abmpnn-weights", type=Path, default=None, help="Explicit abmpnn.cudw path")
    germ_grp.add_argument("--no-relax", action="store_true", help="Skip native CUDA vprot-relax Amber99SB relaxation")
    germ_grp.add_argument("--n-relax", type=int, default=None, help="Number of GPU Amber99SB relax ensemble runs")
    germ_grp.add_argument("--amber-de", dest="compute_amber_dE", action="store_true", default=None, help="Compute GPU Amber99SB interaction energy ΔE")

    # vProt-Relax options
    relax_grp = ap.add_argument_group("vProt-Relax options (--engine vprot-relax)")
    relax_grp.add_argument("--score", action="store_true", default=None, help="Also compute PyRosetta-free interface biophysics")
    relax_grp.add_argument("--max-outer", type=int, default=None, help="Max L-BFGS outer iterations")
    relax_grp.add_argument("--max-iterations", type=int, default=None, help="Max L-BFGS inner iterations (0 = default)")
    relax_grp.add_argument("--tolerance", type=float, default=None, help="L-BFGS convergence tolerance")
    relax_grp.add_argument("--relax-score-mode", type=str, choices=["best", "average"], default=None, help="Multi-run score aggregation")

    # vProt-Fold options
    fold_grp = ap.add_argument_group("Fold options (--engine vprot-rf2|vprot-af2|vprot-boltz2)")
    fold_grp.add_argument("--out-path", type=Path, default=None, help="Output structure path (vprot-boltz2)")
    fold_grp.add_argument("--seeds", type=int, nargs="+", default=None, help="Model seeds (vprot-boltz2)")

    return ap


def _run_hub_cli(argv: list[str]) -> int:
    # Split optional `-- <extra_args...>` passthrough before parsing hub flags
    extra_args: list[str] = []
    if "--" in argv:
        split_idx = argv.index("--")
        hub_argv = argv[:split_idx]
        extra_args = argv[split_idx + 1 :]
    else:
        hub_argv = argv

    ap = _build_run_parser()
    args = ap.parse_args(hub_argv)

    cfg: dict[str, Any] = {}
    if args.config is not None:
        cfg = dict(load_job_config(args.config))

    engine = args.engine or cfg.pop("engine", None)
    if not engine:
        ap.error(
            "Provide --engine (vprot-rfantibody, vprot-boltzgen, vprot-bindcraft2, vprot-germinal, vprot-germinal-multi, "
            "vprot-mpnn, vprot-solublempnn, vprot-abmpnn, vprot-boltzif, vprot-relax, vprot-rf2, vprot-boltz2, vprot-af2) "
            "or set 'engine' in --config."
        )
    canonical_engine = normalize_engine_name(str(engine))

    out_dir = args.out_dir or cfg.pop("out_dir", None)
    if not out_dir:
        ap.error("Provide --out-dir or set 'out_dir' in --config.")

    weights_dir = args.weights_dir or cfg.pop("weights_dir", None)

    if args.exact:
        precision = "exact"
    elif args.fast:
        precision = "fast"
    else:
        precision = str(cfg.pop("precision", "fast"))

    dry_run = bool(args.dry_run or cfg.pop("dry_run", False))

    # Merge engine kwargs from config, then let explicit CLI flags win
    kwargs: dict[str, Any] = dict(cfg)
    cli_overrides: dict[str, Any] = {
        "num_designs": args.num_designs,
        "seqs_per_design": args.seqs_per_design,
        "steps": args.steps,
        "recycles": args.recycles,
        "temp": args.temp,
        "seed": args.seed,
        # RFantibody
        "target": args.target,
        "framework": args.framework,
        "design_loops": args.design_loops,
        "hotspots": args.hotspots,
        "forced_lengths": args.forced_lengths,
        "out_quiver": args.out_quiver,
        "rfdiff_weights": args.rfdiff_weights,
        "mpnn_weights": args.mpnn_weights,
        "rf2_weights": args.rf2_weights,
        "init_dir": args.init_dir,
        "template_pdb": args.template_pdb,
        "L": args.L,
        # BoltzGen
        "fixture": args.fixture,
        "yaml_path": args.yaml_path,
        "mols_dir": args.mols_dir,
        "weights": args.weights,
        "if_weights": args.if_weights,
        "M": args.M,
        "N": args.N,
        "S_msa": args.S_msa,
        "batch_size": args.batch_size,
        "greedy": args.greedy,
        "refold": args.refold,
        "boltz2_weights": args.boltz2_weights,
        "refold_seeds": args.refold_seeds,
        # BindCraft2
        "settings": args.settings,
        # Germinal / Germinal-multi
        "targets": args.targets,
        "preset": args.preset,
        "target_chain": args.target_chain,
        "framework_chain": args.framework_chain,
        "binder_chain": args.binder_chain,
        "cdr_lengths": args.cdr_lengths,
        "fw_lengths": args.fw_lengths,
        "logits_steps": args.logits_steps,
        "softmax_steps": args.softmax_steps,
        "search_steps": args.search_steps,
        "ablm_model": args.ablm_model,
        "grad_merge_method": args.grad_merge_method,
        "multi_grad_merge_method": args.multi_grad_merge_method,
        "max_mpnn_sequences": args.max_mpnn_sequences,
        "refold_backend": args.refold_backend,
        "af2_weights": args.af2_weights,
        "abmpnn_weights": args.abmpnn_weights,
        "n_relax": args.n_relax,
        "compute_amber_dE": args.compute_amber_dE,
        # Inverse folding (MPNN family / BoltzIF)
        "pdb": args.pdb,
        "pdbs": args.pdbs,
        "num_seqs": args.num_seqs,
        "omit": args.omit,
        "loops": args.loops,
        "chains_to_design": args.chains_to_design,
        "design_positions": args.design_positions,
        # Relax
        "out_pdb": args.out_pdb,
        "score": args.score,
        "max_outer": args.max_outer,
        "max_iterations": args.max_iterations,
        "tolerance": args.tolerance,
        "relax_score_mode": args.relax_score_mode,
        # Fold
        "sequences": args.sequences,
        "checkpoint": args.checkpoint,
        "samples": args.samples,
        "name": args.name,
        "out_path": args.out_path,
        "seeds": args.seeds,
    }
    for k, v in cli_overrides.items():
        if v is not None:
            kwargs[k] = v
    # Explicit CLI --target overrides config 'targets', and explicit CLI --targets overrides config 'target'
    if args.target is not None and args.targets is None:
        kwargs.pop("targets", None)
    elif args.targets is not None and args.target is None:
        kwargs.pop("target", None)
    if args.no_cuda_graph:
        kwargs["use_cuda_graph"] = False
    if args.no_relax:
        kwargs["relax"] = False
    if extra_args:
        merged_extra = list(kwargs.get("extra_args", []))
        merged_extra.extend(extra_args)
        kwargs["extra_args"] = merged_extra

    try:
        res = hub_run(
            canonical_engine,
            out_dir=Path(out_dir),
            precision=precision,
            weights_dir=Path(weights_dir) if weights_dir is not None else None,
            dry_run=dry_run,
            **kwargs,
        )
    except (ValueError, FileNotFoundError, ImportError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if res.dry_run:
        print(f"[vprot run --dry-run] engine={res.engine} precision={res.precision} out_dir={res.out_dir}")
        print(f"  command: {format_command(res.command)}")
        if res.metadata.get("env"):
            print(f"  env:     {json.dumps(res.metadata['env'])}")
        print(f"  outputs: {json.dumps(res.artifacts)}")
    else:
        print(
            f"[vprot run] engine={res.engine} precision={res.precision} "
            f"candidates={len(res.candidates)} elapsed={res.elapsed_sec:.2f}s "
            f"summary={res.out_dir / 'vprot_run.json'}"
        )
    return int(res.exit_code)


def _run_engines_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="vprot engines",
        description="List registered vProt engines, modalities, and native binary/weight readiness.",
    )
    ap.add_argument("--weights-dir", type=Path, default=None, help="Weights root directory to probe")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    engines = list_engines(weights_dir=args.weights_dir)
    if args.as_json:
        print(json.dumps(engines, indent=2))
        return 0

    print(f"vProt {__version__} — Registered Engines:")
    for name, info in engines.items():
        status = "READY" if info.get("ready") else "NOT BUILT"
        aliases = f" ({', '.join(info['aliases'])})" if info.get("aliases") else ""
        mods = ", ".join(info.get("modalities", ()))
        print(f"  - {name}{aliases} [{status}] | modalities: {mods}")
        print(f"      {info['description']}")
    return 0


def _run_relax_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="vprot relax",
        description="Native CUDA Amber99SB GPU relaxation (omm-relax) + optional PyRosetta-free interface scoring.",
    )
    ap.add_argument("--pdb", type=Path, required=True, help="Input protein complex PDB")
    ap.add_argument("--out", type=Path, required=True, help="Output relaxed PDB")
    ap.add_argument("--n-relax", type=int, default=1, help="Number of relax runs (best lowest-energy kept)")
    ap.add_argument("--seed", type=int, default=0, help="Hydrogen placement seed")
    ap.add_argument("--score", action="store_true", help="Also print PyRosetta-free interface biophysical scores as JSON")
    ap.add_argument("--target-chain", type=str, default="A")
    ap.add_argument("--binder-chain", type=str, default="B")
    ap.add_argument("--amber-de", action="store_true", help="Compute GPU Amber99SB interaction energy ΔE")
    args = ap.parse_args(argv)

    from vprot.design.relax.biophysics import relax_structure, score_interface_pyrosetta_free

    try:
        if args.score:
            res = score_interface_pyrosetta_free(
                args.pdb,
                target_chain=args.target_chain,
                binder_chain=args.binder_chain,
                relax=True,
                relaxed_out_pdb=args.out,
                n_relax=args.n_relax,
                relax_seed=args.seed,
                compute_amber_dE=args.amber_de,
            )
            print(json.dumps(res, indent=2))
        else:
            ro = relax_structure(args.pdb, args.out, seed=args.seed, n_relax=args.n_relax)
            print(json.dumps(ro.to_dict(), indent=2))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_fetch_cli(argv: list[str]) -> int:
    """Fetch SHA-256-verified prebuilt native CUDA binaries from GitHub Releases."""
    from vprot._build.fetch_prebuilt import main as fetch_prebuilt_main

    # Default to --all if user didn't pass an explicit artifact selector or --help
    explicit_flags = {"--all", "--bins-only", "--with-cf-af2", "--with-vprot-bins", "--with-cudesign-bins", "-h", "--help"}
    forwarded = list(argv)
    if not any(a in explicit_flags for a in forwarded):
        forwarded = ["--all", *forwarded]
    return int(fetch_prebuilt_main(forwarded))


def _run_serve_cli(argv: list[str]) -> int:
    """Launch the persistent multi-model resident GPU serving daemon (`vprot serve`)."""
    import asyncio

    from vprot.serve.server import ServeConfig, VProtServer

    ap = argparse.ArgumentParser(
        prog="vprot serve",
        description="Start the persistent multi-model vProt GPU inference & design server (REST + SSE).",
    )
    ap.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    ap.add_argument(
        "--unix-socket",
        type=Path,
        default=None,
        help="Bind a 0600 Unix domain socket instead of TCP host:port (recommended on shared multi-user nodes)",
    )
    ap.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="Fraction of GPU VRAM reserved for resident model pool with LRU eviction (default: 0.85)",
    )
    ap.add_argument(
        "--vram-budget-mb",
        type=float,
        default=None,
        help="Optional explicit VRAM budget in MiB (overrides --gpu-memory-utilization)",
    )
    ap.add_argument(
        "--batch-wait-ms",
        type=float,
        default=15.0,
        help="Micro-batching coalescing window in ms per (model, L_bucket) (default: 15.0)",
    )
    ap.add_argument(
        "--max-batch-size",
        type=int,
        default=16,
        help="Maximum coalesced requests per length bucket (default: 16)",
    )
    ap.add_argument(
        "--preload",
        type=str,
        default="",
        help="Comma-separated models to preload into VRAM on startup (e.g. 'vprot-mpnn,vprot-relax')",
    )
    ap.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory for automatic discovery")
    ap.add_argument("--work-root", type=Path, default=None, help="Scratch directory for server temp/design artifacts")
    ap.add_argument("--request-timeout", type=float, default=600.0, help="Per-request timeout in seconds")
    ap.add_argument("--api-key", type=str, default=None, help="Optional Bearer token required on all non-/health endpoints")
    ap.add_argument(
        "--api-key-file",
        type=Path,
        default=None,
        help="Read Bearer token from file (or write generated 0600 token file when combined with --auto-api-key)",
    )
    ap.add_argument(
        "--auto-api-key",
        action="store_true",
        help="Generate a random Bearer token at startup and write it to --api-key-file (or <work-root>/api.key)",
    )
    ap.add_argument(
        "--allow-read-root",
        type=Path,
        action="append",
        default=[],
        help="Restrict server-side input path reads to this directory (repeatable)",
    )
    ap.add_argument(
        "--allow-write-root",
        type=Path,
        action="append",
        default=[],
        help="Restrict server-side output path writes to this directory (repeatable)",
    )
    ap.add_argument("--cors-allow-origin", type=str, default=None, help="Optional CORS Access-Control-Allow-Origin header")
    ap.add_argument(
        "--allowed-host",
        type=str,
        action="append",
        default=[],
        help="Extra Host header name accepted on a loopback-bound server, e.g. a tunnel alias (repeatable)",
    )
    ap.add_argument("--max-connections", type=int, default=128, help="Max concurrent HTTP connections (default: 128)")

    prec = ap.add_mutually_exclusive_group()
    prec.add_argument("--fast", action="store_true", help="Tensor Core fast mode (default)")
    prec.add_argument("--exact", action="store_true", help="Strict lossless IEEE FP32 mode")

    args = ap.parse_args(argv)
    if not (0 <= args.port <= 65535):
        ap.error(f"--port must be in [0, 65535], got {args.port}")
    if args.batch_wait_ms < 0:
        ap.error("--batch-wait-ms must be >= 0")
    if args.max_batch_size < 1:
        ap.error("--max-batch-size must be >= 1")
    if args.request_timeout <= 0:
        ap.error("--request-timeout must be > 0")
    if args.vram_budget_mb is not None and args.vram_budget_mb <= 0:
        ap.error("--vram-budget-mb must be > 0")
    if args.max_connections < 1:
        ap.error("--max-connections must be >= 1")

    has_any_key = bool(
        args.api_key or args.api_key_file or args.auto_api_key or os.environ.get("VPROT_API_KEY", "").strip()
    )
    if args.unix_socket is None and args.host not in ("127.0.0.1", "localhost", "::1") and not has_any_key:
        print(
            f"[vprot serve] WARNING: binding non-loopback host {args.host!r} without --api-key/--auto-api-key; "
            "consider setting --auto-api-key and --allow-read-root/--allow-write-root.",
            file=sys.stderr,
        )

    preload_list = [m.strip() for m in args.preload.split(",") if m.strip()]
    cfg = ServeConfig(
        host=args.host,
        port=args.port,
        unix_socket=args.unix_socket,
        gpu_memory_utilization=args.gpu_memory_utilization,
        vram_budget_mb=args.vram_budget_mb,
        batch_wait_ms=args.batch_wait_ms,
        max_batch_size=args.max_batch_size,
        preload=preload_list,
        weights_dir=args.weights_dir,
        precision="exact" if args.exact else "fast",
        work_root=args.work_root,
        request_timeout_s=args.request_timeout,
        api_key=args.api_key,
        api_key_file=args.api_key_file,
        auto_api_key=args.auto_api_key,
        allow_read_roots=list(args.allow_read_root or []),
        allow_write_roots=list(args.allow_write_root or []),
        cors_allow_origin=args.cors_allow_origin,
        max_connections=args.max_connections,
        allowed_hosts=list(args.allowed_host or []),
    )
    server = VProtServer(cfg)
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass
    except (ValueError, KeyError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_colabfold_binary(name: str, args: list[str]) -> int:
    import subprocess

    bin_path = find_colabfold_cuda_binary(name)
    if bin_path is None:
        raise FileNotFoundError(
            f"Native binary '{name}' not found. Build with `bash third_party/colabfold-cuda/build.sh`."
        )
    proc = subprocess.run([str(bin_path), *args], check=False, env=native_library_env())
    return int(proc.returncode)


def _extract_model_arg(argv: list[str], *, default: str, known_positional: set[str] | None = None) -> tuple[str | None, list[str]]:
    """Extract `--model <val>` / `--model=<val>` (or optional leading positional model) from `argv`."""
    rest: list[str] = []
    model: str | None = None
    i = 0
    if argv and not argv[0].startswith("-") and known_positional and argv[0].strip().lower() in known_positional:
        model = argv[0].strip().lower()
        i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--model" and i + 1 < len(argv):
            model = argv[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("--model="):
            model = tok.split("=", 1)[1].strip().lower()
            i += 1
            continue
        rest.append(tok)
        i += 1
    return (model if model is not None else default), rest


def _run_fold_cli(argv: list[str]) -> int:
    """Dispatch `vprot fold` to `cf-af3 --model=<dialect>`, `cf-ef2`, `cf-af2`, `vprot-af2ig`, or `vprot-rf2`."""
    import subprocess

    help_text = (
        "usage: vprot fold [--model <model>] [native-model-args...]\n\n"
        "Native CUDA structure prediction & initial-guess scoring dispatcher.\n\n"
        "Supported --model values:\n"
        "  cf-af3 dialects : vprot-boltz2 (default), vprot-af3, vprot-openfold3, vprot-chai1,\n"
        "                    vprot-protenix2, vprot-rf3, vprot-openbind0, vprot-opendde,\n"
        "                    vprot-opendde2, vprot-intellifold2, vprot-mol1, vprot-helico\n"
        "                    (raw dialect names like boltz2, af3, chai1, rosettafold3 also accepted)\n"
        "  cf-ef2 ESMFold2 : vprot-esmfold2, ef2-fast-600m, ef2-fast-300m, ef2-fast, ef2,\n"
        "                    ef2.1-fast, ef2.1\n"
        "  cf-af2 AF2      : vprot-af2, model_1_ptm..model_5_ptm, model_1_multimer_v3..model_5_multimer_v3\n"
        "  AF2 InitialGuess: vprot-af2ig\n"
        "  RF2 Antibody    : vprot-rf2\n"
        "  AtlasFold       : vprot-atlasfold\n\n"
        "Pass `--model <model> --help` to inspect all flags of the underlying native binary.\n"
    )
    has_explicit_model = any(
        t == "--model" or t.startswith("--model=") for t in argv
    )
    if not argv or (not has_explicit_model and argv[0] in ("-h", "--help")):
        print(help_text)
        return 0

    known_models: set[str] = {
        "vprot-af3",
        "vprot-boltz2",
        "vprot-openfold3",
        "vprot-chai1",
        "vprot-protenix2",
        "vprot-rf3",
        "vprot-openbind0",
        "vprot-opendde",
        "vprot-opendde2",
        "vprot-intellifold2",
        "vprot-mol1",
        "vprot-helico",
        "vprot-esmfold2",
        "esmfold2",
        "vprot-af2",
        "af2",
        "vprot-af2ig",
        "af2ig",
        "vprot-rf2",
        "rf2",
        "vprot-atlasfold",
        "atlasfold",
        *CF_AF3_DIALECTS,
        *EF2_VARIANTS,
    }
    model, rest = _extract_model_arg(argv, default="vprot-boltz2", known_positional=known_models)
    assert model is not None

    try:
        if model in ("vprot-esmfold2", "esmfold2"):
            return _run_colabfold_binary("cf-ef2", rest)
        if model in EF2_VARIANTS:
            return _run_colabfold_binary("cf-ef2", [f"--model={model}", *rest])
        if model in ("vprot-af2", "af2"):
            return _run_colabfold_binary("cf-af2", rest)
        if (model.startswith("model_") and (model.endswith("_ptm") or model.endswith("_multimer_v3"))):
            return _run_colabfold_binary("cf-af2", [f"--model={model}", *rest])
        if model in ("vprot-af2ig", "af2ig"):
            af2ig_args = list(rest)
            if af2ig_args and af2ig_args[0] not in ("score", "serve", "-h", "--help"):
                af2ig_args = ["score", *af2ig_args]
            proc = subprocess.run(
                [sys.executable, "-m", "vprot.design.af2ig", *af2ig_args],
                check=False,
                env=native_library_env(),
            )
            return int(proc.returncode)
        if model in ("vprot-rf2", "rf2"):
            return run_native_binary("vprot-rf2", rest)
        if model in ("vprot-atlasfold", "atlasfold"):
            return run_native_binary("vprot-atlasfold", rest)

        dialect = normalize_cf_af3_dialect(model)
        return run_cf_af3([f"--model={dialect}", *rest])
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _run_embed_cli(argv: list[str]) -> int:
    """Dispatch `vprot embed` to native CUDA pLM binaries (`vprot-esmc` or `vprot-progen2`)."""
    help_text = (
        "usage: vprot embed [--model vprot-esmc|vprot-progen2] [native-plm-args...]\n\n"
        "Native CUDA protein language model embedding, scoring, and generation dispatcher.\n\n"
        "Supported --model values:\n"
        "  vprot-esmc    (default) Native CUDA ESM-C 300M/600M/6B (`vprot-esmc`)\n"
        "  vprot-progen2           Native CUDA ProGen2 causal pLM (`vprot-progen2`)\n\n"
        "Pass `--model <model> --help` to inspect all flags of the underlying native binary.\n"
    )
    has_explicit_model = any(
        t == "--model" or t.startswith("--model=") for t in argv
    )
    if not argv or (not has_explicit_model and argv[0] in ("-h", "--help")):
        print(help_text)
        return 0

    plm_map = {
        "vprot-esmc": "vprot-esmc",
        "esmc": "vprot-esmc",
        "vprot-progen2": "vprot-progen2",
        "progen2": "vprot-progen2",
    }
    model, rest = _extract_model_arg(argv, default="vprot-esmc", known_positional=set(plm_map.keys()))
    assert model is not None
    binary = plm_map.get(model)
    if binary is None:
        print(
            f"Error: Unsupported embed model {model!r}. Expected one of: vprot-esmc, vprot-progen2.",
            file=sys.stderr,
        )
        return 1
    plm_args = list(rest)
    if plm_args and plm_args[0] not in (
        "embed",
        "score",
        "generate",
        "serve",
        "--serve",
        "verify",
        "bench",
        "-h",
        "--help",
    ):
        plm_args = ["embed", *plm_args]
    try:
        return run_native_binary(binary, plm_args)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Unified hub commands
    if raw and raw[0] == "serve":
        return _run_serve_cli(raw[1:])
    if raw and raw[0] == "fold":
        return _run_fold_cli(raw[1:])
    if raw and raw[0] == "embed":
        return _run_embed_cli(raw[1:])
    if raw and raw[0] == "run":
        return _run_hub_cli(raw[1:])
    if raw and raw[0] == "engines":
        return _run_engines_cli(raw[1:])
    if raw and raw[0] == "relax":
        return _run_relax_cli(raw[1:])
    if raw and raw[0] == "fetch":
        return _run_fetch_cli(raw[1:])
    if raw and raw[0] == "weights":
        from vprot.weights import weights_cli_main

        return weights_cli_main(raw[1:])

    # Direct passthrough so `--help` and native flags reach CUDA executables unmodified
    if raw and raw[0] == "mpnn":
        return run_native_binary("vprot-mpnn", raw[1:])
    if raw and raw[0] == "boltzif":
        return run_native_binary("vprot-boltzif", raw[1:])
    if raw and raw[0] == "pxdesign":
        return run_native_binary("vprot-pxdesign", raw[1:])
    if raw and raw[0] == "genie3":
        return run_native_binary("vprot-genie3", raw[1:])
    if raw and raw[0] == "rfd3":
        return run_native_binary("vprot-rfd3", raw[1:])
    if raw and raw[0] == "complexa":
        return run_native_binary("vprot-complexa", raw[1:])
    if raw and raw[0] == "ef2inv":
        return run_native_binary("vprot-ef2inv", raw[1:])
    if raw and raw[0] == "mosaic":
        return run_native_binary("vprot-mosaic", raw[1:])
    if raw and raw[0] == "boltzgen":
        if len(raw) >= 2 and raw[1] == "ifold":
            return run_native_binary("vprot-boltzif", raw[2:])
        if len(raw) >= 2 and raw[1] == "refold":
            return run_cf_af3(["--model=boltz2", *raw[2:]])
        if len(raw) >= 2 and raw[1] == "run-all":
            from vprot.design.boltzgen.pipeline import main as boltzgen_run_all_main

            return boltzgen_run_all_main(raw[2:])
        if len(raw) >= 2 and raw[1] in ("design", "run"):
            return run_native_binary("vprot-boltzgen", raw[2:])
    if len(raw) >= 2 and raw[0] == "rfantibody" and raw[1] in ("run", "rfdiff", "rf2"):
        mapping = {
            "run": "vprot-rfab",
            "rfdiff": "vprot-rfdiff",
            "rf2": "vprot-rf2",
        }
        return run_native_binary(mapping[raw[1]], raw[2:])
    if raw and raw[0] in ("bindcraft2", "bc2"):
        try:
            from vprot.design.bindcraft2 import cli as bc2_cli
        except ImportError as exc:
            print(
                f"bc2_cuda is not available in this Python environment ({exc}). "
                "Install bindcraft2 dependencies (pip install -e third_party/BindCraft2 && pip install -e '.[cuda12,dev]').",
                file=sys.stderr,
            )
            return 1
        return int(bc2_cli.main(raw[1:]) or 0)

    ap = argparse.ArgumentParser(
        prog="vprot",
        description="vProt (cuDesign): High-throughput native C++/CUDA engines for protein foundation models.",
    )
    ap.add_argument("--version", action="version", version=f"vProt {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("info", help="Print detected GPUs and available native CUDA binaries")
    p_serve = sub.add_parser("serve", help="Start resident multi-model GPU serving daemon (REST + SSE)")
    p_serve.add_argument("extra", nargs=argparse.REMAINDER)
    p_fold = sub.add_parser("fold", help="Run native CUDA structure prediction (cf-af3 dialects, cf-ef2, cf-af2, vprot-af2ig, vprot-rf2)")
    p_fold.add_argument("extra", nargs=argparse.REMAINDER)
    p_embed = sub.add_parser("embed", help="Run native CUDA pLM embeddings, scoring, or generation (vprot-esmc, vprot-progen2)")
    p_embed.add_argument("extra", nargs=argparse.REMAINDER)
    p_run = sub.add_parser("run", help="Unified design entrypoint (--engine vprot-rfantibody|vprot-boltzgen|vprot-bindcraft2|vprot-germinal|vprot-germinal-multi or --config)")
    p_run.add_argument("extra", nargs=argparse.REMAINDER)
    p_eng = sub.add_parser("engines", help="List registered design engines and readiness")
    p_eng.add_argument("extra", nargs=argparse.REMAINDER)
    p_rel = sub.add_parser("relax", help="Native CUDA Amber99SB GPU relaxation + PyRosetta-free interface scoring")
    p_rel.add_argument("extra", nargs=argparse.REMAINDER)
    p_fetch = sub.add_parser("fetch", help="Download SHA-256-verified prebuilt native CUDA binaries from GitHub Releases")
    p_fetch.add_argument("extra", nargs=argparse.REMAINDER)
    p_weights = sub.add_parser("weights", help="Inspect, download, and pack model weights for all cuDesign engines")
    p_weights.add_argument("extra", nargs=argparse.REMAINDER)

    p_mpnn = sub.add_parser("mpnn", help="Run native CUDA ProteinMPNN (vprot-mpnn)")
    p_mpnn.add_argument("extra", nargs=argparse.REMAINDER)

    p_rfab = sub.add_parser("rfantibody", help="Run zero-DGL native CUDA RFantibody engines")
    rfab_sub = p_rfab.add_subparsers(dest="rfab_cmd")
    for sub_name, desc in (
        ("run", "Resident 3-stage pipeline (vprot-rfab)"),
        ("rfdiff", "Zero-DGL RFdiffusion_Ab backbone denoiser (vprot-rfdiff)"),
        ("rf2", "Zero-DGL RF2_Ab structure predictor (vprot-rf2)"),
    ):
        sp = rfab_sub.add_parser(sub_name, help=desc)
        sp.add_argument("extra", nargs=argparse.REMAINDER)

    p_boltzif = sub.add_parser("boltzif", help="Run native CUDA BoltzIF all-atom inverse folding (vprot-boltzif)")
    p_boltzif.add_argument("extra", nargs=argparse.REMAINDER)

    p_pxdesign = sub.add_parser("pxdesign", help="Run native CUDA PXDesign zero-trunk binder diffusion (vprot-pxdesign)")
    p_pxdesign.add_argument("extra", nargs=argparse.REMAINDER)

    p_genie3 = sub.add_parser("genie3", help="Run native CUDA Genie 3 SE(3) IPA branched-polymer diffusion (vprot-genie3)")
    p_genie3.add_argument("extra", nargs=argparse.REMAINDER)

    p_rfd3 = sub.add_parser("rfd3", help="Run native CUDA RFdiffusion3 all-atom EDM diffusion (vprot-rfd3)")
    p_rfd3.add_argument("extra", nargs=argparse.REMAINDER)

    p_complexa = sub.add_parser("complexa", help="Run native CUDA Proteina-Complexa flow-matching binder design (vprot-complexa)")
    p_complexa.add_argument("extra", nargs=argparse.REMAINDER)

    p_ef2inv = sub.add_parser("ef2inv", help="Run native CUDA ESMFold2 differentiable binder hallucination (vprot-ef2inv)")
    p_ef2inv.add_argument("extra", nargs=argparse.REMAINDER)

    p_mosaic = sub.add_parser("mosaic", help="Run native CUDA Mosaic differentiable multi-backend binder design (vprot-mosaic)")
    p_mosaic.add_argument("extra", nargs=argparse.REMAINDER)

    p_bgen = sub.add_parser("boltzgen", help="Run native CUDA BoltzGen-1, BoltzIF, and Boltz-2 refolding")
    bgen_sub = p_bgen.add_subparsers(dest="bgen_cmd")
    for sub_name, desc in (
        ("design", "All-atom BoltzGen-1 diffusion generator (vprot-boltzgen)"),
        ("ifold", "All-atom BoltzIF inverse folding (vprot-boltzif)"),
        ("refold", "Boltz-2 structure refolding via cf-af3 --model=boltz2"),
        ("run-all", "Resident end-to-end BoltzGen-1 -> BoltzIF -> optional Boltz-2 refolding pipeline"),
    ):
        sp = bgen_sub.add_parser(sub_name, help=desc)
        sp.add_argument("extra", nargs=argparse.REMAINDER)

    p_bc2 = sub.add_parser("bindcraft2", aliases=["bc2"], help="Run native CUDA BindCraft2 differentiable AF2 design (bc2_cuda)")
    p_bc2.add_argument("extra", nargs=argparse.REMAINDER)

    args = ap.parse_args(argv)
    if args.cmd == "info" or args.cmd is None:
        gpus = detect_gpus()
        print(f"vProt {__version__} (cuDesign native GPU engine)")
        if gpus:
            for idx, g in enumerate(gpus):
                cap = g.compute_cap
                if cap and cap[0].isdigit():
                    arch_label = f"sm_{cap.replace('.', '')}"
                else:
                    arch_label = cap or "gpu"
                print(
                    f"  GPU {idx}: {g.name} ({arch_label}, "
                    f"{g.memory_mib} MiB, driver {g.driver_version})"
                )
        else:
            print("  GPUs: none detected (CPU host)")
        bins = list_available_binaries()
        found = [k for k, v in bins.items() if v is not None]
        for w1_bin in _WAVE1_NATIVE_BINARIES:
            if w1_bin not in found and find_native_binary(w1_bin) is not None:
                found.append(w1_bin)
        for cf_name in ("cf-af3", "cf-af2", "cf-ef2"):
            if find_colabfold_cuda_binary(cf_name) is not None:
                found.append(cf_name)
        print(f"  Native binaries: {', '.join(found) if found else 'none built yet'}")
        eng_summary = ", ".join(
            f"{name} ({'ready' if info.get('ready') else 'not built'})"
            for name, info in list_engines().items()
        )
        print(f"  Engines: {eng_summary}")
        return 0

    if args.cmd == "mpnn":
        return run_native_binary("vprot-mpnn", list(args.extra))

    if args.cmd == "boltzif":
        return run_native_binary("vprot-boltzif", list(args.extra))

    if args.cmd == "pxdesign":
        return run_native_binary("vprot-pxdesign", list(args.extra))

    if args.cmd == "genie3":
        return run_native_binary("vprot-genie3", list(args.extra))

    if args.cmd == "rfd3":
        return run_native_binary("vprot-rfd3", list(args.extra))

    if args.cmd == "complexa":
        return run_native_binary("vprot-complexa", list(args.extra))

    if args.cmd == "ef2inv":
        return run_native_binary("vprot-ef2inv", list(args.extra))

    if args.cmd == "mosaic":
        return run_native_binary("vprot-mosaic", list(args.extra))

    if args.cmd == "boltzgen":
        if args.bgen_cmd == "design":
            return run_native_binary("vprot-boltzgen", list(args.extra))
        if args.bgen_cmd == "ifold":
            return run_native_binary("vprot-boltzif", list(args.extra))
        if args.bgen_cmd == "refold":
            return run_cf_af3(["--model=boltz2", *list(args.extra)])
        if args.bgen_cmd == "run-all":
            from vprot.design.boltzgen.pipeline import main as boltzgen_run_all_main

            return boltzgen_run_all_main(list(args.extra))
        p_bgen.print_help()
        return 1

    if args.cmd == "rfantibody":
        mapping = {
            "run": "vprot-rfab",
            "rfdiff": "vprot-rfdiff",
            "rf2": "vprot-rf2",
        }
        if args.rfab_cmd not in mapping:
            p_rfab.print_help()
            return 1
        return run_native_binary(mapping[args.rfab_cmd], list(args.extra))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
