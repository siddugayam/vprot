"""CLI & resident JSON-over-stdio entrypoint for `vprot-af2ig` (`python -m vprot.design.af2ig`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from vprot.design.af2ig.runner import Af2InitialGuessRunner, run_stdio_daemon


def _default_weights_dir() -> Path:
    here = Path(__file__).resolve()
    for cand in (here.parents[3] / "weights" / "alphafold", Path.cwd() / "weights" / "alphafold"):
        if cand.exists():
            return cand
    return Path("weights/alphafold")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vprot-af2ig",
        description="Native CUDA AlphaFold 2 Initial Guess interface scorer and resident daemon",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # serve subcommand
    ps = sub.add_parser("serve", help="Run resident JSON-over-stdio daemon")
    ps.add_argument("--weights-dir", type=Path, default=_default_weights_dir())
    ps.add_argument("--checkpoint", type=str, default="model_1_ptm")
    prec_s = ps.add_mutually_exclusive_group()
    prec_s.add_argument("--fast", action="store_true", default=True, help="BF16 Tensor Cores (default)")
    prec_s.add_argument("--exact", action="store_true", default=False, help="Strict IEEE FP32 oracle parity")

    # score subcommand
    pc = sub.add_parser("score", help="Score one or more binder-target PDB complexes")
    pc.add_argument("--weights-dir", type=Path, default=_default_weights_dir())
    pc.add_argument("--checkpoint", type=str, default="model_1_ptm")
    pc.add_argument("--pdb", type=Path, required=True, help="Input PDB file (or directory of PDBs)")
    pc.add_argument("--out-pdb", type=Path, default=None, help="Output predicted PDB path (single input)")
    pc.add_argument("--out-dir", type=Path, default=None, help="Output directory (multi input)")
    pc.add_argument("--binder-chain", type=str, default=None)
    pc.add_argument("--target-chain", type=str, default=None)
    pc.add_argument("--binder-len", type=int, default=None)
    pc.add_argument("--monomer", action="store_true", default=False)
    pc.add_argument("--recycles", type=int, default=3)
    pc.add_argument("--no-initial-guess", action="store_true", default=False)
    pc.add_argument("--max-amide-dist", type=float, default=3.0)
    prec_c = pc.add_mutually_exclusive_group()
    prec_c.add_argument("--fast", action="store_true", default=True)
    prec_c.add_argument("--exact", action="store_true", default=False)

    args = parser.parse_args(argv)
    fast_mode = not bool(args.exact)

    runner = Af2InitialGuessRunner(
        args.weights_dir,
        checkpoint=args.checkpoint,
        fast_mode=fast_mode,
    )

    if args.cmd == "serve":
        return run_stdio_daemon(runner)

    if args.cmd == "score":
        in_path: Path = args.pdb
        pdb_files = sorted(in_path.glob("*.pdb")) if in_path.is_dir() else [in_path]
        if not pdb_files:
            print(f"No PDB files found at {in_path}", file=sys.stderr)
            return 1
        results = []
        for p in pdb_files:
            out_p = args.out_pdb
            if out_p is None and args.out_dir is not None:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                out_p = args.out_dir / f"{p.stem}_af2pred.pdb"
            res = runner.score_pdb_file(
                p,
                binder_chain=args.binder_chain,
                target_chain=args.target_chain,
                binder_len=args.binder_len,
                monomer=args.monomer,
                num_recycle=args.recycles,
                use_initial_guess=not args.no_initial_guess,
                max_amide_dist=args.max_amide_dist,
                return_pdb=False,
                out_pdb=out_p,
            )
            res["input_pdb"] = str(p)
            results.append(res)
        print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
