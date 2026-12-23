"""Native CUDA AlphaFold 2 Initial Guess runner and resident JSON-over-stdio daemon.

Reuses:
  - `vprot.design.bindcraft2.weights` (read-only DeepMind `.npz` loader & residue tables)
  - `vprot.design.af2ig._core_af2ig` (native CUDA AF2 trunk with `prev_pos` initial-guess injection)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from vprot.design.af2ig.featurizer import (
    Af2IgFeatures,
    ParsedComplex,
    build_af2ig_features,
    parse_pdb_complex,
    parse_pdb_file,
)
from vprot.design.af2ig.metrics import (
    compute_af2ig_scores,
    format_af2ig_pdb,
    sanitize_json_float,
)


def _preload_cuda_libs() -> None:
    if sys.platform == "darwin":
        return
    import ctypes
    from vprot.runtime import discover_nvidia_lib_dirs

    for lib_dir in discover_nvidia_lib_dirs():
        d = Path(lib_dir)
        for name in ("libcublasLt.so.12", "libcublas.so.12", "libcublasLt.so.13", "libcublas.so.13"):
            cand = d / name
            if cand.is_file():
                try:
                    ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _import_core():
    _preload_cuda_libs()
    from vprot.design.af2ig import _core_af2ig  # type: ignore[attr-defined]

    return _core_af2ig


def _load_residue_tables() -> dict[str, np.ndarray]:
    from vprot.design.bindcraft2.weights import residue_geometry_tables

    return residue_geometry_tables()


def _load_checkpoint_params(weights_dir: str | Path, checkpoint: str):
    from vprot.design.bindcraft2.weights import load_af2_checkpoint_params

    return load_af2_checkpoint_params(str(weights_dir), checkpoint)


class Af2InitialGuessRunner:
    """Resident native CUDA AlphaFold 2 Initial Guess predictor."""

    def __init__(
        self,
        weights_dir: str | Path,
        *,
        checkpoint: str = "model_1_ptm",
        fast_mode: bool = True,
        core_module: Any | None = None,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.checkpoint = str(checkpoint)
        self.fast_mode = bool(fast_mode)
        self._core = core_module if core_module is not None else _import_core()
        self._model_id: int | None = None
        self._is_multimer: bool = "multimer" in self.checkpoint
        self._load_model()

    def _load_model(self) -> None:
        core = self._core
        if not core.has_residue_tables():
            core.set_residue_tables(_load_residue_tables())
        if core.has_model(self.checkpoint):
            self._model_id = int(core.get_model_id(self.checkpoint))
            return

        ckpt = _load_checkpoint_params(self.weights_dir, self.checkpoint)
        self._is_multimer = bool(ckpt.is_multimer)
        meta = core.CheckpointMeta()
        meta.is_multimer = ckpt.is_multimer
        meta.has_templates = ckpt.has_templates
        meta.has_pae = ckpt.has_pae
        meta.n_extra_blocks = ckpt.n_extra_blocks
        meta.n_main_blocks = ckpt.n_main_blocks
        meta.n_tmpl_blocks = ckpt.n_tmpl_blocks
        meta.tmpl_heads = ckpt.tmpl_heads
        meta.tmpl_factor = ckpt.tmpl_factor
        meta.tmpl_att_heads = ckpt.tmpl_att_heads
        meta.tmpl_att_dim = ckpt.tmpl_att_dim
        meta.tmpl_row_features = ckpt.tmpl_row_features
        meta.msa_classes = ckpt.msa_classes
        meta.position_scale = ckpt.position_scale
        self._model_id = int(
            core.load_checkpoint(self.checkpoint, meta, ckpt.params, cache_bf16=self.fast_mode)
        )

    def predict_features(
        self,
        feats: Af2IgFeatures,
        *,
        num_recycle: int = 3,
        use_initial_guess: bool = True,
        fast_mode: bool | None = None,
        mask_template_interchain: bool = False,
    ) -> dict[str, np.ndarray]:
        assert self._model_id is not None
        use_bf16 = self.fast_mode if fast_mode is None else bool(fast_mode)
        return self._core.forward(
            int(self._model_id),
            feats.target_feat,
            feats.msa_feat,
            feats.aatype,
            feats.residue_index,
            feats.asym_id,
            feats.entity_id,
            feats.sym_id,
            feats.seq_mask,
            feats.msa_mask,
            feats.template_aatype,
            feats.template_pos,
            feats.template_mask,
            feats.template_1d_feat,
            feats.template_1d_mask,
            feats.initial_guess,
            bool(use_initial_guess),
            int(num_recycle),
            bool(use_bf16),
            bool(mask_template_interchain),
        )

    def score_parsed(
        self,
        parsed: ParsedComplex,
        *,
        num_recycle: int = 3,
        use_initial_guess: bool = True,
        max_amide_dist: float = 3.0,
        strict_upstream_mask: bool = True,
        fast_mode: bool | None = None,
        return_pdb: bool = True,
        out_pdb: str | Path | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        feats = build_af2ig_features(
            parsed,
            max_amide_dist=max_amide_dist,
            strict_upstream_mask=strict_upstream_mask,
        )
        raw = self.predict_features(
            feats,
            num_recycle=num_recycle,
            use_initial_guess=use_initial_guess,
            fast_mode=fast_mode,
            mask_template_interchain=False,
        )
        scores = compute_af2ig_scores(
            parsed.atom37_pos,
            raw["atom37"],
            raw["plddt_logits"],
            raw["pae_logits"],
            binder_len=parsed.binder_len,
            monomer=parsed.monomer,
        )
        pdb_text = format_af2ig_pdb(
            parsed.aatype,
            raw["atom37"],
            raw["atom37_mask"],
            scores["plddt_array"],
            binder_len=parsed.binder_len,
            monomer=parsed.monomer,
        )
        out_path_str: str | None = None
        if out_pdb:
            p = Path(out_pdb)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(pdb_text, encoding="utf-8")
            out_path_str = str(p)

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        res: dict[str, Any] = {
            "ok": True,
            "model": "vprot-af2ig",
            "checkpoint": self.checkpoint,
            "precision": "fast" if (self.fast_mode if fast_mode is None else fast_mode) else "exact",
            "L": len(parsed.sequence),
            "binder_len": parsed.binder_len,
            "monomer": parsed.monomer,
            "pae_interaction": sanitize_json_float(scores["pae_interaction"]),
            "pae_binder": sanitize_json_float(scores["pae_binder"]),
            "pae_target": sanitize_json_float(scores["pae_target"]),
            "plddt_binder": sanitize_json_float(scores["plddt_binder"]),
            "plddt_target": sanitize_json_float(scores["plddt_target"]),
            "plddt_total": sanitize_json_float(scores["plddt_total"]),
            "binder_aligned_rmsd": sanitize_json_float(scores["binder_aligned_rmsd"]),
            "target_aligned_rmsd": sanitize_json_float(scores["target_aligned_rmsd"]),
            "elapsed_ms": round(elapsed_ms, 2),
        }
        if out_path_str is not None:
            res["out_pdb"] = out_path_str
        if return_pdb:
            res["predicted_pdb"] = pdb_text
        return res

    def score_pdb_text(
        self,
        pdb_text: str,
        *,
        binder_chain: str | None = None,
        target_chain: str | None = None,
        binder_len: int | None = None,
        monomer: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        parsed = parse_pdb_complex(
            pdb_text.splitlines(),
            binder_chain=binder_chain,
            target_chain=target_chain,
            binder_len=binder_len,
            force_monomer=monomer,
        )
        return self.score_parsed(parsed, **kwargs)

    def score_pdb_file(
        self,
        pdb_path: str | Path,
        *,
        binder_chain: str | None = None,
        target_chain: str | None = None,
        binder_len: int | None = None,
        monomer: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        parsed = parse_pdb_file(
            pdb_path,
            binder_chain=binder_chain,
            target_chain=target_chain,
            binder_len=binder_len,
            force_monomer=monomer,
        )
        return self.score_parsed(parsed, **kwargs)

    def trim_scratch(self) -> float:
        reclaimed_bytes = int(self._core.trim_scratch())
        return reclaimed_bytes / (1024.0 * 1024.0)

    def vram_info_mb(self) -> tuple[float, float, float]:
        free_b, total_b = self._core.cuda_mem_info()
        mib = 1024.0 * 1024.0
        free_mb = free_b / mib
        total_mb = total_b / mib
        used_mb = max(0.0, (total_b - free_b) / mib)
        return used_mb, free_mb, total_mb


def _emit_json(obj: dict[str, Any], out_stream) -> None:
    line = json.dumps(obj, separators=(",", ":"), allow_nan=False)
    out_stream.write(line + "\n")
    out_stream.flush()


def run_stdio_daemon(
    runner: Af2InitialGuessRunner,
    *,
    in_stream=None,
    out_stream=None,
) -> int:
    """Persistent resident JSON-over-stdio daemon compatible with `vprot.serve.workers.JsonStdioWorker`."""
    inp = in_stream if in_stream is not None else sys.stdin
    out = out_stream if out_stream is not None else sys.stdout

    used_mb, free_mb, total_mb = runner.vram_info_mb()
    _emit_json(
        {
            "event": "ready",
            "model": "vprot-af2ig",
            "checkpoint": runner.checkpoint,
            "precision": "fast" if runner.fast_mode else "exact",
            "vmm_active": True,
            "vram_used_mb": round(used_mb, 2),
            "vram_free_mb": round(free_mb, 2),
            "vram_total_mb": round(total_mb, 2),
        },
        out,
    )

    req_count = 0
    for raw_line in inp:
        line = raw_line.strip()
        if not line:
            continue
        req_id = ""
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("JSON request must be an object")
            if "id" in req and req["id"] is not None:
                req_id = str(req["id"])
            op = str(req.get("op", ""))

            if op in ("quit", "shutdown"):
                _emit_json({"id": req_id, "ok": True, "event": "bye"}, out)
                break

            if op == "ping":
                used_mb, free_mb, _ = runner.vram_info_mb()
                _emit_json(
                    {
                        "id": req_id,
                        "ok": True,
                        "model": "vprot-af2ig",
                        "checkpoint": runner.checkpoint,
                        "precision": "fast" if runner.fast_mode else "exact",
                        "requests": req_count,
                        "vram_used_mb": round(used_mb, 2),
                        "vram_free_mb": round(free_mb, 2),
                    },
                    out,
                )
                continue

            if op == "trim":
                reclaimed = runner.trim_scratch()
                used_mb, _, _ = runner.vram_info_mb()
                _emit_json(
                    {
                        "id": req_id,
                        "ok": True,
                        "reclaimed_mb": round(reclaimed, 2),
                        "vram_used_mb": round(used_mb, 2),
                    },
                    out,
                )
                continue

            if op in ("score", "fold"):
                pdb_text = req.get("pdb")
                pdb_path = req.get("pdb_path")
                if not pdb_text and not pdb_path:
                    raise ValueError("af2ig score/fold requires 'pdb' or 'pdb_path'")
                binder_chain = req.get("binder_chain")
                target_chain = req.get("target_chain")
                binder_len = req.get("binder_len")
                if binder_len is not None:
                    binder_len = int(binder_len)
                monomer = bool(req.get("monomer", False))
                recycles = int(req.get("recycles", 3))
                use_ig = bool(req.get("use_initial_guess", True))
                max_amide_dist = float(req.get("max_amide_dist", 3.0))
                strict_mask = bool(req.get("strict_upstream_mask", True))
                out_pdb = req.get("out_pdb")
                return_pdb = bool(req.get("return_pdb", not out_pdb))
                if recycles < 0 or recycles > 20:
                    raise ValueError("recycles must be in [0, 20]")

                if pdb_text:
                    resp = runner.score_pdb_text(
                        str(pdb_text),
                        binder_chain=binder_chain,
                        target_chain=target_chain,
                        binder_len=binder_len,
                        monomer=monomer,
                        num_recycle=recycles,
                        use_initial_guess=use_ig,
                        max_amide_dist=max_amide_dist,
                        strict_upstream_mask=strict_mask,
                        return_pdb=return_pdb,
                        out_pdb=out_pdb,
                    )
                else:
                    resp = runner.score_pdb_file(
                        str(pdb_path),
                        binder_chain=binder_chain,
                        target_chain=target_chain,
                        binder_len=binder_len,
                        monomer=monomer,
                        num_recycle=recycles,
                        use_initial_guess=use_ig,
                        max_amide_dist=max_amide_dist,
                        strict_upstream_mask=strict_mask,
                        return_pdb=return_pdb,
                        out_pdb=out_pdb,
                    )
                resp["id"] = req_id
                req_count += 1
                _emit_json(resp, out)
                continue

            _emit_json({"id": req_id, "ok": False, "error": f"Unknown op for af2ig daemon: {op!r}"}, out)
        except Exception as exc:
            _emit_json({"id": req_id, "ok": False, "error": str(exc)}, out)

    return 0
