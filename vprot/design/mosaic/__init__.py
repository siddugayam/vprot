"""vprot.design.mosaic — Native CUDA differentiable Boltz-2 / AF3-lineage XLA FFI backend for Mosaic."""
from __future__ import annotations

from vprot.design.mosaic.accelerate import (
    DEFAULT_BARSTAR_SEQ,
    VprotBoltz2Trunk,
    accelerate_boltz2_trunk,
    ensure_ffi_registered,
    make_differentiable_af3_trunk,
)

__all__ = [
    "DEFAULT_BARSTAR_SEQ",
    "VprotBoltz2Trunk",
    "accelerate_boltz2_trunk",
    "ensure_ffi_registered",
    "make_differentiable_af3_trunk",
]
