"""Tier A Python/JAX XLA FFI bridge for vprot-mosaic.

Wraps the native CUDA differentiable AF3-lineage trunk (`vprot.design.mosaic._core`,
powered by `colabfold-cuda/grad/` with `freezeParams()`, `setDeterministic()`, and
VMM growable `ARENA`) as zero-copy JAX XLA FFI custom calls (`vprot_mosaic_af3_fwd`
and `vprot_mosaic_af3_bwd`) exposed via `@jax.custom_vjp`.

Usage:
    import jax, jax.numpy as jnp
    from vprot.design.mosaic import VprotBoltz2Trunk, DEFAULT_BARSTAR_SEQ

    trunk = VprotBoltz2Trunk("weights/mosaic/af3am-boltz2", family="boltz2")
    fn = trunk.make_fn(binder_length=40, target_sequence=DEFAULT_BARSTAR_SEQ, recycles=1, use_bf16=True)
    x0 = jnp.full((40, 20), 0.05, dtype=jnp.float32)
    (loss, aux), grad_x = jax.value_and_grad(lambda x: my_loss(fn(x)), has_aux=True)(x0)
"""
from __future__ import annotations

import atexit
from pathlib import Path
from typing import Callable, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

DEFAULT_BARSTAR_SEQ = (
    "KKAVINGEQIRSISDLHQTLKKELALPEYYGENLDALWDALTGWVEYPLVLEWRQFEQSKQLTENGAESVLQVFREAKAEGADITIILS"
)

_FFI_REGISTERED = False


def ensure_ffi_registered() -> None:
    """Register `vprot_mosaic_af3_fwd` and `vprot_mosaic_af3_bwd` XLA FFI targets once."""
    global _FFI_REGISTERED
    if _FFI_REGISTERED:
        return
    from vprot.design.mosaic import _core

    plat = "cpu" if jax.default_backend() == "cpu" else "CUDA"
    jax.ffi.register_ffi_target(
        "vprot_mosaic_af3_fwd",
        _core.af3_fwd_ffi_capsule(),
        platform=plat,
    )
    jax.ffi.register_ffi_target(
        "vprot_mosaic_af3_bwd",
        _core.af3_bwd_ffi_capsule(),
        platform=plat,
    )
    atexit.register(_core.trim)
    _FFI_REGISTERED = True


def make_differentiable_af3_trunk(
    binder_length: int,
    target_length: int,
    pair_dim: int = 128,
    single_dim: int = 384,
    distogram_bins: int = 64,
    recycles: int = 1,
    use_bf16: bool = True,
    deterministic: bool = False,
) -> Callable[[Array], tuple[Array, Array, Array]]:
    """Return a `@jax.custom_vjp` function mapping `x_binder: [Lb, 20]` -> `(distogram, pair, single)`.

    The caller must have already loaded the weight bundle via `_core.load_bundle(...)`
    and prepared the complex via `_core.prepare_complex(binder_length, target_sequence)`.
    Both forward and backward execute directly on XLA's active CUDA stream with zero host copies.
    """
    ensure_ffi_registered()
    L = int(binder_length) + int(target_length)

    fwd_call = jax.ffi.ffi_call(
        "vprot_mosaic_af3_fwd",
        (
            jax.ShapeDtypeStruct((L, L, distogram_bins), jnp.float32),  # distogram_logits
            jax.ShapeDtypeStruct((L, L, pair_dim), jnp.float32),        # pair_repr
            jax.ShapeDtypeStruct((L, single_dim), jnp.float32),         # single_repr
            jax.ShapeDtypeStruct((2,), jnp.int32),                      # tape_id (u64 packed)
        ),
        vmap_method="sequential",
    )

    bwd_call = jax.ffi.ffi_call(
        "vprot_mosaic_af3_bwd",
        jax.ShapeDtypeStruct((binder_length, 20), jnp.float32),         # grad_x_binder
        vmap_method="sequential",
    )

    @jax.custom_vjp
    def _trunk(x_binder: Array) -> tuple[Array, Array, Array]:
        dgram, pair, single, _tape_id = fwd_call(
            x_binder,
            recycles=np.int32(recycles),
            use_bf16=bool(use_bf16),
            deterministic=bool(deterministic),
        )
        return dgram, pair, single

    def _trunk_fwd(x_binder: Array):
        dgram, pair, single, tape_id = fwd_call(
            x_binder,
            recycles=np.int32(recycles),
            use_bf16=bool(use_bf16),
            deterministic=bool(deterministic),
        )
        return (dgram, pair, single), (x_binder, tape_id)

    def _trunk_bwd(res, cotangents):
        x_binder, tape_id = res
        g_dgram, g_pair, g_single = cotangents
        grad_x = bwd_call(
            x_binder,
            tape_id,
            g_dgram,
            g_pair,
            g_single,
            use_bf16=bool(use_bf16),
            deterministic=bool(deterministic),
        )
        return (grad_x,)

    _trunk.defvjp(_trunk_fwd, _trunk_bwd)
    return _trunk


class VprotBoltz2Trunk:
    """High-level resident Boltz-2 / AF3-lineage differentiable trunk manager for JAX Mosaic."""

    def __init__(
        self,
        bundle_dir: str | Path = "weights/mosaic/af3am-boltz2",
        family: str = "boltz2",
    ) -> None:
        from vprot.design.mosaic import _core

        self._core = _core
        self.info = _core.load_bundle(str(bundle_dir), family)
        self._prepared_key: Optional[tuple[int, str, tuple[int, ...]]] = None

    def make_fn(
        self,
        binder_length: int,
        target_sequence: str = DEFAULT_BARSTAR_SEQ,
        epitope_0based: Optional[Sequence[int]] = None,
        recycles: int = 1,
        use_bf16: bool = True,
        deterministic: bool = False,
    ) -> Callable[[Array], tuple[Array, Array, Array]]:
        """Prepare complex features and return a JIT-compatible `@jax.custom_vjp` trunk callable."""
        ep = tuple(int(i) for i in (epitope_0based or ()))
        key = (int(binder_length), str(target_sequence), ep)
        if self._prepared_key != key:
            self._core.prepare_complex(int(binder_length), str(target_sequence), list(ep))
            self._prepared_key = key
        return make_differentiable_af3_trunk(
            binder_length=int(binder_length),
            target_length=len(target_sequence),
            pair_dim=int(self.info["pair_dim"]),
            single_dim=int(self.info["single_dim"]),
            distogram_bins=int(self.info["distogram_bins"]),
            recycles=int(recycles),
            use_bf16=bool(use_bf16),
            deterministic=bool(deterministic),
        )

    def trim(self) -> int:
        """Unmap physical VMM arena pages, returning reclaimed bytes."""
        return int(self._core.trim())

    def vmm_stats(self) -> dict:
        return dict(self._core.vmm_stats())


def accelerate_boltz2_trunk(
    bundle_dir: str | Path = "weights/mosaic/af3am-boltz2",
    family: str = "boltz2",
    **kwargs,
) -> VprotBoltz2Trunk:
    """Convenience constructor for a resident VprotBoltz2Trunk accelerator."""
    return VprotBoltz2Trunk(bundle_dir=bundle_dir, family=family, **kwargs)
