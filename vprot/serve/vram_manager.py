"""VRAM budget manager and LRU resident model pool for `vprot serve`."""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from vprot.runtime import detect_gpus


class VramBudgetError(RuntimeError):
    """Raised when no idle resident models can be evicted to satisfy a load request."""


class ResidentWorkerProtocol(Protocol):
    """Minimal async interface implemented by every resident GPU model daemon."""

    model_name: str
    is_running: bool
    vram_footprint_mb: float

    async def start(self) -> dict[str, Any]: ...
    async def stop(self) -> None: ...
    async def ping(self) -> dict[str, Any]: ...
    async def trim(self) -> float: ...
    async def call(self, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata for a model managed by `vprot serve`."""

    name: str
    family: str  # "relax" | "inverse-fold" | "fold" | "design" | "embed"
    estimated_vram_mb: float
    description: str
    aliases: tuple[str, ...] = ()
    supports_batch_coalescing: bool = False


DEFAULT_MODEL_SPECS: dict[str, ModelSpec] = {
    "vprot-relax": ModelSpec(
        name="vprot-relax",
        family="relax",
        estimated_vram_mb=320.0,
        description="vProt native Amber99SB GPU relaxation (vprot-relax --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-mpnn": ModelSpec(
        name="vprot-mpnn",
        family="inverse-fold",
        estimated_vram_mb=350.0,
        description="vProt native ProteinMPNN inverse folding (vprot-mpnn serve)",
        aliases=(),
        supports_batch_coalescing=True,
    ),
    "vprot-solublempnn": ModelSpec(
        name="vprot-solublempnn",
        family="inverse-fold",
        estimated_vram_mb=350.0,
        description="vProt native SolubleMPNN inverse folding (vprot-mpnn serve)",
        aliases=(),
        supports_batch_coalescing=True,
    ),
    "vprot-abmpnn": ModelSpec(
        name="vprot-abmpnn",
        family="inverse-fold",
        estimated_vram_mb=350.0,
        description="vProt native AbMPNN single/multi-state antibody inverse folding",
        aliases=(),
        supports_batch_coalescing=True,
    ),
    "vprot-boltzif": ModelSpec(
        name="vprot-boltzif",
        family="inverse-fold",
        estimated_vram_mb=750.0,
        description="vProt native BoltzIF all-atom inverse folding (vprot-boltzif serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-rf2": ModelSpec(
        name="vprot-rf2",
        family="fold",
        estimated_vram_mb=2200.0,
        description="vProt zero-DGL native RF2_Ab antibody structure prediction",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-rfantibody": ModelSpec(
        name="vprot-rfantibody",
        family="design",
        estimated_vram_mb=4600.0,
        description="vProt resident 3-stage RFantibody (RFdiffusion_Ab + ProteinMPNN + RF2_Ab)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-boltzgen": ModelSpec(
        name="vprot-boltzgen",
        family="design",
        estimated_vram_mb=4200.0,
        description="vProt resident BoltzGen-1 all-atom Pairformer + batched EDM + BoltzIF",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-boltz2": ModelSpec(
        name="vprot-boltz2",
        family="fold",
        estimated_vram_mb=3600.0,
        description="vProt resident Boltz-2 structure prediction (cf-af3 --model=boltz2 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-af2": ModelSpec(
        name="vprot-af2",
        family="fold",
        estimated_vram_mb=2600.0,
        description="vProt resident AlphaFold2 structure prediction (cf-af2 --multi --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    # ------------------------------------------------------------------
    # Additional native CUDA colabfold-cuda structure prediction models
    # ------------------------------------------------------------------
    "vprot-af3": ModelSpec(
        name="vprot-af3",
        family="fold",
        estimated_vram_mb=3600.0,
        description="vProt resident AlphaFold 3 structure prediction (cf-af3 --model=af3 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-openfold3": ModelSpec(
        name="vprot-openfold3",
        family="fold",
        estimated_vram_mb=3600.0,
        description="vProt resident OpenFold3 (of3-ob/openbind0) structure prediction (cf-af3 --model=openbind0 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-chai1": ModelSpec(
        name="vprot-chai1",
        family="fold",
        estimated_vram_mb=6800.0,
        description="vProt resident Chai-1 + ESM2-3B structure prediction (cf-af3 --model=chai1 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-protenix2": ModelSpec(
        name="vprot-protenix2",
        family="fold",
        estimated_vram_mb=3400.0,
        description="vProt resident Protenix-2 structure prediction (cf-af3 --model=protenix2 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-rf3": ModelSpec(
        name="vprot-rf3",
        family="fold",
        estimated_vram_mb=3600.0,
        description="vProt resident RoseTTAFold3 structure prediction (cf-af3 --model=rosettafold3 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-openbind0": ModelSpec(
        name="vprot-openbind0",
        family="fold",
        estimated_vram_mb=3600.0,
        description="vProt resident OpenBind-0 structure prediction (cf-af3 --model=openbind0 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-opendde": ModelSpec(
        name="vprot-opendde",
        family="fold",
        estimated_vram_mb=4800.0,
        description="vProt resident OpenDDE structure prediction (cf-af3 --model=opendde --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-opendde2": ModelSpec(
        name="vprot-opendde2",
        family="fold",
        estimated_vram_mb=6200.0,
        description="vProt resident OpenDDE-v2 structure prediction (cf-af3 --model=opendde_v2 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-intellifold2": ModelSpec(
        name="vprot-intellifold2",
        family="fold",
        estimated_vram_mb=5600.0,
        description="vProt resident IntelliFold-2 structure prediction (cf-af3 --model=intellifold2 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-mol1": ModelSpec(
        name="vprot-mol1",
        family="fold",
        estimated_vram_mb=4800.0,
        description="vProt resident Mol-1 structure prediction (cf-af3 --model=mol1 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-helico": ModelSpec(
        name="vprot-helico",
        family="fold",
        estimated_vram_mb=3000.0,
        description="vProt resident Helico contact-conditioned structure prediction (cf-af3 --model=helico --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-esmfold2": ModelSpec(
        name="vprot-esmfold2",
        family="fold",
        estimated_vram_mb=2800.0,
        description="vProt resident ESMFold2 single-sequence structure prediction (cf-ef2 --serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    # ------------------------------------------------------------------
    # Wave 1 native C++/CUDA pLMs, inverse folding, and design/scoring
    # ------------------------------------------------------------------
    "vprot-esmc": ModelSpec(
        name="vprot-esmc",
        family="embed",
        estimated_vram_mb=1400.0,
        description="vProt native CUDA ESM-C protein language model embeddings & scoring (vprot-esmc serve)",
        aliases=(),
        supports_batch_coalescing=True,
    ),
    "vprot-progen2": ModelSpec(
        name="vprot-progen2",
        family="embed",
        estimated_vram_mb=1600.0,
        description="vProt native CUDA ProGen2 causal pLM embeddings, scoring & generation (vprot-progen2 serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-esm-if1": ModelSpec(
        name="vprot-esm-if1",
        family="inverse-fold",
        estimated_vram_mb=1200.0,
        description="vProt native CUDA ESM-IF1 GVP-Transformer inverse folding & scoring (vprot-esm-if1 serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-caliby": ModelSpec(
        name="vprot-caliby",
        family="inverse-fold",
        estimated_vram_mb=1200.0,
        description="vProt native CUDA Caliby single/ensemble inverse folding & scoring (vprot-caliby serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-rfdiff1": ModelSpec(
        name="vprot-rfdiff1",
        family="design",
        estimated_vram_mb=2400.0,
        description="vProt native zero-DGL RFdiffusion v1 monomer/binder/motif generation (vprot-rfdiff1 serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-af2ig": ModelSpec(
        name="vprot-af2ig",
        family="fold",
        estimated_vram_mb=2800.0,
        description="vProt native CUDA AF2 Initial Guess binder-target interface scoring & prediction (vprot-af2ig serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    # ------------------------------------------------------------------
    # Wave 2A native C++/CUDA structure generation & binder design
    # ------------------------------------------------------------------
    "vprot-pxdesign": ModelSpec(
        name="vprot-pxdesign",
        family="design",
        estimated_vram_mb=2200.0,
        description="vProt native CUDA PXDesign zero-trunk all-atom binder diffusion (vprot-pxdesign serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-atlasfold": ModelSpec(
        name="vprot-atlasfold",
        family="fold",
        estimated_vram_mb=7200.0,
        description="vProt native CUDA AtlasFold / AtlasFold-M single-sequence structure prediction (vprot-atlasfold serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-genie3": ModelSpec(
        name="vprot-genie3",
        family="design",
        estimated_vram_mb=1200.0,
        description="vProt native CUDA Genie 3 SE(3) IPA branched-polymer diffusion (vprot-genie3 serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-rfd3": ModelSpec(
        name="vprot-rfd3",
        family="design",
        estimated_vram_mb=2800.0,
        description="vProt native CUDA RFdiffusion3 all-atom EDM diffusion (vprot-rfd3 serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-complexa": ModelSpec(
        name="vprot-complexa",
        family="design",
        estimated_vram_mb=2400.0,
        description="vProt native CUDA Proteina-Complexa product-space flow-matching binder diffusion + AE decoder (vprot-complexa serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    # ------------------------------------------------------------------
    # Wave 2B native C++/CUDA differentiable binder hallucination
    # ------------------------------------------------------------------
    "vprot-ef2inv": ModelSpec(
        name="vprot-ef2inv",
        family="design",
        estimated_vram_mb=12000.0,
        description="vProt native CUDA ESMFold2 differentiable binder hallucination (vprot-ef2inv serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
    "vprot-mosaic": ModelSpec(
        name="vprot-mosaic",
        family="design",
        estimated_vram_mb=5200.0,
        description="vProt native CUDA Mosaic differentiable multi-backend binder design (vprot-mosaic serve)",
        aliases=(),
        supports_batch_coalescing=False,
    ),
}


def resolve_model_name(name: str) -> str:
    """Resolve canonical model name or alias."""
    key = name.strip().lower()
    if key in DEFAULT_MODEL_SPECS:
        return key
    for canonical, spec in DEFAULT_MODEL_SPECS.items():
        if key in spec.aliases:
            return canonical
    raise KeyError(f"Unknown model {name!r}. Available: {', '.join(sorted(DEFAULT_MODEL_SPECS))}")


@dataclass
class ModelSlot:
    """Runtime state for a single resident model slot."""

    spec: ModelSpec
    worker: ResidentWorkerProtocol | None = None
    loaded: bool = False
    loading: bool = False
    load_event: asyncio.Event | None = None
    reserved_vram_mb: float = 0.0
    generation: int = 0
    in_flight: int = 0
    last_used: float = 0.0
    loaded_at: float = 0.0
    request_count: int = 0
    measured_vram_mb: float = 0.0
    last_ready_info: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_vram_mb(self) -> float:
        if self.loaded:
            return self.measured_vram_mb if self.measured_vram_mb > 0 else self.spec.estimated_vram_mb
        if self.loading:
            return self.reserved_vram_mb
        return 0.0


class ModelPool:
    """Manages resident GPU model daemons with VRAM budgeting, VMM trimming, and LRU eviction.

    Lock discipline: `self._lock` ONLY guards in-memory slot metadata and is NEVER held across
    slow async subprocess calls (`worker.start()`, `worker.stop()`, `worker.trim()`). This avoids
    stalling concurrent `release()` calls or causing spurious `VramBudgetError` under load.
    """

    def __init__(
        self,
        worker_factory: Callable[[str], ResidentWorkerProtocol],
        *,
        gpu_memory_utilization: float = 0.85,
        total_vram_mb: float | None = None,
        vram_budget_mb: float | None = None,
        specs: dict[str, ModelSpec] | None = None,
    ) -> None:
        if not math.isfinite(gpu_memory_utilization) or not (0.05 <= gpu_memory_utilization <= 0.99):
            raise ValueError(f"gpu_memory_utilization must be in [0.05, 0.99], got {gpu_memory_utilization}")
        self._worker_factory = worker_factory
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self._specs = dict(specs or DEFAULT_MODEL_SPECS)
        self._slots: dict[str, ModelSlot] = {k: ModelSlot(spec=v) for k, v in self._specs.items()}

        if total_vram_mb is None:
            gpus = detect_gpus()
            total_vram_mb = float(gpus[0].memory_mib) if gpus else 24576.0
        if not math.isfinite(total_vram_mb) or total_vram_mb <= 0:
            raise ValueError(f"total_vram_mb must be positive and finite, got {total_vram_mb}")
        self.total_vram_mb = float(total_vram_mb)
        if vram_budget_mb is not None:
            if not math.isfinite(vram_budget_mb) or vram_budget_mb <= 0:
                raise ValueError(f"vram_budget_mb must be positive and finite, got {vram_budget_mb}")
            self.vram_budget_mb = float(vram_budget_mb)
        else:
            self.vram_budget_mb = self.total_vram_mb * self.gpu_memory_utilization

        self._lock = asyncio.Lock()
        self.evictions: int = 0
        self.load_events: int = 0
        self.vmm_trims: int = 0
        self.vmm_reclaimed_mb: float = 0.0

    def list_specs(self) -> dict[str, ModelSpec]:
        return dict(self._specs)

    def allocated_vram_mb(self) -> float:
        return sum(slot.effective_vram_mb for slot in self._slots.values() if slot.loaded or slot.loading)

    def status_snapshot(self) -> dict[str, Any]:
        models_out: list[dict[str, Any]] = []
        for name, slot in self._slots.items():
            models_out.append(
                {
                    "id": name,
                    "object": "model",
                    "family": slot.spec.family,
                    "aliases": list(slot.spec.aliases),
                    "description": slot.spec.description,
                    "state": "loaded" if slot.loaded else ("loading" if slot.loading else "unloaded"),
                    "in_flight": slot.in_flight,
                    "request_count": slot.request_count,
                    "estimated_vram_mb": round(slot.spec.estimated_vram_mb, 1),
                    "effective_vram_mb": round(slot.effective_vram_mb, 1),
                    "last_used": slot.last_used,
                    "loaded_at": slot.loaded_at,
                    "vmm_active": bool(slot.last_ready_info.get("vmm_active", False)),
                }
            )
        return {
            "total_vram_mb": round(self.total_vram_mb, 1),
            "vram_budget_mb": round(self.vram_budget_mb, 1),
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "allocated_vram_mb": round(self.allocated_vram_mb(), 1),
            "available_budget_mb": round(max(0.0, self.vram_budget_mb - self.allocated_vram_mb()), 1),
            "loaded_models": [n for n, s in self._slots.items() if s.loaded],
            "evictions": self.evictions,
            "load_events": self.load_events,
            "vmm_trims": self.vmm_trims,
            "vmm_reclaimed_mb": round(self.vmm_reclaimed_mb, 2),
            "models": models_out,
        }

    async def trim_idle_vmm(self, *, exclude: str | None = None) -> float:
        """Ask all loaded idle resident daemons to trim VMM physical scratch pages (outside `_lock`)."""
        targets: list[tuple[str, int, ResidentWorkerProtocol]] = []
        async with self._lock:
            for name, slot in self._slots.items():
                if name == exclude:
                    continue
                if slot.loaded and slot.in_flight == 0 and slot.worker is not None:
                    # Pin with in_flight while trimming so it cannot be evicted concurrently
                    slot.in_flight += 1
                    targets.append((name, slot.generation, slot.worker))

        reclaimed_total = 0.0
        for name, gen, worker in targets:
            reclaimed = 0.0
            try:
                reclaimed = float(await worker.trim())
            except Exception:
                reclaimed = 0.0
            async with self._lock:
                slot = self._slots[name]
                if slot.generation == gen:
                    slot.in_flight = max(0, slot.in_flight - 1)
                    if reclaimed > 0 and slot.loaded:
                        reclaimed_total += reclaimed
                        self.vmm_reclaimed_mb += reclaimed
                        self.vmm_trims += 1
                        if slot.measured_vram_mb > reclaimed:
                            slot.measured_vram_mb = max(
                                slot.spec.estimated_vram_mb * 0.5,
                                slot.measured_vram_mb - reclaimed,
                            )
        return reclaimed_total

    async def _ensure_headroom(self, needed_mb: float, exclude: str) -> None:
        """Ensure `needed_mb` fits in `vram_budget_mb` without holding `self._lock` during I/O."""
        if needed_mb > self.vram_budget_mb:
            raise VramBudgetError(
                f"Model {exclude!r} requires ~{needed_mb:.0f} MiB, exceeding total VRAM budget "
                f"({self.vram_budget_mb:.0f} MiB). Increase --gpu-memory-utilization or free VRAM."
            )

        async with self._lock:
            if self.allocated_vram_mb() + needed_mb <= self.vram_budget_mb:
                return

        # Pass 1: reclaim VMM physical scratch pages from idle daemons (outside lock!)
        await self.trim_idle_vmm(exclude=exclude)

        # Pass 2: LRU eviction of idle loaded daemons (detach under lock, stop outside lock)
        while True:
            victim_worker: ResidentWorkerProtocol | None = None
            async with self._lock:
                if self.allocated_vram_mb() + needed_mb <= self.vram_budget_mb:
                    return
                victims = [
                    slot
                    for name, slot in self._slots.items()
                    if name != exclude and slot.loaded and not slot.loading and slot.in_flight == 0
                ]
                if not victims:
                    busy = [
                        n
                        for n, s in self._slots.items()
                        if n != exclude and (s.loading or (s.loaded and s.in_flight > 0))
                    ]
                    raise VramBudgetError(
                        f"Insufficient VRAM budget ({self.allocated_vram_mb():.0f}/{self.vram_budget_mb:.0f} MiB) "
                        f"to load {exclude!r} (+{needed_mb:.0f} MiB); active models: {busy}"
                    )
                victims.sort(key=lambda s: s.last_used)
                victim = victims[0]
                victim_worker = victim.worker
                victim.loaded = False
                victim.worker = None
                victim.measured_vram_mb = 0.0
                victim.last_ready_info = {}
                victim.generation += 1
                self.evictions += 1

            if victim_worker is not None:
                try:
                    await victim_worker.stop()
                except Exception:
                    pass

    async def _ensure_loaded(
        self,
        canonical: str,
        *,
        pin_in_flight: bool,
    ) -> tuple[ResidentWorkerProtocol, int, bool, dict[str, Any]]:
        """Load `canonical` if not resident (lock-free during start/trim/evict) and optionally pin `in_flight`."""
        while True:
            wait_ev: asyncio.Event | None = None
            need_mb = 0.0
            async with self._lock:
                slot = self._slots[canonical]
                if slot.loaded and slot.worker is not None and slot.worker.is_running:
                    slot.last_used = time.monotonic()
                    if pin_in_flight:
                        slot.in_flight += 1
                    return slot.worker, slot.generation, True, dict(slot.last_ready_info)

                if slot.loading and slot.load_event is not None:
                    wait_ev = slot.load_event
                else:
                    # Clean up crashed worker if any
                    if slot.worker is not None and not slot.worker.is_running:
                        slot.loaded = False
                        slot.worker = None
                        slot.measured_vram_mb = 0.0
                        slot.generation += 1
                    need_mb = slot.spec.estimated_vram_mb
                    slot.loading = True
                    slot.reserved_vram_mb = 0.0
                    slot.load_event = asyncio.Event()

            if wait_ev is not None:
                await wait_ev.wait()
                continue

            # We own the loading transition for `canonical`
            worker: ResidentWorkerProtocol | None = None
            try:
                await self._ensure_headroom(need_mb, exclude=canonical)
                async with self._lock:
                    slot = self._slots[canonical]
                    if self.allocated_vram_mb() + need_mb > self.vram_budget_mb:
                        # Another concurrent load claimed headroom; retry cleanly
                        slot.loading = False
                        slot.reserved_vram_mb = 0.0
                        ev = slot.load_event
                        slot.load_event = None
                        if ev is not None:
                            ev.set()
                        continue
                    slot.reserved_vram_mb = need_mb

                worker = self._worker_factory(canonical)
                ready_info = await worker.start()

                async with self._lock:
                    slot = self._slots[canonical]
                    slot.worker = worker
                    slot.loaded = True
                    slot.loading = False
                    slot.reserved_vram_mb = 0.0
                    slot.generation += 1
                    gen = slot.generation
                    now = time.monotonic()
                    slot.loaded_at = now
                    slot.last_used = now
                    slot.last_ready_info = dict(ready_info or {})
                    reported = float(getattr(worker, "vram_footprint_mb", 0.0) or 0.0)
                    slot.measured_vram_mb = reported if reported > 0 else slot.spec.estimated_vram_mb
                    if pin_in_flight:
                        slot.in_flight += 1
                    self.load_events += 1
                    ev = slot.load_event
                    slot.load_event = None
                    if ev is not None:
                        ev.set()
                    return worker, gen, False, dict(slot.last_ready_info)
            except BaseException:
                if worker is not None:
                    try:
                        await worker.stop()
                    except Exception:
                        pass
                async with self._lock:
                    slot = self._slots[canonical]
                    slot.loading = False
                    slot.loaded = False
                    slot.reserved_vram_mb = 0.0
                    slot.worker = None
                    ev = slot.load_event
                    slot.load_event = None
                    if ev is not None:
                        ev.set()
                raise

    async def load(self, model_name: str) -> dict[str, Any]:
        """Explicitly load a resident model (with VMM trim & LRU eviction if needed)."""
        canonical = resolve_model_name(model_name)
        _, _, already, ready_info = await self._ensure_loaded(canonical, pin_in_flight=False)
        slot = self._slots[canonical]
        out: dict[str, Any] = {
            "model": canonical,
            "state": "loaded",
            "already_loaded": already,
            "effective_vram_mb": round(slot.effective_vram_mb, 1),
        }
        if not already:
            out["ready"] = ready_info
        return out

    async def unload(self, model_name: str, *, force: bool = False) -> dict[str, Any]:
        """Unload a resident model and release its GPU memory."""
        canonical = resolve_model_name(model_name)
        worker_to_stop: ResidentWorkerProtocol | None = None
        async with self._lock:
            slot = self._slots[canonical]
            if not slot.loaded:
                return {"model": canonical, "state": "unloaded", "was_loaded": False}
            if slot.in_flight > 0 and not force:
                raise RuntimeError(f"Cannot unload {canonical!r}: {slot.in_flight} request(s) currently in flight")
            worker_to_stop = slot.worker
            slot.loaded = False
            slot.worker = None
            slot.in_flight = 0
            slot.measured_vram_mb = 0.0
            slot.last_ready_info = {}
            slot.generation += 1

        if worker_to_stop is not None:
            await worker_to_stop.stop()
        return {"model": canonical, "state": "unloaded", "was_loaded": True}

    async def acquire(self, model_name: str) -> tuple[str, ResidentWorkerProtocol, int]:
        """Acquire a loaded resident worker, returning `(canonical_name, worker, generation)`."""
        canonical = resolve_model_name(model_name)
        worker, gen, _, _ = await self._ensure_loaded(canonical, pin_in_flight=True)
        return canonical, worker, gen

    async def release(
        self,
        canonical_name: str,
        generation: int | None = None,
        *,
        count_request: bool = True,
    ) -> None:
        """Decrement in-flight refcount (guarded by slot generation) and refresh LRU timestamp."""
        async with self._lock:
            slot = self._slots[canonical_name]
            if generation is None or slot.generation == generation:
                slot.in_flight = max(0, slot.in_flight - 1)
                slot.last_used = time.monotonic()
            if count_request:
                slot.request_count += 1

    async def shutdown_all(self) -> None:
        """Gracefully stop every loaded resident daemon."""
        workers: list[ResidentWorkerProtocol] = []
        async with self._lock:
            for slot in self._slots.values():
                if slot.worker is not None:
                    workers.append(slot.worker)
                slot.loaded = False
                slot.loading = False
                slot.reserved_vram_mb = 0.0
                slot.worker = None
                slot.in_flight = 0
                slot.measured_vram_mb = 0.0
                slot.generation += 1
                if slot.load_event is not None:
                    slot.load_event.set()
                    slot.load_event = None
        for w in workers:
            try:
                await w.stop()
            except Exception:
                pass
