"""vProt: High-throughput, memory-efficient GPU inference, serving, and design engine for protein foundation models."""
from __future__ import annotations

__version__ = "0.3.0"

from vprot.client import VProtClient, VProtClientError
from vprot.hub import (
    DesignResult,
    EngineSpec,
    list_engines,
    load_job_config,
    register_engine,
    run,
)
from vprot.serve import (
    LengthBucketedBatcher,
    ModelPool,
    ServeConfig,
    VProtServer,
    VramBudgetError,
)
from vprot.weights import WeightSpec, setup_weights, weights_status

__all__ = [
    "__version__",
    "DesignResult",
    "EngineSpec",
    "LengthBucketedBatcher",
    "ModelPool",
    "ServeConfig",
    "VProtClient",
    "VProtClientError",
    "VProtServer",
    "VramBudgetError",
    "WeightSpec",
    "list_engines",
    "load_job_config",
    "register_engine",
    "run",
    "setup_weights",
    "weights_status",
]
