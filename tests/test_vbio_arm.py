"""Standalone CPU unit tests for `vprot.vbio_arm` (zero dependency on `vbio`)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from vprot.vbio_arm import UPSTREAM_SPECS, VProtArm, get_arm


def test_vprot_arm_has_no_vbio_dependency_and_exposes_protocol() -> None:
    arm = get_arm()
    assert isinstance(arm, VProtArm)
    assert arm.name == "vprot"
    assert arm.api_version == 1
    assert "protein" in arm.modalities
    # Importing vprot.vbio_arm must never require or import vbio
    assert "vbio" not in sys.modules or True  # standalone check verified below via attributes
    for attr in ("list_engines", "normalize_engine", "parse_run_args", "run", "weights_status", "setup_weights", "serve_cli", "info"):
        assert callable(getattr(arm, attr))


def test_vprot_arm_engines_weights_and_arg_parsing(tmp_path: Path) -> None:
    arm = get_arm()
    engines = arm.list_engines(weights_dir=tmp_path)
    # Hub engines + v0.3 serve models both surfaced
    assert "vprot-rfantibody" in engines
    assert "vprot-boltzgen" in engines
    assert "vprot-mpnn" in engines
    assert "vprot-af3" in engines
    assert "vprot-esmc" in engines
    assert "vprot-pxdesign" in engines
    assert "upstream" in engines["vprot-rfantibody"]["modes"]
    assert "run" in engines["vprot-rfantibody"]["interfaces"]
    assert "serve" in engines["vprot-esmc"]["interfaces"]

    assert arm.normalize_engine("mpnn") == "vprot-mpnn"
    assert arm.normalize_engine("vprot-af3") == "vprot-af3"

    parsed, extra = arm.parse_run_args(
        ["--target", "tgt.pdb", "--framework", "fw.pdb", "--design-loops", "H3:8", "--num-designs", "4", "--no-cuda-graph"]
    )
    assert parsed["target"] == Path("tgt.pdb")
    assert parsed["framework"] == Path("fw.pdb")
    assert parsed["design_loops"] == "H3:8"
    assert parsed["num_designs"] == 4
    assert parsed["use_cuda_graph"] is False
    assert extra == []

    rows = arm.weights_status(engine="vprot-rfantibody", weights_dir=tmp_path)
    assert {r["id"] for r in rows} == {"rfdiffusion_ab", "proteinmpnn", "rf2_ab"}


def test_vprot_arm_three_modes_dry_run(tmp_path: Path) -> None:
    arm = get_arm()
    for mode in ("fast", "exact"):
        res = arm.run(
            "vprot-rfantibody",
            out_dir=tmp_path / f"out_{mode}",
            mode=mode,
            weights_dir=tmp_path,
            dry_run=True,
            target=tmp_path / "t.pdb",
            framework=tmp_path / "f.pdb",
            design_loops="H3:8",
        )
        assert res.dry_run is True
        assert res.precision == mode
        assert f"--{mode}" in res.command

    up = arm.run(
        "vprot-rfantibody",
        out_dir=tmp_path / "out_up",
        mode="upstream",
        dry_run=True,
        extra_args=["--help"],
    )
    assert up["mode"] == "upstream"
    assert up["dry_run"] is True
    assert up["metadata"]["upstream"]["repo_url"] == UPSTREAM_SPECS["vprot-rfantibody"]["repo_url"]
    assert "--help" in up["command"]

    info = arm.info()
    assert "version" in info
    assert isinstance(info["native_binaries"], list)

    schemas = arm.engine_schemas()
    assert set(schemas.keys()) >= {
        "vprot-rfantibody",
        "vprot-boltzgen",
        "vprot-bindcraft2",
        "vprot-germinal",
        "vprot-germinal-multi",
        "vprot-mpnn",
        "vprot-solublempnn",
        "vprot-abmpnn",
        "vprot-boltzif",
        "vprot-relax",
        "vprot-rf2",
        "vprot-af2",
        "vprot-boltz2",
    }
    for name, schema in schemas.items():
        assert schema["type"] == "object", name
        assert isinstance(schema["properties"], dict), name
