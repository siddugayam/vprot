"""CPU smoke & unit tests for cuDesign package, CLI, and CUDW weight packing."""
from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

import vprot
from vprot.cli import main
from vprot.design.rfantibody.runner import list_available_binaries


def test_version_and_cli_info(capsys) -> None:
    assert vprot.__version__
    rc = main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "vProt" in out
    assert "vprot-rfantibody" in out
    assert "vprot-boltzgen" in out
    assert "vprot-bindcraft2" in out
    assert "vprot-germinal" in out
    assert "vprot-germinal-multi" in out


def test_native_binary_discovery() -> None:
    bins = list_available_binaries()
    assert set(bins.keys()) >= {
        "vprot-mpnn",
        "vprot-rfdiff",
        "vprot-rf2",
        "vprot-rfab",
        "vprot-test-se3",
        "vprot-boltzif",
        "vprot-boltzgen",
    }


def test_cudw_packer_roundtrip(tmp_path: Path) -> None:
    from vprot.design.mpnn.pack_weights import write_cudw

    w0 = np.arange(12, dtype=np.float32).reshape(3, 4)
    b0 = np.array([0.5, -1.0, 2.25], dtype=np.float32)
    out_path = tmp_path / "test.cudw"
    write_cudw({"layer0.weight": w0, "layer0.bias": b0}, out_path)

    raw = out_path.read_bytes()
    assert raw[:4] == b"CUDW"
    version, num_tensors, _ = struct.unpack_from("<III", raw, 4)
    assert version == 1
    assert num_tensors == 2
    # Parse table (sorted keys: layer0.bias, layer0.weight)
    pos = 16
    meta = {}
    for _ in range(num_tensors):
        nlen, = struct.unpack_from("<I", raw, pos); pos += 4
        name = raw[pos:pos + nlen].decode("utf-8"); pos += nlen
        ndim, = struct.unpack_from("<I", raw, pos); pos += 4
        shape = struct.unpack_from(f"<{ndim}q", raw, pos); pos += 8 * ndim
        dtype, off, nbytes = struct.unpack_from("<IQQ", raw, pos); pos += 20
        meta[name] = (shape, dtype, off, nbytes)
    data_offset, = struct.unpack_from("<Q", raw, pos)
    assert data_offset % 256 == 0
    b_read = np.frombuffer(raw, dtype=np.float32, count=3, offset=data_offset + meta["layer0.bias"][2])
    w_read = np.frombuffer(raw, dtype=np.float32, count=12, offset=data_offset + meta["layer0.weight"][2])
    np.testing.assert_allclose(b_read, b0)
    np.testing.assert_allclose(w_read.reshape(3, 4), w0)


def test_cli_passthrough_preserves_help_flag(monkeypatch) -> None:
    seen = []

    def fake_run(name: str, args: list[str], check: bool = False) -> int:
        seen.append((name, args))
        return 0

    monkeypatch.setattr("vprot.cli.run_native_binary", fake_run)
    cf_seen = []

    def fake_cf(args: list[str], check: bool = False) -> int:
        cf_seen.append(args)
        return 0

    monkeypatch.setattr("vprot.cli.run_cf_af3", fake_cf)
    assert main(["mpnn", "--help"]) == 0
    assert main(["rfantibody", "run", "--help"]) == 0
    assert main(["rfantibody", "rfdiff", "bench", "--cuda-graph"]) == 0
    assert main(["rfantibody", "rf2", "verify", "--L", "364"]) == 0
    assert main(["boltzif", "--help"]) == 0
    assert main(["boltzgen", "design", "bench", "--cuda-graph"]) == 0
    assert main(["boltzgen", "ifold", "bench", "--batch", "64"]) == 0
    assert main(["boltzgen", "refold", "--job=test.json", "--out=out.cif"]) == 0
    assert seen == [
        ("vprot-mpnn", ["--help"]),
        ("vprot-rfab", ["--help"]),
        ("vprot-rfdiff", ["bench", "--cuda-graph"]),
        ("vprot-rf2", ["verify", "--L", "364"]),
        ("vprot-boltzif", ["--help"]),
        ("vprot-boltzgen", ["bench", "--cuda-graph"]),
        ("vprot-boltzif", ["bench", "--batch", "64"]),
    ]
    assert cf_seen == [["--model=boltz2", "--job=test.json", "--out=out.cif"]]


def test_boltz2_refold_job_spec_and_discovery() -> None:
    from vprot.design.boltzgen import build_af3_job_spec, list_boltzgen_binaries

    bins = list_boltzgen_binaries()
    assert set(bins.keys()) >= {"vprot-boltzif", "vprot-boltzgen", "vprot-mpnn", "cf-af3", "af3-featurise"}
    spec = build_af3_job_spec(
        name="binder_001",
        chains=[
            {"id": "A", "kind": "protein", "sequence": "MKTAYIAKQRQISFVK"},
            {"id": "B", "kind": "ligand", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        ],
        seeds=[42],
    )
    assert spec["name"] == "binder_001"
    assert spec["dialect"] == "alphafold3"
    assert spec["modelSeeds"] == [42]
    assert spec["sequences"][0]["protein"]["sequence"] == "MKTAYIAKQRQISFVK"
    assert spec["sequences"][1]["ligand"]["smiles"] == "CC(=O)Oc1ccccc1C(=O)O"


def test_refold_bridge_protocol_and_validation(tmp_path: Path, monkeypatch) -> None:
    from vprot.design.boltzgen import Boltz2RefoldServer, build_af3_job_spec, refold_oneshot
    from vprot.design.boltzgen.refold_bridge import _load_summary_confidences

    with pytest.raises(ValueError):
        build_af3_job_spec("../escape", [{"id": "A", "kind": "protein", "sequence": "ACDE"}])

    # Ensure `_load_summary_confidences` does NOT falsely load raw `_confidences.json`
    out_cif = tmp_path / "fold.cif"
    (tmp_path / "fold_confidences.json").write_text(json.dumps({"atom_plddts": [90.0]}))
    assert _load_summary_confidences(out_cif) == {}
    (tmp_path / "fold_summary_confidences.json").write_text(json.dumps({"iptm": 0.85, "ptm": 0.91}))
    assert _load_summary_confidences(out_cif)["iptm"] == 0.85

    # Verify oneshot uses `--weights-dir=` (not `--weights=`)
    captured: list[list[str]] = []

    class _FakeProc:
        returncode = 0

    def fake_run(cmd, check=False, **kw):
        captured.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr("vprot.design.boltzgen.refold_bridge.find_colabfold_cuda_binary", lambda n: Path(f"/fake/{n}"))
    monkeypatch.setattr("vprot.design.boltzgen.refold_bridge.subprocess.run", fake_run)
    spec = build_af3_job_spec("binder_1", [{"id": "A", "kind": "protein", "sequence": "ACDE"}])
    refold_oneshot(spec, out_cif, weights_dir="/fake/weights", exact_fp32=True)
    assert any(a == "--weights-dir=/fake/weights" for a in captured[0])
    assert not any(a.startswith("--weights=") for a in captured[0])
    assert "--model=boltz2" in captured[0]

    # Verify Boltz2RefoldServer launches without leading "-" and uses `--weights-dir=`
    srv_cmds: list[list[str]] = []

    class _FakeStdout:
        def fileno(self):
            return 0
        def readline(self):
            return "af3: serving /tmp/s\n"
        def read(self):
            return ""
        def close(self):
            pass

    class _FakePopen:
        def __init__(self, cmd, **kw):
            srv_cmds.append(list(cmd))
            self.stdout = _FakeStdout()
            self.returncode = 0
        def poll(self):
            return None
        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("vprot.design.boltzgen.refold_bridge.subprocess.Popen", _FakePopen)
    monkeypatch.setattr("vprot.design.boltzgen.refold_bridge.select.select", lambda r, w, x, t: (r, [], []))
    srv = Boltz2RefoldServer(tmp_path / "serve", weights_dir="/fake/w")
    srv.start()
    try:
        assert srv_cmds[0][1] == "--model=boltz2"
        assert "-" not in srv_cmds[0]
        assert "--weights-dir=/fake/w" in srv_cmds[0]
    finally:
        srv.stop()


def test_native_abpose_featurize_vhh_and_fab(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    rfab_bin = root / "build" / "vprot-rfab"
    ex_dir = root / "third_party" / "RFantibody" / "scripts" / "examples" / "example_inputs"
    target = ex_dir / "rsv_site3.pdb"
    vhh_fw = ex_dir / "h-NbBCII10.pdb"
    fab_fw = ex_dir / "hu-4D5-8_Fv.pdb"
    if not (rfab_bin.exists() and target.exists() and vhh_fw.exists() and fab_fw.exists()):
        pytest.skip("vprot-rfab binary or RFantibody example inputs not present")

    # 1) VHH (shrink H1=7, keep H2=6, expand H3=13 -> L=372, binderlen=121, zero interchain_mask)
    vhh_out = tmp_path / "vhh"
    res = subprocess.run(
        [
            str(rfab_bin), "featurize-verify",
            "--target", str(target),
            "--framework", str(vhh_fw),
            "--design-loops", "L1:8-13,L2:7,L3:9-11,H1:7,H2:6,H3:13",
            "--hotspots", "T305,T456",
            "--forced-lengths", "H1:7,H2:6,H3:13",
            "--T", "50", "--seed", "0",
            "--out-dir", str(vhh_out),
        ],
        capture_output=True, text=True,
    )
    if res.returncode == 127:
        pytest.skip("CUDA runtime shared library unavailable in current environment")
    assert res.returncode == 0, res.stderr
    meta = json.loads((vhh_out / "cu_meta.json").read_text())
    assert meta["L"] == 372 and meta["binderlen"] == 121
    assert len(meta["cdr_dict"]["H1"]) == 7 and len(meta["cdr_dict"]["H2"]) == 6 and len(meta["cdr_dict"]["H3"]) == 13
    assert all(len(meta["cdr_dict"][lp]) == 0 for lp in ("L1", "L2", "L3"))
    ic = np.fromfile(vhh_out / "cu_interchain_mask.u8", dtype=np.uint8)
    hs = np.fromfile(vhh_out / "cu_hotspots.f32", dtype=np.float32)
    alpha_t = np.fromfile(vhh_out / "cu_alpha_t_init.f32", dtype=np.float32)
    assert int(ic.sum()) == 0
    assert int(hs.sum()) == 2
    assert np.isfinite(alpha_t).all()

    # 2) Fab H+L (6 CDR loops + non-zero H/L interchain_mask)
    fab_out = tmp_path / "fab"
    res2 = subprocess.run(
        [
            str(rfab_bin), "featurize-verify",
            "--target", str(target),
            "--framework", str(fab_fw),
            "--design-loops", "L1:13,L2:7,L3:10,H1:7,H2:6,H3:9",
            "--hotspots", "T305,T456",
            "--forced-lengths", "L1:13,L2:7,L3:10,H1:7,H2:6,H3:9",
            "--T", "50", "--seed", "0",
            "--out-dir", str(fab_out),
        ],
        check=True, capture_output=True, text=True,
    )
    assert res2.returncode == 0
    meta2 = json.loads((fab_out / "cu_meta.json").read_text())
    assert meta2["L"] == 479 and meta2["binderlen"] == 228
    ic2 = np.fromfile(fab_out / "cu_interchain_mask.u8", dtype=np.uint8).reshape(479, 479)
    assert int(ic2.sum()) > 0 and int(ic2[228:, :].sum()) == 0 and int(ic2[:, 228:].sum()) == 0


def test_bindcraft2_cli_passthrough(capsys) -> None:
    try:
        import vprot.design.bindcraft2 as bc2_cuda  # noqa: F401
    except ImportError:
        pytest.skip("bc2_cuda not installed in this environment")
    assert main(["bindcraft2", "--version"]) == 0
    out = capsys.readouterr().out
    assert "bc2-cuda" in out


def test_bindcraft2_namespace_and_manifest_resolution(tmp_path: Path, monkeypatch) -> None:
    import importlib.util

    # Top-level benchmarks/ must not be shadowed by bindcraft2/benchmarks/.
    spec = importlib.util.find_spec("benchmarks.bench_mpnn")
    assert spec is not None and spec.origin is not None
    assert "bindcraft2" not in Path(spec.origin).parts

    # Migrated oracle fixture manifests with legacy absolute paths resolve to cuDesign's submodule.
    # Needs the BindCraft2 submodule checkout (`git clone --recursive`); the rest of the test does not.
    from tests.bindcraft2.test_grad_parity import _resolve_manifest_settings

    repo_root = Path(__file__).resolve().parents[1]
    if (repo_root / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json").is_file():
        legacy = "/nonexistent/legacy/bindcraft2-cuda/third_party/BindCraft2/examples/pdl1_denovo.json"
        resolved = _resolve_manifest_settings(legacy)
        assert resolved.is_file()
        assert resolved.name == "pdl1_denovo.json"
        assert str(resolved).startswith(str(repo_root))

    # CUDESIGN_COLABFOLD_CUDA_DIR fallback discovers cf-af2 even for non-editable installs.
    try:
        from vprot.design.bindcraft2.cf_af2_predictor import find_cf_af2_binary
    except ImportError:
        pytest.skip("bc2_cuda not installed in this environment")
    fake_cf = tmp_path / "cf-af2"
    fake_cf.write_text("#!/bin/sh\nexit 0\n")
    fake_cf.chmod(0o755)
    monkeypatch.delenv("BC2_CF_AF2_BIN", raising=False)
    monkeypatch.setenv("CUDESIGN_COLABFOLD_CUDA_DIR", str(tmp_path))
    assert find_cf_af2_binary() == fake_cf


def test_boltzgen_pipeline_chain_mapping_and_cli_help(capsys, tmp_path: Path, monkeypatch) -> None:
    from vprot.design.boltzgen import pipeline as bg_pipe
    from vprot.design.boltzgen.refold_bridge import RefoldResult

    chains = bg_pipe.build_refold_chains_from_record(
        {"1": "ACDEF", "0": "GHIKL", "2": "ACGU"},
        {"1": "protein", "0": "protein", "2": "rna"},
    )
    assert chains == [
        {"kind": "protein", "id": "A", "sequence": "GHIKL"},
        {"kind": "protein", "id": "B", "sequence": "ACDEF"},
        {"kind": "rna", "id": "C", "sequence": "ACGU"},
    ]

    with pytest.raises(SystemExit) as exc:
        main(["boltzgen", "run-all", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--batch-size" in out and "--seqs-per-design" in out and "--refold" in out

    # Validate upfront argument checks and mocked Boltz2RefoldServer refold + ranking integration
    fixture = tmp_path / "fix"
    fixture.mkdir()
    (fixture / "meta.json").write_text(json.dumps({"M": 64, "N": 8, "S_msa": 2}))
    out_dir = tmp_path / "run_out"

    with pytest.raises(ValueError, match="not both"):
        bg_pipe.run_boltzgen_pipeline(
            weights=tmp_path / "bg.cudw",
            if_weights=tmp_path / "if.cudw",
            out_dir=out_dir,
            fixture_dir=fixture,
            yaml_path=tmp_path / "x.yaml",
        )
    with pytest.raises(ValueError, match="multiple of 32"):
        bg_pipe.run_boltzgen_pipeline(
            weights=tmp_path / "bg.cudw",
            if_weights=tmp_path / "if.cudw",
            out_dir=out_dir,
            fixture_dir=fixture,
            M=50,
            N=8,
        )

    captured_cmd: list[str] = []

    def fake_run(cmd, check=False, **kw):
        captured_cmd[:] = cmd
        (out_dir / "designs.json").write_text(
            json.dumps(
                {
                    "mode": "fp32-exact",
                    "timing_ms": {"load": 1.0, "trunk_cond": 2.0, "edm": 3.0, "boltzif": 4.0, "total": 10.0},
                    "gpu_used_mib": 100.0,
                    "designs": [
                        {
                            "design_idx": 0,
                            "coords_file": "design_0000_coords.f32",
                            "sequences": [
                                {"seq_idx": 0, "chains": {"0": "ACDE", "1": "FGHI"}, "chain_kinds": {"0": "protein", "1": "protein"}},
                                {"seq_idx": 1, "chains": {"0": "ACDF", "1": "FGHI"}, "chain_kinds": {"0": "protein", "1": "protein"}},
                            ],
                        }
                    ],
                }
            )
        )
        return subprocess.CompletedProcess(cmd, 0)

    seen_exact_fp32: list[bool] = []

    class FakeServer:
        def __init__(self, serve_dir, *, weights_dir=None, exact_fp32=False, **kwargs):
            self.serve_dir = Path(serve_dir)
            self.weights_dir = weights_dir
            self.exact_fp32 = exact_fp32
            seen_exact_fp32.append(bool(exact_fp32))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def refold_job_spec(self, job_spec, out_path, *, work_dir=None, **kwargs):
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("data_mock\n")
            score = 0.85 if job_spec["name"].endswith("s01") else 0.62
            return RefoldResult(
                design_id=job_spec["name"],
                exit_code=0,
                output_path=p,
                confidences={"ranking_score": score, "iptm": score - 0.05, "ptm": score + 0.02},
            )

    monkeypatch.setattr(bg_pipe, "find_native_binary", lambda _n: tmp_path / "vprot-boltzgen")
    monkeypatch.setattr(bg_pipe.subprocess, "run", fake_run)
    monkeypatch.setattr(bg_pipe, "Boltz2RefoldServer", FakeServer)

    manifest = bg_pipe.run_boltzgen_pipeline(
        weights=tmp_path / "bg.cudw",
        if_weights=tmp_path / "if.cudw",
        out_dir=out_dir,
        fixture_dir=fixture,
        S_msa=5,
        steps=10,
        num_designs=1,
        batch_size=1,
        seqs_per_design=2,
        refold=True,
        boltz2_weights=tmp_path / "b2_weights",
        refold_seeds=[7],
    )
    # Explicit S_msa=5 must NOT be overwritten by meta.json's S_msa=2
    assert captured_cmd[captured_cmd.index("--S") + 1] == "5"
    # Default precision mode must be --fast (and refold exact_fp32=False)
    assert "--fast" in captured_cmd
    assert "--exact" not in captured_cmd
    assert seen_exact_fp32 == [False]
    assert len(manifest["candidates"]) == 2
    assert manifest["candidates"][0]["design_id"] == "d0000_s01"
    assert manifest["candidates"][0]["refold"]["ranking_score"] == 0.85
    assert (out_dir / "ranked_designs.json").is_file()

    # Opt-in --exact via CLI must forward --exact to native binary & exact_fp32=True to refold
    rc = bg_pipe.main([
        "--weights", str(tmp_path / "bg.cudw"),
        "--if-weights", str(tmp_path / "if.cudw"),
        "--out-dir", str(out_dir),
        "--fixture", str(fixture),
        "--steps", "10", "--num-designs", "1", "--batch-size", "1", "--seqs-per-design", "2",
        "--exact", "--refold", "--boltz2-weights", str(tmp_path / "b2_weights"),
    ])
    assert rc == 0
    assert "--exact" in captured_cmd
    assert "--fast" not in captured_cmd
    assert seen_exact_fp32[-1] is True


def test_no_hardcoded_local_or_cluster_paths() -> None:
    """Prevent agent-copied local home dirs, cluster scratch paths, or Slurm node names from leaking into tracked files."""
    import re
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    # Assemble tokens dynamically so this test file does not match itself.
    forbidden = re.compile(
        "|".join(
            [
                "/" + "Users" + "/[A-Za-z0-9._-]+/",
                "/" + "vast" + "/[A-Za-z0-9._-]+/",
                "/" + "ihome" + "/",
                r"\b" + "gpu" + r"-n[0-9]+\b",
                r"\b" + "mems" + r"-n0\b",
                r"\b" + "crc" + r"\.pitt\.edu\b",
                r"\bIMMDSLBMBP",
            ]
        )
    )

    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "ls-files"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        rel_paths = [p for p in out.splitlines() if p]
    except Exception:
        rel_paths = [
            str(p.relative_to(repo_root))
            for top in ("vprot", "csrc", "docs", "tests", "benchmarks")
            if (repo_root / top).is_dir()
            for p in (repo_root / top).rglob("*")
            if p.is_file()
        ]

    hits: list[str] = []
    text_exts = {".py", ".md", ".sh", ".yml", ".yaml", ".toml", ".txt", ".cuh", ".cu", ".hpp", ".cpp", ".mm", ".metal", ".h", ".json"}
    for rel in rel_paths:
        if rel.startswith("third_party/"):
            continue
        p = repo_root / rel
        if not p.is_file():
            continue
        if p.suffix.lower() not in text_exts and p.name not in ("CMakeLists.txt", "NOTICE", "LICENSE"):
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            m = forbidden.search(line)
            if m:
                hits.append(f"{rel}:{lineno}: matched {m.group(0)!r}")
                if len(hits) >= 10:
                    break
        if len(hits) >= 10:
            break

    assert not hits, "Hardcoded local/cluster paths or hostnames found in tracked files:\n" + "\n".join(hits)


def test_discover_nvidia_lib_dirs_includes_curand_and_nvjitlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    from vprot.runtime import discover_nvidia_lib_dirs

    expected_pkgs = (
        "nvidia.cublas",
        "nvidia.cuda_runtime",
        "nvidia.cudnn",
        "nvidia.curand",
        "nvidia.cusolver",
        "nvidia.cusparse",
        "nvidia.nvjitlink",
    )
    pkg_dirs: dict[str, Path] = {}
    for pkg in expected_pkgs:
        p = tmp_path / pkg.replace(".", "_")
        (p / "lib").mkdir(parents=True)
        pkg_dirs[pkg] = p

    def fake_find_spec(name: str):
        if name not in pkg_dirs:
            return None
        return types.SimpleNamespace(submodule_search_locations=[str(pkg_dirs[name])])

    monkeypatch.setattr("importlib.util.find_spec", fake_find_spec)
    found = discover_nvidia_lib_dirs()
    assert found == [str(pkg_dirs[pkg] / "lib") for pkg in expected_pkgs]


def test_build_ext_linux_cuda_wires_v03_targets() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "vprot" / "_build" / "build_ext.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    txt = script.read_text(encoding="utf-8")
    # Linux CUDA section follows the `third_party/colabfold-cuda/grad/af2.cuh` guard
    linux_cuda_section = txt.split("third_party/colabfold-cuda/grad/af2.cuh", 1)[1]
    assert "vprot/design/af2ig/csrc" in linux_cuda_section
    assert "csrc/cuda/mosaic" in linux_cuda_section
    assert "-DVPROT_BUILD_PYTHON=ON" in linux_cuda_section
    assert 'BUILD_CF_EF2}" == "1"' in linux_cuda_section
    assert ' ef2' in linux_cuda_section

