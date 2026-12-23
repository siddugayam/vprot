"""Comprehensive CPU unit tests for colabfold-cuda multi-model wiring, `/v1/embed`, and Wave 1 hooks."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from vprot.client import VProtClient, VProtClientError
from vprot.design.boltzgen.refold_bridge import (
    CF_AF3_DIALECTS,
    Af3DialectRefoldServer,
    Boltz2RefoldServer,
    build_af3_job_spec,
    normalize_cf_af3_dialect,
    refold_oneshot,
)
from vprot.serve.server import ServeConfig, VProtServer
from vprot.serve.vram_manager import (
    DEFAULT_MODEL_SPECS,
    ModelPool,
    VramBudgetError,
    resolve_model_name,
)
from vprot.serve.workers import (
    CF_AF3_MODEL_DIALECTS,
    EF2_VARIANTS,
    Boltz2Worker,
    CfAf3DialectWorker,
    EsmFold2Worker,
    JsonStdioWorker,
    WorkerError,
    build_default_worker_factory,
)

MINI_PDB = "\n".join(
    [
        f"ATOM  {i:5d}  CA  ALA A{i:4d}      {float(i):8.3f}   0.000   0.000  1.00 50.00           C"
        for i in range(1, 16)
    ]
    + ["END"]
) + "\n"

EXPECTED_NEW_CF_MODELS = (
    "vprot-af3",
    "vprot-openfold3",
    "vprot-chai1",
    "vprot-protenix2",
    "vprot-rf3",
    "vprot-openbind0",
    "vprot-opendde",
    "vprot-opendde2",
    "vprot-esmfold2",
)

EXPECTED_WAVE1_MODELS = (
    "vprot-esmc",
    "vprot-progen2",
    "vprot-esm-if1",
    "vprot-caliby",
    "vprot-rfdiff1",
    "vprot-af2ig",
)


# ---------------------------------------------------------------------------
# 1. Refold bridge generalization & Boltz2RefoldServer backwards compatibility
# ---------------------------------------------------------------------------
def test_af3_dialect_normalization_and_validation() -> None:
    for d in CF_AF3_DIALECTS:
        assert normalize_cf_af3_dialect(d) == d

    assert normalize_cf_af3_dialect("vprot-af3") == "af3"
    assert normalize_cf_af3_dialect("vprot-boltz2") == "boltz2"
    assert normalize_cf_af3_dialect("vprot-openfold3") == "openbind0"
    assert normalize_cf_af3_dialect("vprot-openbind0") == "openbind0"
    assert normalize_cf_af3_dialect("vprot-chai1") == "chai1"
    assert normalize_cf_af3_dialect("vprot-protenix2") == "protenix2"
    assert normalize_cf_af3_dialect("vprot-rf3") == "rosettafold3"
    assert normalize_cf_af3_dialect("vprot-opendde") == "opendde"
    assert normalize_cf_af3_dialect("vprot-opendde2") == "opendde_v2"
    assert normalize_cf_af3_dialect("vprot-intellifold2") == "intellifold2"
    assert normalize_cf_af3_dialect("vprot-mol1") == "mol1"
    assert normalize_cf_af3_dialect("vprot-helico") == "helico"

    with pytest.raises(ValueError, match="Unsupported cf-af3 dialect"):
        normalize_cf_af3_dialect("nonexistent-model")


def test_af3_dialect_refold_server_and_boltz2_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launched_cmds: list[list[str]] = []
    featurise_cmds: list[list[str]] = []

    class _FakeStdout:
        def __init__(self, banner: str) -> None:
            self._banner = banner
            self._emitted = False

        def fileno(self) -> int:
            return 0

        def readline(self) -> str:
            if not self._emitted:
                self._emitted = True
                return self._banner
            return ""

        def read(self) -> str:
            return ""

        def close(self) -> None:
            pass

    class _FakePopen:
        def __init__(self, cmd: list[str], **kw: Any) -> None:
            launched_cmds.append(list(cmd))
            self.cmd = list(cmd)
            self.stdout = _FakeStdout("af3: serving /tmp/ipc\n")
            self.returncode = 0
            self._stopped = False

        def poll(self) -> int | None:
            return 0 if self._stopped else None

        def wait(self, timeout: float | None = None) -> int:
            self._stopped = True
            return 0

    class _FakeRunProc:
        def __init__(self, returncode: int = 0) -> None:
            self.returncode = returncode
            self.stdout = ""
            self.stderr = ""

    def fake_run(cmd: list[str], **kw: Any) -> _FakeRunProc:
        featurise_cmds.append(list(cmd))
        return _FakeRunProc(0)

    monkeypatch.setattr(
        "vprot.design.boltzgen.refold_bridge.find_colabfold_cuda_binary",
        lambda name: Path(f"/fake/bin/{name}"),
    )
    monkeypatch.setattr("vprot.design.boltzgen.refold_bridge.subprocess.Popen", _FakePopen)
    monkeypatch.setattr("vprot.design.boltzgen.refold_bridge.subprocess.run", fake_run)
    monkeypatch.setattr("vprot.design.boltzgen.refold_bridge.select.select", lambda r, w, x, t: (r, [], []))

    # 1. Boltz2RefoldServer remains a backwards-compatible subclass of Af3DialectRefoldServer
    b2 = Boltz2RefoldServer(tmp_path / "b2_ipc", weights_dir=tmp_path / "w")
    assert isinstance(b2, Af3DialectRefoldServer)
    assert b2.dialect == "boltz2"
    with b2:
        assert launched_cmds[-1][1] == "--model=boltz2"
        assert f"--weights-dir={tmp_path / 'w'}" in launched_cmds[-1]

    # 2. Af3DialectRefoldServer with `af3` + `accept_model_terms=True`
    af3_srv = Af3DialectRefoldServer(
        tmp_path / "af3_ipc",
        dialect="af3",
        weights_dir=tmp_path / "w",
        exact_fp32=True,
        accept_model_terms=True,
    )
    with af3_srv:
        assert "--model=af3" in launched_cmds[-1]
        assert "--exact" in launched_cmds[-1]
        assert "--accept-model-terms=alphafold3" in launched_cmds[-1]

    # 3. Full featurise + atomic job drop + done file read for `opendde_v2`
    serve_dir = tmp_path / "opendde2_ipc"
    srv = Af3DialectRefoldServer(serve_dir, dialect="vprot-opendde2", weights_dir=tmp_path / "w")
    srv.start()
    try:
        assert "--model=opendde_v2" in launched_cmds[-1]
        out_cif = tmp_path / "out" / "test_design.cif"

        # Background thread acts as the resident cf-af3 daemon watching `serve_dir`
        def _responder() -> None:
            while True:
                jobs = sorted(serve_dir.glob("*.job"))
                if jobs:
                    jp = jobs[0]
                    text = jp.read_text(encoding="utf-8")
                    if text.strip() == "quit":
                        return
                    assert f"--out={out_cif.resolve()}" in text
                    out_cif.parent.mkdir(parents=True, exist_ok=True)
                    out_cif.write_text("data_test\n", encoding="utf-8")
                    Path(f"{out_cif.with_suffix('')}_summary_confidences.json").write_text(
                        json.dumps({"iptm": 0.77, "ptm": 0.89, "ranking_score": 0.82}),
                        encoding="utf-8",
                    )
                    done_tmp = jp.with_suffix(".done.tmp")
                    done_tmp.write_text("0\n", encoding="utf-8")
                    os.replace(done_tmp, jp.with_suffix(".done"))
                    return
                threading.Event().wait(0.01)

        t = threading.Thread(target=_responder, daemon=True)
        t.start()
        spec = build_af3_job_spec(
            "test_design",
            [{"id": "A", "kind": "protein", "sequence": "MKTAYIAKQRQ"}],
            constraints=[{"pocket": {"binder": "A", "contacts": [["A", 1]], "maxDistance": 6.0}}],
        )
        assert "constraints" in spec
        res = srv.refold_job_spec(spec, out_cif, recycles=4, samples=2, steps=100, seed=7)
        t.join(timeout=5.0)
        assert res.ok is True
        assert res.iptm == pytest.approx(0.77)
        assert res.ptm == pytest.approx(0.89)
        assert res.ranking_score == pytest.approx(0.82)
        assert "--family=opendde_v2" in featurise_cmds[-1]
        assert "--wide-tokens" in featurise_cmds[-1]
    finally:
        srv.stop()

    # 4. Oneshot with arbitrary dialect (`chai1`)
    spec2 = build_af3_job_spec("chai_one", [{"id": "A", "kind": "protein", "sequence": "ACDEFGHIK"}])
    refold_oneshot(spec2, tmp_path / "chai.cif", dialect="chai1", weights_dir=tmp_path / "w")
    assert "--model=chai1" in featurise_cmds[-1]


# ---------------------------------------------------------------------------
# 2. CfAf3DialectWorker & EsmFold2Worker lifecycle with mocked subprocesses
# ---------------------------------------------------------------------------
def test_cf_af3_dialect_worker_and_boltz2_worker_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeServer:
        def __init__(self, serve_dir: Path, **kw: Any) -> None:
            self.serve_dir = Path(serve_dir)
            self.dialect = kw.get("dialect", "boltz2")
            self._proc = None

        def start(self) -> None:
            class _P:
                def poll(self) -> None:
                    return None

            self._proc = _P()

        def refold_job_spec(self, job_spec: dict[str, Any], out_path: Path, **kw: Any) -> Any:
            calls.append((self.dialect, {"job_spec": job_spec, **kw}))
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("data_fake_cif\n", encoding="utf-8")
            from vprot.design.boltzgen.refold_bridge import RefoldResult

            return RefoldResult(
                design_id=job_spec["name"],
                exit_code=0,
                output_path=p,
                confidences={"iptm": 0.81, "ptm": 0.90, "ranking_score": 0.85},
            )

        def stop(self) -> None:
            self._proc = None

    monkeypatch.setattr("vprot.serve.workers.Af3DialectRefoldServer", _FakeServer)
    monkeypatch.setattr("vprot.serve.workers.Boltz2RefoldServer", _FakeServer)

    async def _run() -> None:
        w = CfAf3DialectWorker("vprot-protenix2", work_root=tmp_path)
        assert w.dialect == "protenix2"
        assert w.vram_footprint_mb == DEFAULT_MODEL_SPECS["vprot-protenix2"].estimated_vram_mb

        ready = await w.start()
        assert ready["event"] == "ready"
        assert ready["model"] == "vprot-protenix2"
        assert ready["dialect"] == "protenix2"
        assert (await w.ping())["ok"] is True

        resp = await w.call(
            {
                "name": "prot_job",
                "sequences": [{"id": "A", "sequence": "MKTAYIAKQRQ"}],
                "recycles": 5,
                "samples": 2,
                "steps": 150,
                "seed": 99,
            }
        )
        assert resp["ok"] is True
        assert resp["model"] == "vprot-protenix2"
        assert resp["dialect"] == "protenix2"
        assert resp["iptm"] == pytest.approx(0.81)
        assert "data_fake_cif" in resp["structure"]
        assert calls[-1][0] == "protenix2"
        assert calls[-1][1]["recycles"] == 5

        await w.stop()
        assert not w.is_running

        # Backwards-compatible Boltz2Worker subclass
        b2w = Boltz2Worker(work_root=tmp_path)
        assert isinstance(b2w, CfAf3DialectWorker)
        assert b2w.model_name == "vprot-boltz2"
        assert b2w.dialect == "boltz2"
        await b2w.start()
        b2_resp = await b2w.call({"sequences": [{"id": "A", "sequence": "ACDEFGHIK"}]})
        assert b2_resp["ok"] is True and b2_resp["model"] == "vprot-boltz2"
        await b2w.stop()

    asyncio.run(_run())


def test_esmfold2_worker_lifecycle_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launched: list[list[str]] = []
    featurise_cmds: list[list[str]] = []
    serve_dir_box: dict[str, Path] = {}

    with pytest.raises(ValueError, match="Unsupported ESMFold2 variant"):
        EsmFold2Worker(variant="ef2-invalid")

    class _FakeStdout:
        def __init__(self) -> None:
            self._emitted = False

        def fileno(self) -> int:
            return 0

        def readline(self) -> str:
            if not self._emitted:
                self._emitted = True
                return "ef2: serving /tmp/ef2\n"
            return ""

        def read(self) -> str:
            return ""

        def close(self) -> None:
            pass

    class _FakePopen:
        def __init__(self, cmd: list[str], **kw: Any) -> None:
            launched.append(list(cmd))
            for arg in cmd:
                if arg.startswith("--serve="):
                    serve_dir_box["dir"] = Path(arg.split("=", 1)[1])
            self.stdout = _FakeStdout()
            self.returncode = 0
            self._stopped = False

        def poll(self) -> int | None:
            return 0 if self._stopped else None

        def wait(self, timeout: float | None = None) -> int:
            self._stopped = True
            return 0

    class _FakeProc:
        def __init__(self, stdout: str = "") -> None:
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    def fake_run(cmd: list[str], **kw: Any) -> _FakeProc:
        if "fetch-weights" in cmd[0]:
            return _FakeProc(
                stdout=f"ef2-fast-600m: {tmp_path / 'trunk'}\nef2-fast-600m: {tmp_path / 'esmc'}\n"
            )
        featurise_cmds.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(
        "vprot.serve.workers.find_colabfold_cuda_binary",
        lambda name: Path(f"/fake/bin/{name}"),
    )
    monkeypatch.setattr("vprot.serve.workers.subprocess.Popen", _FakePopen)
    monkeypatch.setattr("vprot.serve.workers.subprocess.run", fake_run)
    monkeypatch.setattr("vprot.serve.workers.select.select", lambda r, w, x, t: (r, [], []))

    async def _run() -> None:
        w = EsmFold2Worker(variant="ef2-fast-600m", exact_fp32=True, work_root=tmp_path)
        ready = await w.start()
        assert ready["event"] == "ready"
        assert ready["model"] == "vprot-esmfold2"
        assert ready["variant"] == "ef2-fast-600m"
        assert launched[-1][1] == "-"
        assert f"--fold-bundle={tmp_path / 'trunk'}" in launched[-1]
        assert f"--esmc-bundle={tmp_path / 'esmc'}" in launched[-1]
        assert "--exact" in launched[-1]

        sdir = serve_dir_box["dir"]
        job_texts: list[str] = []

        def _ef2_daemon(expected_jobs: int) -> None:
            handled = 0
            while handled < expected_jobs:
                jobs = sorted(sdir.glob("*.job"))
                if jobs:
                    jp = jobs[0]
                    txt = jp.read_text(encoding="utf-8")
                    if txt.strip() == "quit":
                        return
                    job_texts.append(txt)
                    jp.unlink(missing_ok=True)
                    out_line = [ln for ln in txt.splitlines() if ln.startswith("--out=")][0]
                    out_pdb = Path(out_line.split("=", 1)[1])
                    out_pdb.write_text(MINI_PDB, encoding="utf-8")
                    Path(f"{out_pdb.with_suffix('')}_summary_confidences.json").write_text(
                        json.dumps({"ptm": 0.91, "iptm": None, "mean_plddt": 88.4}),
                        encoding="utf-8",
                    )
                    done_tmp = jp.with_suffix(".done.tmp")
                    done_tmp.write_text("0\n", encoding="utf-8")
                    os.replace(done_tmp, jp.with_suffix(".done"))
                    handled += 1
                    continue
                threading.Event().wait(0.01)

        t = threading.Thread(target=_ef2_daemon, args=(2,), daemon=True)
        t.start()
        res = await w.call(
            {
                "name": "ef2_test",
                "sequences": [{"id": "A", "sequence": "MKTAYIAKQRQISFVK"}],
                "recycles": 3,
                "steps": 64,
                "seed": 12,
            }
        )
        assert "--passes=4" in job_texts[0]  # recycles=3 -> passes=4
        assert "--steps=64" in job_texts[0]
        assert res["ok"] is True
        assert res["model"] == "vprot-esmfold2"
        assert res["ptm"] == pytest.approx(0.91)
        assert res["mean_plddt"] == pytest.approx(88.4)
        assert "ATOM" in res["structure"]
        assert "ef2-featurise" in featurise_cmds[-1][0]

        # Calling with defaults=True and no recycles/passes/steps must emit --defaults without --passes= or --steps=
        res_def = await w.call(
            {
                "name": "ef2_defaults",
                "sequences": [{"id": "A", "sequence": "MKTAYIAKQRQISFVK"}],
                "defaults": True,
                "seed": 12,
            }
        )
        t.join(timeout=5.0)
        assert res_def["ok"] is True
        assert "--defaults" in job_texts[1]
        assert "--passes=" not in job_texts[1]
        assert "--steps=" not in job_texts[1]
        await w.stop()
        assert not w.is_running

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. ModelPool registry, VRAM budgeting & worker factory
# ---------------------------------------------------------------------------
def test_vram_manager_registers_all_new_models() -> None:
    for m in EXPECTED_NEW_CF_MODELS:
        assert m in DEFAULT_MODEL_SPECS
        assert DEFAULT_MODEL_SPECS[m].family == "fold"
        assert resolve_model_name(m.upper()) == m

    for m in ("vprot-intellifold2", "vprot-mol1", "vprot-helico"):
        assert m in DEFAULT_MODEL_SPECS
        assert DEFAULT_MODEL_SPECS[m].family == "fold"

    for m in ("vprot-esmc", "vprot-progen2"):
        assert m in DEFAULT_MODEL_SPECS
        assert DEFAULT_MODEL_SPECS[m].family == "embed"

    for m in ("vprot-esm-if1", "vprot-caliby"):
        assert m in DEFAULT_MODEL_SPECS
        assert DEFAULT_MODEL_SPECS[m].family == "inverse-fold"

    assert DEFAULT_MODEL_SPECS["vprot-rfdiff1"].family == "design"
    assert DEFAULT_MODEL_SPECS["vprot-af2ig"].family == "fold"
    assert DEFAULT_MODEL_SPECS["vprot-pxdesign"].family == "design"
    assert DEFAULT_MODEL_SPECS["vprot-atlasfold"].family == "fold"
    assert DEFAULT_MODEL_SPECS["vprot-genie3"].family == "design"
    assert DEFAULT_MODEL_SPECS["vprot-rfd3"].family == "design"
    assert DEFAULT_MODEL_SPECS["vprot-complexa"].family == "design"
    assert DEFAULT_MODEL_SPECS["vprot-ef2inv"].family == "design"
    assert DEFAULT_MODEL_SPECS["vprot-mosaic"].family == "design"

    # Strict vprot-* naming remains enforced
    for bad in ("af3", "chai1", "esmc", "esmfold2", "caliby"):
        with pytest.raises(KeyError):
            resolve_model_name(bad)


def test_default_worker_factory_all_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Populate fake .cudw weights for Wave 1 native daemons
    for rel in (
        "plm/esmc_300m.cudw",
        "plm/progen2_small.cudw",
        "invfold/esm_if1.cudw",
        "invfold/caliby.cudw",
        "rfdiff1/base_ckpt.cudw",
        "pxdesign/pxdesign_v0.1.0.cudw",
        "atlasfold/atlaslm_3b.cudw",
        "atlasfold/atlasfold_monomer.cudw",
        "genie3/genie3_v1.cudw",
        "rfd3/rfd3_latest.cudw",
        "complexa/complexa_binder.cudw",
        "complexa/complexa_ae.cudw",
        "ef2inv/esmc_6b.cudw",
        "ef2inv/ef2_fast.cudw",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"CUDW")
    (tmp_path / "alphafold").mkdir(parents=True, exist_ok=True)
    (tmp_path / "mosaic" / "af3am-boltz2").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("vprot.serve.workers.find_native_binary", lambda name: Path(f"/fake/native/{name}"))

    factory_fast = build_default_worker_factory(weights_dir=tmp_path, precision="fast", work_root=tmp_path / "work")
    factory_exact = build_default_worker_factory(weights_dir=tmp_path, precision="exact", work_root=tmp_path / "work")

    # All cf-af3 dialect workers
    for m, dialect in CF_AF3_MODEL_DIALECTS.items():
        w = factory_fast(m)
        assert isinstance(w, CfAf3DialectWorker)
        assert w.model_name == m
        assert w.dialect == dialect
        assert w.exact_fp32 is False

    assert isinstance(factory_fast("vprot-boltz2"), Boltz2Worker)
    assert factory_exact("vprot-chai1").exact_fp32 is True

    # ESMFold2 worker
    ef2_w = factory_exact("vprot-esmfold2")
    assert isinstance(ef2_w, EsmFold2Worker)
    assert ef2_w.exact_fp32 is True

    # Wave 1 JsonStdioWorkers
    esmc_w = factory_fast("vprot-esmc")
    assert isinstance(esmc_w, JsonStdioWorker)
    assert esmc_w.cmd[:2] == ["/fake/native/vprot-esmc", "serve"]
    assert "--fast" in esmc_w.cmd

    progen_w = factory_exact("vprot-progen2")
    assert isinstance(progen_w, JsonStdioWorker)
    assert progen_w.cmd[:2] == ["/fake/native/vprot-progen2", "serve"]
    assert "--exact" in progen_w.cmd

    if1_w = factory_fast("vprot-esm-if1")
    assert isinstance(if1_w, JsonStdioWorker)
    assert if1_w.cmd[:2] == ["/fake/native/vprot-esm-if1", "serve"]

    cal_w = factory_fast("vprot-caliby")
    assert isinstance(cal_w, JsonStdioWorker)
    assert cal_w.cmd[:2] == ["/fake/native/vprot-caliby", "serve"]

    rfd_w = factory_fast("vprot-rfdiff1")
    assert isinstance(rfd_w, JsonStdioWorker)
    assert rfd_w.cmd[:2] == ["/fake/native/vprot-rfdiff1", "serve"]
    assert "--model-name" not in rfd_w.cmd

    af2ig_w = factory_exact("vprot-af2ig")
    assert isinstance(af2ig_w, JsonStdioWorker)
    assert af2ig_w.cmd[1:4] == ["-m", "vprot.design.af2ig", "serve"]
    assert "--checkpoint" in af2ig_w.cmd
    assert "--exact" in af2ig_w.cmd

    pxd_w = factory_fast("vprot-pxdesign")
    assert isinstance(pxd_w, JsonStdioWorker)
    assert pxd_w.cmd[:2] == ["/fake/native/vprot-pxdesign", "serve"]
    assert "--fast" in pxd_w.cmd

    atl_w = factory_exact("vprot-atlasfold")
    assert isinstance(atl_w, JsonStdioWorker)
    assert atl_w.cmd[:2] == ["/fake/native/vprot-atlasfold", "serve"]
    assert "--lm" in atl_w.cmd and "--weights" in atl_w.cmd and "--exact" in atl_w.cmd

    g3_w = factory_fast("vprot-genie3")
    assert isinstance(g3_w, JsonStdioWorker)
    assert g3_w.cmd[:2] == ["/fake/native/vprot-genie3", "serve"]
    assert "--fast" in g3_w.cmd

    rfd3_w = factory_exact("vprot-rfd3")
    assert isinstance(rfd3_w, JsonStdioWorker)
    assert rfd3_w.cmd[:2] == ["/fake/native/vprot-rfd3", "serve"]
    assert "--exact" in rfd3_w.cmd

    cmpx_w = factory_fast("vprot-complexa")
    assert isinstance(cmpx_w, JsonStdioWorker)
    assert cmpx_w.cmd[:2] == ["/fake/native/vprot-complexa", "serve"]
    assert "--weights" in cmpx_w.cmd and "--ae" in cmpx_w.cmd and "--fast" in cmpx_w.cmd

    ef2i_w = factory_exact("vprot-ef2inv")
    assert isinstance(ef2i_w, JsonStdioWorker)
    assert ef2i_w.cmd[:2] == ["/fake/native/vprot-ef2inv", "serve"]
    assert "--esmc" in ef2i_w.cmd and "--ef2" in ef2i_w.cmd and "--exact" in ef2i_w.cmd

    mos_w = factory_fast("vprot-mosaic")
    assert isinstance(mos_w, JsonStdioWorker)
    assert mos_w.cmd[:2] == ["/fake/native/vprot-mosaic", "serve"]
    assert "--bundle" in mos_w.cmd and "--family" in mos_w.cmd and "--fast" in mos_w.cmd


def test_model_pool_lru_eviction_across_fold_and_plm() -> None:
    class _StubWorker:
        def __init__(self, name: str) -> None:
            self.model_name = name
            self.vram_footprint_mb = DEFAULT_MODEL_SPECS[name].estimated_vram_mb
            self.is_running = False
            self.stopped = 0

        async def start(self) -> dict[str, Any]:
            self.is_running = True
            return {"event": "ready", "model": self.model_name, "vmm_active": True}

        async def stop(self) -> None:
            self.is_running = False
            self.stopped += 1

        async def ping(self) -> dict[str, Any]:
            return {"ok": self.is_running}

        async def trim(self) -> float:
            return 0.0

        async def call(self, payload: dict[str, Any], timeout_s: float = 60.0) -> dict[str, Any]:
            return {"ok": True}

    created: dict[str, _StubWorker] = {}

    def factory(name: str) -> _StubWorker:
        w = _StubWorker(name)
        created[name] = w
        return w

    async def _run() -> None:
        # Budget 8500 MiB: fits vprot-chai1 (6800) + vprot-esmc (1400) = 8200,
        # but loading vprot-opendde2 (6200) must evict vprot-chai1 (LRU).
        pool = ModelPool(factory, vram_budget_mb=8500.0, total_vram_mb=10000.0)
        await pool.load("vprot-chai1")
        await pool.load("vprot-esmc")
        assert set(pool.status_snapshot()["loaded_models"]) == {"vprot-chai1", "vprot-esmc"}

        c, _, g = await pool.acquire("vprot-esmc")
        await pool.release(c, g)

        await pool.load("vprot-opendde2")
        snap = pool.status_snapshot()
        assert "vprot-opendde2" in snap["loaded_models"]
        assert "vprot-esmc" in snap["loaded_models"]
        assert "vprot-chai1" not in snap["loaded_models"]
        assert created["vprot-chai1"].stopped == 1

        # Requesting model larger than total budget fails cleanly
        tiny_pool = ModelPool(factory, vram_budget_mb=2000.0, total_vram_mb=4000.0)
        with pytest.raises(VramBudgetError):
            await tiny_pool.load("vprot-chai1")
        await pool.shutdown_all()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. End-to-end HTTP server + VProtClient roundtrip across all new endpoints
# ---------------------------------------------------------------------------
class _MultiModelMockWorker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.vram_footprint_mb = 250.0
        self.is_running = False
        self.calls: list[dict[str, Any]] = []

    async def start(self) -> dict[str, Any]:
        self.is_running = True
        return {"event": "ready", "model": self.model_name, "vmm_active": True}

    async def stop(self) -> None:
        self.is_running = False

    async def ping(self) -> dict[str, Any]:
        return {"ok": self.is_running, "model": self.model_name}

    async def trim(self) -> float:
        return 0.0

    async def call(self, payload: dict[str, Any], timeout_s: float = 60.0) -> dict[str, Any]:
        self.calls.append(dict(payload))
        op = payload.get("op")
        if op == "embed":
            seqs = payload.get("sequences") or [payload["sequence"]]
            embs = [[0.1, 0.2, 0.3, 0.4] for _ in seqs]
            resp: dict[str, Any] = {
                "ok": True,
                "model": self.model_name,
                "hidden_size": 4,
                "layer": payload.get("layer", -1),
                "pool": payload.get("pool", "mean"),
                "embeddings": embs,
                "lengths": [len(s) for s in seqs],
            }
            if "sequence" in payload:
                resp["embedding"] = embs[0]
            return resp
        if op == "score" and self.model_name in ("vprot-esmc", "vprot-progen2"):
            seqs = payload.get("sequences") or [payload["sequence"]]
            return {
                "ok": True,
                "model": self.model_name,
                "scores": [
                    {"sequence": s, "length": len(s), "mean_log_prob": -1.2, "perplexity": 3.32}
                    for s in seqs
                ],
            }
        if op == "generate":
            return {
                "ok": True,
                "model": self.model_name,
                "samples": [
                    {
                        "sample": i,
                        "sequence": "MKTAYIAK",
                        "num_tokens": 8,
                        "mean_log_prob": -0.9,
                        "perplexity": 2.46,
                    }
                    for i in range(int(payload.get("num_samples", 1)))
                ],
            }
        if self.model_name == "vprot-af2ig":
            return {
                "ok": True,
                "model": "vprot-af2ig",
                "pae_interaction": 4.2,
                "binder_aligned_rmsd": 0.95,
                "plddt_binder": 91.5,
                "plddt_total": 89.2,
                "predicted_pdb": MINI_PDB,
            }
        if op == "fold":
            return {
                "ok": True,
                "model": self.model_name,
                "dialect": CF_AF3_MODEL_DIALECTS.get(self.model_name, "ef2"),
                "iptm": 0.84,
                "ptm": 0.91,
                "structure": MINI_PDB,
            }
        if self.model_name in ("vprot-esm-if1", "vprot-caliby"):
            if op == "score":
                return {"ok": True, "model": self.model_name, "score": 0.45, "ll": -0.45}
            return {
                "ok": True,
                "model": self.model_name,
                "temperature": payload.get("temp"),
                "sequences": [{"sample": 0, "seq": "A" * 15, "score": 0.38, "seqid": 0.8}],
            }
        if self.model_name == "vprot-rfdiff1":
            return {
                "ok": True,
                "model": "vprot-rfdiff1",
                "num_designs": payload.get("num_designs", 1),
                "designs": [{"index": 0, "L": 80, "mean_plddt": 0.92, "pdb": MINI_PDB}],
            }
        if self.model_name == "vprot-pxdesign":
            return {
                "ok": True,
                "model": "pxdesign",
                "num_designs": payload.get("num_designs", 1),
                "steps": payload.get("steps", 400),
                "pdb_paths": [f"{payload['out_dir']}/design_0000.pdb"],
            }
        if self.model_name == "vprot-genie3":
            return {
                "ok": True,
                "model": "vprot-genie3",
                "pdbs": [MINI_PDB],
                "sequences": ["A" * 15] if payload.get("predict_sequence") else [],
                "steps": payload.get("steps", 100),
            }
        if self.model_name == "vprot-rfd3":
            return {
                "ok": True,
                "model": "vprot-rfd3",
                "n_designs": payload.get("n_designs", 1),
                "pdbs": [MINI_PDB],
                "cifs": ["data_rfd3\n"],
            }
        if self.model_name == "vprot-complexa":
            return {
                "ok": True,
                "model": "complexa",
                "pdbs": [f"{payload['out_dir']}/design_0000.pdb"],
                "sequences": ["MKTAYIAK"],
            }
        if self.model_name == "vprot-ef2inv":
            return {
                "ok": True,
                "model": "ef2inv",
                "best_sequence": f"{payload['target_sequence']}|{'A' * int(payload['binder_len'])}",
                "binder_sequence": "A" * int(payload["binder_len"]),
                "best_loss": 0.42,
            }
        if self.model_name == "vprot-mosaic":
            return {
                "ok": True,
                "model": "vprot-mosaic",
                "binder_sequence": "G" * int(payload["binder_length"]),
                "target_sequence": payload["target_sequence"],
                "best_loss": -1.5,
                "steps_completed": int(payload["steps"]) + int(payload["steps2"]),
            }
        return {"ok": True, "model": self.model_name}


def test_server_and_client_all_new_models_and_embed_endpoint(tmp_path: Path) -> None:
    workers: dict[str, _MultiModelMockWorker] = {}

    def factory(name: str) -> _MultiModelMockWorker:
        w = _MultiModelMockWorker(name)
        workers[name] = w
        return w

    ready_evt = threading.Event()
    port_holder: dict[str, Any] = {}
    loop_holder: dict[str, asyncio.AbstractEventLoop] = {}
    stop_evt_holder: dict[str, asyncio.Event] = {}

    def run_server() -> None:
        async def _serve() -> None:
            cfg = ServeConfig(
                host="127.0.0.1",
                port=0,
                vram_budget_mb=32000.0,
                total_vram_mb=40000.0,
                batch_wait_ms=0.0,
                allow_read_roots=[tmp_path],
                allow_write_roots=[tmp_path],
            )
            srv = VProtServer(cfg, worker_factory=factory)
            await srv.start()
            port_holder["port"] = srv.bound_port
            stop_ev = asyncio.Event()
            stop_evt_holder["ev"] = stop_ev
            loop_holder["loop"] = asyncio.get_running_loop()
            ready_evt.set()
            await stop_ev.wait()
            await srv.stop()

        asyncio.run(_serve())

    t = threading.Thread(target=run_server, daemon=True)
    t.start()
    assert ready_evt.wait(timeout=10.0)
    base_url = f"http://127.0.0.1:{port_holder['port']}"

    try:
        with VProtClient(base_url, timeout_s=30.0) as client:
            # OpenAPI advertises /v1/embed
            with urllib.request.urlopen(f"{base_url}/openapi.json", timeout=5.0) as resp:
                spec = json.loads(resp.read().decode("utf-8"))
                assert "/v1/embed" in spec["paths"]
                assert "vprot-esmfold2" in spec["paths"]["/v1/fold"]["post"]["summary"]

            # /v1/models lists all new models
            models_resp = client.models()
            model_ids = {m["id"] for m in models_resp["data"]}
            for m in (*EXPECTED_NEW_CF_MODELS, *EXPECTED_WAVE1_MODELS):
                assert m in model_ids

            # /v1/fold across ALL 9+ new colabfold-cuda models
            all_cf_fold = (*EXPECTED_NEW_CF_MODELS, "vprot-intellifold2", "vprot-mol1", "vprot-helico")
            for m in all_cf_fold:
                extra: dict[str, Any] = {}
                if m == "vprot-esmfold2":
                    extra["passes"] = 4
                res = client.fold(
                    model=m,
                    sequences=[{"id": "A", "sequence": "MKTAYIAKQRQISFVK"}],
                    recycles=3,
                    steps=100,
                    **extra,
                )
                assert res["ok"] is True
                assert res["model"] == m
                assert "ATOM" in res["structure"]

            # Helico contacts path containment check (outside tmp_path -> 403)
            with pytest.raises(VProtClientError) as e403:
                client.fold(
                    model="vprot-helico",
                    sequences=[{"id": "A", "sequence": "MKTAYIAKQRQ"}],
                    contacts="/etc/passwd",
                )
            assert e403.value.status == 403

            # defaults=True must NOT inject recycles/samples/steps (preserves native cf-af3/cf-ef2 --defaults)
            af3_def = client.fold(
                model="vprot-af3",
                sequences=[{"id": "A", "sequence": "MKTAYIAKQRQ"}],
                defaults=True,
            )
            assert af3_def["ok"] is True
            af3_last = workers["vprot-af3"].calls[-1]
            assert af3_last["defaults"] is True
            assert "recycles" not in af3_last
            assert "samples" not in af3_last
            assert "steps" not in af3_last

            ef2_def = client.fold(
                model="vprot-esmfold2",
                sequences=[{"id": "A", "sequence": "MKTAYIAKQRQ"}],
                defaults=True,
            )
            assert ef2_def["ok"] is True
            ef2_last = workers["vprot-esmfold2"].calls[-1]
            assert ef2_last["defaults"] is True
            assert "recycles" not in ef2_last
            assert "passes" not in ef2_last
            assert "steps" not in ef2_last

            # /v1/fold with vprot-atlasfold
            atl = client.fold(
                model="vprot-atlasfold",
                sequences=["MKTAYIAKQRQ", "ACDEFGHIK"],
                recycles=4,
                samples=2,
                steps=20,
                return_pae=True,
            )
            assert atl["ok"] is True
            atl_call = workers["vprot-atlasfold"].calls[-1]
            assert atl_call["op"] == "fold"
            assert atl_call["num_recycles"] == 4 and atl_call["num_samples"] == 2 and atl_call["num_steps"] == 20
            assert atl_call["return_pae"] is True

            # /v1/fold with vprot-af2ig
            ig = client.fold(
                model="vprot-af2ig",
                pdb=MINI_PDB,
                binder_chain="A",
                target_chain="B",
                recycles=3,
            )
            assert ig["ok"] is True
            assert ig["pae_interaction"] == pytest.approx(4.2)
            assert workers["vprot-af2ig"].calls[-1]["op"] == "score"

            # /v1/embed with vprot-esmc (embed single + batch + score)
            e1 = client.embed(model="vprot-esmc", sequence="MKTAYIAK", layer=-1, pool="mean")
            assert e1["ok"] is True and e1["embedding"] == [0.1, 0.2, 0.3, 0.4]

            e2 = client.embed(model="vprot-esmc", sequences=["MKTAYIAK", "ACDEFGHIK"], pool="cls")
            assert e2["ok"] is True and len(e2["embeddings"]) == 2
            assert workers["vprot-esmc"].calls[-1]["pool"] == "cls"

            sc = client.embed(model="vprot-esmc", op="score", sequence="MKTAYIAK", masked=True)
            assert sc["ok"] is True and sc["scores"][0]["perplexity"] == pytest.approx(3.32)
            assert workers["vprot-esmc"].calls[-1]["masked"] is True

            # /v1/embed with vprot-progen2 (embed + score + generate)
            pg_emb = client.embed(model="vprot-progen2", sequence="MKTAYIAK", pool="last")
            assert pg_emb["ok"] is True and pg_emb["pool"] == "last"

            pg_gen = client.embed(
                model="vprot-progen2",
                op="generate",
                prompt="1MKT",
                max_new_tokens=32,
                num_samples=2,
                temperature=0.8,
                seed=7,
            )
            assert pg_gen["ok"] is True and len(pg_gen["samples"]) == 2

            # /v1/embed validation errors
            with pytest.raises(VProtClientError) as e_gen:
                client.embed(model="vprot-esmc", op="generate", prompt="1")
            assert e_gen.value.status == 400

            with pytest.raises(VProtClientError) as e_mod:
                client.embed(model="vprot-mpnn", sequence="MKT")
            assert e_mod.value.status == 400

            with pytest.raises(VProtClientError) as e_pool:
                client.embed(model="vprot-esmc", sequence="MKT", pool="badpool")
            assert e_pool.value.status == 400

            # /v1/inverse-fold with vprot-esm-if1 & vprot-caliby (design + score)
            # Default VProtClient.inverse_fold must NOT silently inject omit='CX' into ESM-IF1 / Caliby,
            # while vprot-mpnn still defaults omit='CX' server-side.
            mpnn_def = client.inverse_fold(model="vprot-mpnn", pdb=MINI_PDB, num_seqs=1)
            assert mpnn_def["ok"] is True
            assert workers["vprot-mpnn"].calls[-1]["omit"] == "CX"

            if1 = client.inverse_fold(model="vprot-esm-if1", pdb=MINI_PDB, num_seqs=2, chain="A")
            assert if1["ok"] is True and if1["temperature"] == pytest.approx(1.0)
            assert "omit" not in workers["vprot-esm-if1"].calls[-1]
            if1_sc = client.inverse_fold(
                model="vprot-esm-if1", op="score", pdb=MINI_PDB, sequence="A" * 15, chain="A"
            )
            assert if1_sc["ok"] is True and if1_sc["ll"] == pytest.approx(-0.45)

            cal = client.inverse_fold(model="vprot-caliby", pdbs=[MINI_PDB, MINI_PDB], num_seqs=3)
            assert cal["ok"] is True and cal["temperature"] == pytest.approx(0.01)
            assert "omit" not in workers["vprot-caliby"].calls[-1]
            assert len(workers["vprot-caliby"].calls[-1]["pdbs"]) == 2
            cal_sc = client.inverse_fold(model="vprot-caliby", op="score", pdb=MINI_PDB)
            assert cal_sc["ok"] is True

            # /v1/design with vprot-rfdiff1
            rfd = client.design(
                engine="vprot-rfdiff1",
                contig="80-80",
                num_designs=1,
                steps=25,
                hotspots=["A10", "A12"],
            )
            assert rfd["ok"] is True and rfd["num_designs"] == 1
            assert workers["vprot-rfdiff1"].calls[-1]["contig"] == "80-80"

            # /v1/design with vprot-pxdesign (target_pdb + binder_length AND fixture_dir)
            tgt_pdb = tmp_path / "target.pdb"
            tgt_pdb.write_text(MINI_PDB, encoding="utf-8")
            pxd_out = tmp_path / "pxd_out"
            pxd = client.design(
                engine="vprot-pxdesign",
                target_pdb=str(tgt_pdb),
                binder_length=64,
                hotspots="A:5,A:8",
                chains="A",
                out_dir=str(pxd_out),
                num_designs=2,
                batch_size=2,
                steps=50,
            )
            assert pxd["ok"] is True and pxd["num_designs"] == 2
            pxd_call = workers["vprot-pxdesign"].calls[-1]
            assert pxd_call["binder_length"] == 64 and pxd_call["eta_type"] == "piecewise_65"
            assert pxd_call["hotspots"] == "A:5,A:8" and pxd_call["chains"] == "A"

            pxd_fix = client.design(
                engine="vprot-pxdesign",
                fixture_dir=str(tmp_path),
                out_dir=str(pxd_out),
                num_designs=1,
                steps=10,
            )
            assert pxd_fix["ok"] is True
            assert workers["vprot-pxdesign"].calls[-1]["fixture_dir"] == str(tmp_path.resolve())

            # /v1/design with vprot-genie3
            g3 = client.design(
                engine="vprot-genie3",
                mode="binder",
                length=80,
                target_pdb=str(tgt_pdb),
                hotspots=["A5", "A8"],
                steps=50,
                n_designs=2,
                predict_sequence=True,
            )
            assert g3["ok"] is True and len(g3["sequences"]) == 1
            g3_call = workers["vprot-genie3"].calls[-1]
            assert g3_call["mode"] == "binder" and g3_call["length"] == 80 and g3_call["sampler"] == "ddim"

            # /v1/design with vprot-rfd3
            rfd3 = client.design(
                engine="vprot-rfd3",
                contig="A1-15/0 60-60",
                input_pdb=str(tgt_pdb),
                symmetry="C3",
                cfg_scale=1.5,
                use_cfg=True,
                n_designs=1,
                steps=50,
            )
            assert rfd3["ok"] is True and rfd3["n_designs"] == 1
            rfd3_call = workers["vprot-rfd3"].calls[-1]
            assert rfd3_call["symmetry"] == "C3" and rfd3_call["use_cfg"] is True and rfd3_call["cfg_scale"] == pytest.approx(1.5)

            # /v1/design with vprot-complexa (design + decode)
            cmpx_out = tmp_path / "cmpx_out"
            cmpx = client.design(
                engine="vprot-complexa",
                target_pdb=str(tgt_pdb),
                hotspots="A:5,A:8",
                chains="A",
                binder_length=72,
                out_dir=str(cmpx_out),
                n_designs=2,
                steps=50,
            )
            assert cmpx["ok"] is True and cmpx["sequences"] == ["MKTAYIAK"]
            cmpx_call = workers["vprot-complexa"].calls[-1]
            assert cmpx_call["binder_length"] == 72 and cmpx_call["sampling_mode"] == "sc"

            ca_f = tmp_path / "ca.f32"
            z_f = tmp_path / "z.f32"
            ca_f.write_bytes(b"\x00" * 16)
            z_f.write_bytes(b"\x00" * 16)
            cmpx_dec = client.design(
                engine="vprot-complexa",
                op="decode",
                ca_nm_file=str(ca_f),
                z_latent_file=str(z_f),
                n_res=16,
                out_dir=str(cmpx_out),
            )
            assert cmpx_dec["ok"] is True and workers["vprot-complexa"].calls[-1]["op"] == "decode"

            # /v1/design with vprot-ef2inv
            ef2i = client.design(
                engine="vprot-ef2inv",
                target_sequence="MKTAYIAKQRQISFVK",
                hotspots=["Y5", "M1"],
                prompt="minibinder",
                binder_len=40,
                steps=20,
                plm_weight=0.15,
            )
            assert ef2i["ok"] is True and len(ef2i["binder_sequence"]) == 40
            ef2i_call = workers["vprot-ef2inv"].calls[-1]
            assert ef2i_call["hotspots"] == ["Y5", "M1"] and ef2i_call["compat_drop_rope_grad"] is False

            # /v1/design with vprot-mosaic
            mos = client.design(
                engine="vprot-mosaic",
                target_sequence="barstar",
                binder_length=60,
                epitope="12,15,40-48",
                steps=20,
                steps2=10,
                w_bt_contact=2.5,
            )
            assert mos["ok"] is True and len(mos["binder_sequence"]) == 60 and mos["steps_completed"] == 30
            mos_call = workers["vprot-mosaic"].calls[-1]
            assert mos_call["epitope"] == "12,15,40-48" and mos_call["w_bt_contact"] == pytest.approx(2.5)
    finally:
        loop_holder["loop"].call_soon_threadsafe(stop_evt_holder["ev"].set)
        t.join(timeout=10.0)


def test_cf_ef2_binary_built_for_all_four_archs() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    require_built = os.environ.get("VPROT_REQUIRE_CF_EF2", "").strip().lower() in ("1", "true", "yes")
    if sys.platform == "darwin":
        cf_ef2 = repo_root / "third_party" / "colabfold-metal" / "cf-ef2"
        if not cf_ef2.is_file() and not require_built:
            pytest.skip("cf-ef2 Metal binary not built in this checkout")
        assert cf_ef2.is_file() and os.access(cf_ef2, os.X_OK), "cf-ef2 Metal binary must be built and executable"
        return
    cf_ef2 = repo_root / "third_party" / "colabfold-cuda" / "cf-ef2"
    arch_file = repo_root / "third_party" / "colabfold-cuda" / "cf-ef2.arch"
    if not cf_ef2.is_file() and not require_built:
        pytest.skip("cf-ef2 CUDA binary not built in this checkout (e.g. fresh CPU/ROCm environment)")
    assert cf_ef2.is_file() and os.access(cf_ef2, os.X_OK), "cf-ef2 binary must be built and executable"
    assert arch_file.is_file()
    arch_text = arch_file.read_text(encoding="utf-8")
    for sm in ("sm_80", "sm_89", "sm_90", "sm_120"):
        assert sm in arch_text, f"{sm} missing from cf-ef2.arch: {arch_text!r}"


# ---------------------------------------------------------------------------
# 5. CLI (`vprot info`, `vprot fold`, `vprot embed`) & Weight Registry
# ---------------------------------------------------------------------------
def test_cli_info_detects_cf_ef2_and_wave1_binaries(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from vprot.cli import main as cli_main

    monkeypatch.setattr("vprot.cli.detect_gpus", lambda: [])
    monkeypatch.setattr("vprot.cli.list_available_binaries", lambda: {"vprot-mpnn": Path("/fake/vprot-mpnn")})
    monkeypatch.setattr(
        "vprot.cli.find_native_binary",
        lambda name: Path(f"/fake/{name}")
        if name in ("vprot-esmc", "vprot-progen2", "vprot-esm-if1", "vprot-caliby", "vprot-rfdiff1", "vprot-pxdesign")
        else None,
    )
    monkeypatch.setattr(
        "vprot.cli.find_colabfold_cuda_binary",
        lambda name: Path(f"/fake/{name}") if name in ("cf-af3", "cf-af2", "cf-ef2") else None,
    )

    rc = cli_main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    for expected in ("cf-af3", "cf-af2", "cf-ef2", "vprot-esmc", "vprot-progen2", "vprot-esm-if1", "vprot-caliby", "vprot-rfdiff1", "vprot-pxdesign"):
        assert expected in out


def test_cli_fold_and_embed_dispatch(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from vprot.cli import main as cli_main

    cf_af3_calls: list[list[str]] = []
    cf_bin_calls: list[tuple[str, list[str]]] = []
    native_calls: list[tuple[str, list[str]]] = []
    subproc_calls: list[list[str]] = []

    monkeypatch.setattr("vprot.cli.run_cf_af3", lambda args: cf_af3_calls.append(list(args)) or 0)
    monkeypatch.setattr("vprot.cli._run_colabfold_binary", lambda name, args: cf_bin_calls.append((name, list(args))) or 0)
    monkeypatch.setattr("vprot.cli.run_native_binary", lambda name, args: native_calls.append((name, list(args))) or 0)

    class _FakeSubProc:
        returncode = 0

    monkeypatch.setattr("subprocess.run", lambda cmd, **kw: subproc_calls.append(list(cmd)) or _FakeSubProc())

    # Help outputs
    assert cli_main(["fold", "--help"]) == 0
    assert "vprot-esmfold2" in capsys.readouterr().out
    assert cli_main(["embed", "--help"]) == 0
    assert "vprot-progen2" in capsys.readouterr().out

    # cf-af3 dialects via `vprot fold`
    assert cli_main(["fold", "--model", "vprot-chai1", "--sequence=MKT", "--out=out.cif"]) == 0
    assert cf_af3_calls[-1] == ["--model=chai1", "--sequence=MKT", "--out=out.cif"]

    assert cli_main(["fold", "--model=vprot-openfold3", "--job=job.json"]) == 0
    assert cf_af3_calls[-1] == ["--model=openbind0", "--job=job.json"]

    assert cli_main(["fold", "--model=vprot-opendde2", "--sequence=MKT"]) == 0
    assert cf_af3_calls[-1] == ["--model=opendde_v2", "--sequence=MKT"]

    # cf-ef2 via `vprot fold`
    assert cli_main(["fold", "--model", "vprot-esmfold2", "--sequence=MKT"]) == 0
    assert cf_bin_calls[-1] == ("cf-ef2", ["--sequence=MKT"])

    assert cli_main(["fold", "--model", "ef2.1-fast", "--sequence=MKT"]) == 0
    assert cf_bin_calls[-1] == ("cf-ef2", ["--model=ef2.1-fast", "--sequence=MKT"])

    # cf-af2 via `vprot fold`
    assert cli_main(["fold", "--model", "vprot-af2", "--sequence=MKT"]) == 0
    assert cf_bin_calls[-1] == ("cf-af2", ["--sequence=MKT"])

    # vprot-af2ig via `vprot fold`: prepends `score` unless an explicit subcommand is given
    assert cli_main(["fold", "--model", "vprot-af2ig", "--pdb", "complex.pdb"]) == 0
    assert subproc_calls[-1][1:3] == ["-m", "vprot.design.af2ig"]
    assert subproc_calls[-1][3:] == ["score", "--pdb", "complex.pdb"]

    assert cli_main(["fold", "--model", "vprot-af2ig", "serve", "--weights-dir", "w"]) == 0
    assert subproc_calls[-1][3:] == ["serve", "--weights-dir", "w"]

    # vprot-esmc & vprot-progen2 via `vprot embed`: prepends `embed` unless explicit subcommand given
    assert cli_main(["embed", "--model", "vprot-esmc", "--seq", "MKTAYIAK"]) == 0
    assert native_calls[-1] == ("vprot-esmc", ["embed", "--seq", "MKTAYIAK"])

    assert cli_main(["embed", "--model=vprot-progen2", "generate", "--prompt", "1MKT"]) == 0
    assert native_calls[-1] == ("vprot-progen2", ["generate", "--prompt", "1MKT"])

    assert cli_main(["embed", "--model=vprot-esmc", "--help"]) == 0
    assert native_calls[-1] == ("vprot-esmc", ["--help"])

    # vprot pxdesign & genie3 passthrough
    assert cli_main(["pxdesign", "design", "--target", "t.pdb"]) == 0
    assert native_calls[-1] == ("vprot-pxdesign", ["design", "--target", "t.pdb"])
    assert cli_main(["genie3", "design", "--mode", "uncond", "--length", "100"]) == 0
    assert native_calls[-1] == ("vprot-genie3", ["design", "--mode", "uncond", "--length", "100"])
    assert cli_main(["rfd3", "design", "--contig", "80"]) == 0
    assert native_calls[-1] == ("vprot-rfd3", ["design", "--contig", "80"])
    assert cli_main(["complexa", "design", "--binder-length", "80"]) == 0
    assert native_calls[-1] == ("vprot-complexa", ["design", "--binder-length", "80"])
    assert cli_main(["ef2inv", "design", "--target", "MKT"]) == 0
    assert native_calls[-1] == ("vprot-ef2inv", ["design", "--target", "MKT"])
    assert cli_main(["mosaic", "design", "--target", "barstar"]) == 0
    assert native_calls[-1] == ("vprot-mosaic", ["design", "--target", "barstar"])

    # Unknown embed model fails cleanly with rc=1
    assert cli_main(["embed", "--model", "vprot-unknown", "--seq", "MKT"]) == 1
    assert "Unsupported embed model" in capsys.readouterr().err


def test_weights_registry_covers_wave1_and_colabfold_models(tmp_path: Path) -> None:
    from vprot.weights import WEIGHT_BY_ID, select_weights, setup_weights, weights_status

    expected_ids = (
        "esmc_300m",
        "esmc_600m",
        "progen2_small",
        "progen2_medium",
        "esm_if1",
        "caliby",
        "rfdiff1_base",
        "rfdiff1_complex_base",
        "pxdesign",
        "atlaslm_3b",
        "atlasfold_monomer",
        "atlasfold_multimer",
        "genie3_v1",
        "rfd3_latest",
        "complexa_binder",
        "complexa_ae",
        "ef2inv_esmc",
        "ef2inv_trunk",
        "mosaic_boltz2",
        "cf_boltz2",
        "cf_af3",
        "cf_chai1",
        "cf_protenix2",
        "cf_rf3",
        "cf_openbind0",
        "cf_opendde",
        "cf_opendde2",
        "cf_intellifold2",
        "cf_mol1",
        "cf_helico",
        "cf_esmfold2",
    )
    for wid in expected_ids:
        spec = WEIGHT_BY_ID[wid]
        assert spec.url
        assert spec.license_note and spec.license_url

    assert [w.id for w in select_weights(engine="vprot-esmc")] == ["esmc_300m"]
    assert [w.id for w in select_weights(engine="vprot-progen2")] == ["progen2_small"]
    assert [w.id for w in select_weights(engine="vprot-esm-if1")] == ["esm_if1"]
    assert [w.id for w in select_weights(engine="vprot-caliby")] == ["caliby"]
    assert [w.id for w in select_weights(engine="vprot-rfdiff1")] == ["rfdiff1_base"]
    assert [w.id for w in select_weights(engine="vprot-pxdesign")] == ["pxdesign"]
    assert [w.id for w in select_weights(engine="vprot-atlasfold")] == ["atlaslm_3b", "atlasfold_monomer"]
    assert [w.id for w in select_weights(engine="vprot-genie3")] == ["genie3_v1"]
    assert [w.id for w in select_weights(engine="vprot-rfd3")] == ["rfd3_latest"]
    assert [w.id for w in select_weights(engine="vprot-complexa")] == ["complexa_binder", "complexa_ae"]
    assert [w.id for w in select_weights(engine="vprot-ef2inv")] == ["ef2inv_esmc", "ef2inv_trunk"]
    assert [w.id for w in select_weights(engine="vprot-mosaic")] == ["mosaic_boltz2"]
    assert [w.id for w in select_weights(engine="vprot-af2ig")] == ["alphafold2"]
    assert [w.id for w in select_weights(engine="vprot-openfold3")] == ["cf_openbind0"]
    assert [w.id for w in select_weights(engine="vprot-esmfold2")] == ["cf_esmfold2"]

    # Dry-run setup for colabfold-cuda and Wave 1 engines works without writing
    acts = setup_weights(engine="vprot-chai1", weights_dir=tmp_path, dry_run=True)
    assert len(acts) == 1 and acts[0]["id"] == "cf_chai1" and acts[0]["packer"] == "colabfold_fetch"

    # Non-dry-run colabfold_fetch invokes fetch-weights without requiring pre-existing raw file
    fetch_cmds: list[list[str]] = []

    class _FakeFetchProc:
        returncode = 0

    from unittest.mock import patch

    def _fake_fetch_run(cmd: list[str], **_kw: Any) -> _FakeFetchProc:
        fetch_cmds.append(list(cmd))
        (tmp_path / "localfold" / "af3am-protenix2").mkdir(parents=True, exist_ok=True)
        (tmp_path / "localfold" / "af3am-protenix2" / "protenix2.int8.bin.zst").write_bytes(b"ok")
        return _FakeFetchProc()

    with (
        patch("vprot.design.boltzgen.runner.find_colabfold_cuda_binary", return_value=Path("/fake/fetch-weights")),
        patch("vprot.weights.subprocess.run", side_effect=_fake_fetch_run),
    ):
        real_acts = setup_weights(engine="vprot-protenix2", weights_dir=tmp_path, dry_run=False)
    assert len(real_acts) == 1 and real_acts[0]["action"] == "setup"
    assert fetch_cmds == [["/fake/fetch-weights", f"--weights-dir={tmp_path / 'localfold'}", "protenix2"]]
    assert weights_status(engine="vprot-protenix2", weights_dir=tmp_path)[0]["ready"] is True

    # ProGen2 setup downloads sibling config.json alongside pytorch_model.bin
    dl_urls: list[tuple[str, Path]] = []

    def _fake_dl(url: str, dest: Path, **_kw: Any) -> Path:
        dl_urls.append((url, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"{}" if dest.name == "config.json" else b"BIN")
        return dest

    with patch("vprot.weights._download_file", side_effect=_fake_dl):
        setup_weights(engine="vprot-progen2", weights_dir=tmp_path, download_only=True)
    assert any(u.endswith("/pytorch_model.bin") for u, _ in dl_urls)
    assert any(u.endswith("/config.json") for u, _ in dl_urls)
    assert (tmp_path / "plm" / "progen2_small" / "config.json").is_file()

    # Readiness detection on synthetic packed .cudw
    (tmp_path / "plm").mkdir(parents=True, exist_ok=True)
    (tmp_path / "plm" / "esmc_300m.cudw").write_bytes(b"CUDW" + b"\x00" * 64)
    st = {r["id"]: r for r in weights_status(engine="vprot-esmc", weights_dir=tmp_path)}
    assert st["esmc_300m"]["ready"] is True
    assert st["esmc_600m"]["ready"] is False

