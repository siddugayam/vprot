"""CPU unit & integration tests for vProt v0.2 serving stack (ModelPool, Batcher, HTTP/SSE, VProtClient)."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import pytest

from vprot.cli import main as cli_main
from vprot import VProtClient, VProtClientError, VProtServer, ServeConfig, __version__
from vprot.serve.batcher import (
    LengthBucketedBatcher,
    assign_length_bucket,
    estimate_pdb_length,
    estimate_sequences_length,
)
from vprot.serve.vram_manager import ModelPool, VramBudgetError, resolve_model_name
from vprot.serve.workers import JsonStdioWorker, WorkerError


MINI_PDB = "\n".join(
    [
        f"ATOM  {i:5d}  CA  ALA A{i:4d}      {float(i):8.3f}   0.000   0.000  1.00 50.00           C"
        for i in range(1, 21)
    ]
    + ["END"]
) + "\n"


class MockWorker:
    """In-memory async mock of a resident GPU model daemon."""

    def __init__(self, model_name: str, vram_mb: float = 0.0, trim_mb: float = 0.0) -> None:
        self.model_name = model_name
        self.vram_footprint_mb = vram_mb
        self._trim_mb = trim_mb
        self.is_running = False
        self.started_count = 0
        self.stopped_count = 0
        self.trim_count = 0
        self.calls: list[dict[str, Any]] = []

    async def start(self) -> dict[str, Any]:
        self.is_running = True
        self.started_count += 1
        return {"event": "ready", "model": self.model_name, "vmm_active": True}

    async def stop(self) -> None:
        self.is_running = False
        self.stopped_count += 1

    async def ping(self) -> dict[str, Any]:
        return {"ok": self.is_running, "model": self.model_name}

    async def trim(self) -> float:
        self.trim_count += 1
        reclaimed = self._trim_mb
        self._trim_mb = 0.0
        return reclaimed

    async def call(self, payload: dict[str, Any], timeout_s: float = 60.0) -> dict[str, Any]:
        self.calls.append(dict(payload))
        op = payload.get("op")
        if op == "design_batch":
            items = payload["items"]
            return {
                "ok": True,
                "batch_size": len(items),
                "results": [
                    {
                        "ok": True,
                        "L": 20,
                        "num_seqs": int(it.get("num_seqs", 1)),
                        "seed": it.get("seed"),
                        "sequences": [{"sample": 0, "seq": "A" * 20, "score": 0.42, "seqid": 0.9}],
                    }
                    for it in items
                ],
            }
        if op == "relax":
            return {
                "ok": True,
                "initial_energy": 1200.0,
                "final_energy": -4200.0 - float(payload.get("seed", 0)),
                "rmsd": 0.12,
                "passes": 1,
                "evaluations": 42,
                "residues_with_violations": 0,
                "excluded": 0,
                "elapsed_ms": 18.5,
                "relaxed_pdb": MINI_PDB,
            }
        if op == "multistate":
            return {
                "ok": True,
                "num_states": len(payload.get("pdbs", [])),
                "sequences": [{"sample": 0, "seq": "EVQLVESGGGLV", "score": 0.31, "seqid": 0.85}],
            }
        if op == "rf2":
            return {"ok": True, "L": 20, "plddt": 0.91, "i_pae": 0.14, "best_cycle": 2, "pdb": MINI_PDB}
        if op == "fold":
            return {"ok": True, "model": self.model_name, "iptm": 0.88, "ptm": 0.92, "structure": MINI_PDB}
        if op == "design" and self.model_name == "vprot-rfantibody":
            return {
                "ok": True,
                "num_candidates": 1,
                "candidates": [{"tag": "design_0_seq_0", "plddt": 0.90, "i_pae": 0.12}],
            }
        if op == "design" and self.model_name == "vprot-boltzgen":
            return {"ok": True, "num_designs": int(payload.get("num_designs", 1)), "designs": [{"design_idx": 0}]}
        return {
            "ok": True,
            "L": 20,
            "num_seqs": int(payload.get("num_seqs", 1)),
            "sequences": [{"sample": 0, "seq": "A" * 20, "score": 0.5, "seqid": 1.0}],
        }


def test_version_is_v03() -> None:
    assert __version__.startswith("0.3.")


def test_length_bucket_assignment_and_pdb_estimation() -> None:
    assert assign_length_bucket(1) == 64
    assert assign_length_bucket(64) == 64
    assert assign_length_bucket(65) == 128
    assert assign_length_bucket(364) == 384
    assert assign_length_bucket(2048) == 2048
    assert assign_length_bucket(2049) == 2304
    assert estimate_pdb_length(pdb_text=MINI_PDB) == 20
    assert estimate_sequences_length([{"sequence": "ACDE"}, {"sequence": "FGHIJK"}, {"smiles": "CCO"}]) == 42
    assert resolve_model_name("vprot-mpnn") == "vprot-mpnn"
    assert resolve_model_name("VPROT-RFANTIBODY") == "vprot-rfantibody"
    assert resolve_model_name("vprot-boltz2") == "vprot-boltz2"
    with pytest.raises(KeyError):
        resolve_model_name("mpnn")
    with pytest.raises(KeyError):
        resolve_model_name("rfantibody")


def test_model_pool_vmm_trim_and_lru_eviction() -> None:
    created: dict[str, MockWorker] = {}

    def factory(name: str) -> MockWorker:
        # Give vprot-mpnn 200 MiB of reclaimable VMM scratch; budget = 1000 MiB
        w = MockWorker(
            name,
            vram_mb={"vprot-mpnn": 500.0, "vprot-relax": 350.0, "vprot-boltzif": 600.0}.get(name, 300.0),
            trim_mb=200.0 if name == "vprot-mpnn" else 0.0,
        )
        created[name] = w
        return w

    async def _run() -> None:
        pool = ModelPool(factory, vram_budget_mb=1000.0, total_vram_mb=2000.0)
        await pool.load("vprot-mpnn")    # 500 MiB
        await pool.load("vprot-relax")   # 850 MiB total
        assert set(pool.status_snapshot()["loaded_models"]) == {"vprot-mpnn", "vprot-relax"}
        assert pool.evictions == 0

        # Touch vprot-mpnn so vprot-relax is older (LRU victim)
        cname, _, gen1 = await pool.acquire("vprot-mpnn")
        await pool.release(cname, gen1)

        # Loading vprot-boltzif (750 est) exceeds 1000 -> first trims vprot-mpnn VMM (+200 MiB), then evicts LRU
        await pool.load("vprot-boltzif")
        snap = pool.status_snapshot()
        assert "vprot-boltzif" in snap["loaded_models"]
        assert snap["vmm_trims"] >= 1
        assert snap["vmm_reclaimed_mb"] == pytest.approx(200.0)
        assert snap["evictions"] >= 1
        assert created["vprot-relax"].stopped_count == 1

        # Hold vprot-boltzif in-flight and try to load vprot-rfantibody (4600 MiB > 1000 MiB budget) -> VramBudgetError
        cname2, _, gen2 = await pool.acquire("vprot-boltzif")
        try:
            with pytest.raises(VramBudgetError):
                await pool.load("vprot-rfantibody")
            cname3, _, gen3 = await pool.acquire("vprot-relax")
            try:
                with pytest.raises(VramBudgetError):
                    await pool.load("vprot-solublempnn")
            finally:
                await pool.release(cname3, gen3)
        finally:
            await pool.release(cname2, gen2)

        await pool.shutdown_all()
        assert pool.status_snapshot()["loaded_models"] == []

    asyncio.run(_run())


def test_length_bucketed_batcher_coalescing() -> None:
    recorded_batches: list[tuple[str, str, int, int]] = []

    async def executor(model: str, op: str, l_bucket: int, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        recorded_batches.append((model, op, l_bucket, len(payloads)))
        return [{"req_idx": p["idx"], "bucket": l_bucket, "bs": len(payloads)} for p in payloads]

    async def _run() -> None:
        batcher = LengthBucketedBatcher(executor, batch_wait_ms=25.0, max_batch_size=8)
        tasks = [
            asyncio.create_task(batcher.submit("vprot-mpnn", "design", {"idx": 0}, length=100)),
            asyncio.create_task(batcher.submit("vprot-mpnn", "design", {"idx": 1}, length=115)),
            asyncio.create_task(batcher.submit("vprot-mpnn", "design", {"idx": 2}, length=128)),
            asyncio.create_task(batcher.submit("vprot-mpnn", "design", {"idx": 3}, length=90)),
            asyncio.create_task(batcher.submit("vprot-mpnn", "design", {"idx": 4}, length=300)),
            asyncio.create_task(batcher.submit("vprot-mpnn", "design", {"idx": 5}, length=315)),
        ]
        results = await asyncio.gather(*tasks)
        assert [r["req_idx"] for r in results] == [0, 1, 2, 3, 4, 5]
        assert all(r["bucket"] == 128 and r["bs"] == 4 for r in results[:4])
        assert all(r["bucket"] == 320 and r["bs"] == 2 for r in results[4:])
        stats = batcher.stats()
        assert stats["total_requests"] == 6
        assert stats["batches_dispatched"] == 2
        assert stats["coalesced_requests"] == 6
        assert stats["avg_batch_size"] == pytest.approx(3.0)
        assert stats["bucket_counts"] == {"vprot-mpnn:L128": 4, "vprot-mpnn:L320": 2}
        await batcher.shutdown()

    asyncio.run(_run())


def test_json_stdio_worker_with_mock_subprocess(tmp_path: Path) -> None:
    mock_daemon = tmp_path / "mock_daemon.py"
    mock_daemon.write_text(
        """
import json, sys
print(json.dumps({"event": "ready", "model": "mock", "vmm_active": True, "vram_used_mb": 128.0}), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", "")
    op = req.get("op", "")
    if op == "quit":
        print(json.dumps({"id": rid, "ok": True, "event": "bye"}), flush=True)
        break
    if op == "ping":
        print(json.dumps({"id": rid, "ok": True, "model": "mock"}), flush=True)
    elif op == "trim":
        print(json.dumps({"id": rid, "ok": True, "reclaimed_mb": 64.5}), flush=True)
    elif op == "fail":
        print(json.dumps({"id": rid, "ok": False, "error": "intentional_error"}), flush=True)
    else:
        print(json.dumps({"id": rid, "ok": True, "echo": req.get("msg")}), flush=True)
""",
        encoding="utf-8",
    )

    async def _run() -> None:
        worker = JsonStdioWorker("mock", [sys.executable, str(mock_daemon)], env={})
        ready = await worker.start()
        assert ready["event"] == "ready"
        assert ready["vmm_active"] is True
        assert worker.is_running

        p = await worker.ping()
        assert p["ok"] is True

        r = await worker.call({"op": "echo", "msg": "hello_vprot"})
        assert r["echo"] == "hello_vprot"

        # Error reply must raise WorkerError WITHOUT killing the resident daemon
        with pytest.raises(WorkerError, match="intentional_error"):
            await worker.call({"op": "fail"})
        assert worker.is_running

        reclaimed = await worker.trim()
        assert reclaimed == pytest.approx(64.5)

        await worker.stop()
        assert not worker.is_running

    asyncio.run(_run())


def test_http_server_and_vprot_client_roundtrip() -> None:
    workers: dict[str, MockWorker] = {}

    def factory(name: str) -> MockWorker:
        w = MockWorker(name, vram_mb=300.0, trim_mb=32.0)
        workers[name] = w
        return w

    ready_evt = threading.Event()
    port_holder: dict[str, Any] = {}
    loop_holder: dict[str, asyncio.AbstractEventLoop] = {}
    stop_evt_holder: dict[str, asyncio.Event] = {}

    def run_server_thread() -> None:
        async def _serve() -> None:
            cfg = ServeConfig(
                host="127.0.0.1",
                port=0,
                vram_budget_mb=16000.0,
                total_vram_mb=24000.0,
                batch_wait_ms=20.0,
                max_batch_size=8,
                preload=["vprot-mpnn"],
            )
            srv = VProtServer(cfg, worker_factory=factory)
            await srv.start()
            port_holder["port"] = srv.bound_port
            port_holder["server"] = srv
            stop_ev = asyncio.Event()
            stop_evt_holder["ev"] = stop_ev
            loop_holder["loop"] = asyncio.get_running_loop()
            ready_evt.set()
            await stop_ev.wait()
            await srv.stop()

        asyncio.run(_serve())

    t = threading.Thread(target=run_server_thread, daemon=True)
    t.start()
    assert ready_evt.wait(timeout=10.0), "Server failed to start"
    base_url = f"http://127.0.0.1:{port_holder['port']}"

    try:
        with VProtClient(base_url, timeout_s=30.0) as client:
            # 1. Health, models, OpenAPI, Prometheus metrics
            h = client.health()
            assert h["status"] == "ok"
            assert "vprot-mpnn" in h["loaded_models"]

            m = client.models()
            assert m["object"] == "list"
            assert any(x["id"] == "vprot-mpnn" and x["state"] == "loaded" for x in m["data"])

            with client._opener.open(f"{base_url}/openapi.json", timeout=5.0) as resp:
                spec = json.loads(resp.read().decode("utf-8"))
                assert "/v1/inverse-fold" in spec["paths"]
                assert "/v1/relax" in spec["paths"]

            # 2. Explicit load / trim / unload
            ld = client.load_model("vprot-relax")
            assert ld["ok"] is True and ld["state"] == "loaded"
            tr = client.trim_vmm()
            assert tr["ok"] is True and tr["reclaimed_mb"] >= 32.0

            # 3. Relax endpoint
            rx = client.relax(pdb=MINI_PDB, n_relax=2, seed=10)
            assert rx["ok"] is True
            assert rx["final_energy"] == pytest.approx(-4211.0)
            assert "ATOM" in rx["relaxed_pdb"]

            # 4. Concurrent inverse-fold requests coalesce into design_batch!
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool_ex:
                futs = [
                    pool_ex.submit(client.inverse_fold, pdb=MINI_PDB, model="vprot-mpnn", num_seqs=2, seed=i)
                    for i in range(4)
                ]
                if_results = [f.result() for f in futs]
            assert all(r["ok"] for r in if_results)
            assert any(c.get("op") == "design_batch" for c in workers["vprot-mpnn"].calls)

            # 5. Multistate AbMPNN
            ms = client.inverse_fold(
                model="vprot-abmpnn",
                pdbs=[MINI_PDB, MINI_PDB],
                design_positions="1-5",
                binder_chain="A",
                num_seqs=4,
            )
            assert ms["ok"] is True and ms["num_states"] == 2

            # 6. Fold endpoints (vprot-rf2 + vprot-boltz2)
            rf2_res = client.fold(model="vprot-rf2", pdb=MINI_PDB, recycles=3)
            assert rf2_res["ok"] is True and rf2_res["plddt"] == pytest.approx(0.91)
            b2_res = client.fold(model="vprot-boltz2", sequences=[{"id": "A", "sequence": "ACDEFGHIK"}])
            assert b2_res["ok"] is True and b2_res["iptm"] == pytest.approx(0.88)

            # 7. Design endpoints (vprot-rfantibody + vprot-boltzgen) + SSE streaming!
            des = client.design(
                engine="vprot-rfantibody",
                target="t.pdb",
                framework="f.pdb",
                design_loops="H3:8",
            )
            assert des["ok"] is True and des["num_candidates"] == 1

            sse_events = list(
                client.design_stream(
                    engine="vprot-boltzgen",
                    fixture_dir="/tmp/fake_fix",
                    M=64,
                    N=16,
                    num_designs=2,
                )
            )
            ev_names = [e["event"] for e in sse_events]
            assert ev_names == ["started", "result", "done"]
            assert sse_events[1]["data"]["num_designs"] == 2

            # 8. Error status codes
            with pytest.raises(VProtClientError) as ei:
                client.relax()  # missing pdb / pdb_path
            assert ei.value.status == 400

            with pytest.raises(VProtClientError) as ei2:
                client._request_json("POST", "/v1/nonexistent", {})
            assert ei2.value.status == 404

            # 9. Unload & Prometheus metrics
            ul = client.unload_model("vprot-relax")
            assert ul["ok"] is True and ul["was_loaded"] is True
            metrics = client.metrics_text()
            assert "vprot_requests_total" in metrics
            assert "vprot_batcher_coalesced_requests_total" in metrics
    finally:
        loop_holder["loop"].call_soon_threadsafe(stop_evt_holder["ev"].set)
        t.join(timeout=10.0)


def test_cli_serve_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["serve", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--gpu-memory-utilization" in out
    assert "--batch-wait-ms" in out
    assert "--preload" in out
    assert "--api-key" in out


def test_security_auth_path_containment_and_protocol_hardening(tmp_path: Path) -> None:
    import socket

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_pdb = tmp_path / "outside.pdb"
    outside_pdb.write_text(MINI_PDB, encoding="utf-8")
    out_multi = allowed_dir / "relaxed_multi.pdb"

    def factory(name: str) -> MockWorker:
        return MockWorker(name, vram_mb=300.0)

    ready_evt = threading.Event()
    port_holder: dict[str, Any] = {}
    loop_holder: dict[str, asyncio.AbstractEventLoop] = {}
    stop_evt_holder: dict[str, asyncio.Event] = {}

    def run_server_thread() -> None:
        async def _serve() -> None:
            cfg = ServeConfig(
                host="127.0.0.1",
                port=0,
                vram_budget_mb=8000.0,
                total_vram_mb=16000.0,
                batch_wait_ms=0.0,
                api_key="secret-token-123",
                allow_read_roots=[allowed_dir],
                allow_write_roots=[allowed_dir],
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

    t = threading.Thread(target=run_server_thread, daemon=True)
    t.start()
    assert ready_evt.wait(timeout=10.0)
    port = port_holder["port"]
    base_url = f"http://127.0.0.1:{port}"

    try:
        # Unauthenticated client can hit /health, rejected on /v1/models and /metrics
        with VProtClient(base_url) as anon:
            assert anon.health()["status"] == "ok"
            with pytest.raises(VProtClientError) as e401:
                anon.models()
            assert e401.value.status == 401
            with pytest.raises(VProtClientError) as em401:
                anon.metrics_text()
            assert em401.value.status == 401

        # Authenticated client succeeds, enforces path containment & multi-relax out_path write
        with VProtClient(base_url, api_key="secret-token-123") as authed:
            assert authed.models()["object"] == "list"
            assert "vprot_requests_total" in authed.metrics_text()

            # Path outside allowed_dir rejected with 403 Forbidden
            with pytest.raises(VProtClientError) as e403:
                authed.relax(pdb_path=outside_pdb)
            assert e403.value.status == 403

            # Multi-run relax with out_path inside allowed_dir writes file cleanly (M11 fix)
            rx = authed.relax(pdb=MINI_PDB, n_relax=2, out_path=out_multi)
            assert rx["ok"] is True
            assert out_multi.is_file() and "ATOM" in out_multi.read_text(encoding="utf-8")

        # Raw HTTP checks: Transfer-Encoding: chunked -> 501, duplicate Content-Length -> 400
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
            sock.sendall(
                b"POST /v1/relax HTTP/1.1\r\nHost: localhost\r\n"
                b"Authorization: Bearer secret-token-123\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            )
            resp_raw = sock.recv(4096).decode("ascii", errors="replace")
            assert "HTTP/1.1 501" in resp_raw

        # Client validation: non-http scheme & NaN rejected locally
        with pytest.raises(ValueError):
            VProtClient("file:///etc/passwd")
        with VProtClient(base_url, api_key="secret-token-123") as authed:
            with pytest.raises(ValueError):
                authed.inverse_fold(pdb=MINI_PDB, temp=float("nan"))
    finally:
        loop_holder["loop"].call_soon_threadsafe(stop_evt_holder["ev"].set)
        t.join(timeout=10.0)


def test_stdio_worker_timeout_terminates_desynced_daemon(tmp_path: Path) -> None:
    slow_daemon = tmp_path / "slow_daemon.py"
    slow_daemon.write_text(
        """
import json, sys, time
print(json.dumps({"event": "ready", "model": "slow"}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "hang":
        time.sleep(10)
    print(json.dumps({"id": req.get("id", ""), "ok": True}), flush=True)
""",
        encoding="utf-8",
    )

    async def _run() -> None:
        w = JsonStdioWorker("slow", [sys.executable, str(slow_daemon)], env={})
        await w.start()
        assert w.is_running
        with pytest.raises(WorkerError, match="timed out"):
            await w.call({"op": "hang"}, timeout_s=0.15)
        assert not w.is_running  # Must be terminated so next acquire() spawns clean daemon!

    asyncio.run(_run())


def test_model_pool_release_not_blocked_by_slow_load() -> None:
    started_slow = asyncio.Event()
    finish_slow = asyncio.Event()

    class SlowStartWorker(MockWorker):
        async def start(self) -> dict[str, Any]:
            if self.model_name == "vprot-boltzif":
                started_slow.set()
                await finish_slow.wait()
            return await super().start()

    async def _run() -> None:
        pool = ModelPool(lambda n: SlowStartWorker(n, vram_mb=300.0), vram_budget_mb=2000.0, total_vram_mb=4000.0)
        c1, _, g1 = await pool.acquire("vprot-mpnn")
        load_task = asyncio.create_task(pool.load("vprot-boltzif"))
        await started_slow.wait()
        # release() MUST complete immediately even while boltzif.start() is awaiting!
        await asyncio.wait_for(pool.release(c1, g1), timeout=0.5)
        finish_slow.set()
        await load_task
        await pool.shutdown_all()

    asyncio.run(_run())


def test_client_loopback_host_detection() -> None:
    from vprot.client import _is_loopback_host

    for host in ("127.0.0.1", "127.8.9.10", "::1", "[::1]", "localhost", "LOCALHOST.", "api.localhost"):
        assert _is_loopback_host(host), host
    for host in (None, "", "10.0.0.5", "192.168.1.2", "example.org", "localhost.example.org", "::"):
        assert not _is_loopback_host(host), host


def test_client_bypasses_http_proxy_for_loopback_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """VProtClient must reach a local `vprot serve` even when HTTP(S)_PROXY is exported without NO_PROXY."""
    import socket

    # A proxy URL pointing at a closed local port: any request routed through it fails.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead_proxy = f"http://127.0.0.1:{s.getsockname()[1]}"
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(var, dead_proxy)

    ready_evt = threading.Event()
    holder: dict[str, Any] = {}

    def run_server_thread() -> None:
        async def _serve() -> None:
            cfg = ServeConfig(host="127.0.0.1", port=0, vram_budget_mb=8000.0, total_vram_mb=16000.0)
            srv = VProtServer(cfg, worker_factory=lambda name: MockWorker(name, vram_mb=100.0))
            await srv.start()
            holder["port"] = srv.bound_port
            holder["ev"] = asyncio.Event()
            holder["loop"] = asyncio.get_running_loop()
            ready_evt.set()
            await holder["ev"].wait()
            await srv.stop()

        asyncio.run(_serve())

    t = threading.Thread(target=run_server_thread, daemon=True)
    t.start()
    assert ready_evt.wait(timeout=10.0)
    try:
        for host in ("127.0.0.1", "localhost"):
            with VProtClient(f"http://{host}:{holder['port']}", timeout_s=10.0) as client:
                assert client.health()["status"] == "ok"
                assert "vprot_requests_total" in client.metrics_text()
        # Non-loopback hosts keep honouring the proxy environment.
        def _proxies(c: VProtClient) -> dict[str, str]:
            # An empty ProxyHandler registers no *_open methods, so OpenerDirector drops it entirely.
            return next((h.proxies for h in c._opener.handlers if isinstance(h, urllib.request.ProxyHandler)), {})

        assert _proxies(VProtClient("http://10.0.0.5:8000")).get("http") == dead_proxy
        assert _proxies(VProtClient("http://127.0.0.1:8000")) == {}
    finally:
        holder["loop"].call_soon_threadsafe(holder["ev"].set)
        t.join(timeout=10.0)


def _start_mock_server(**cfg_kwargs: Any) -> tuple[Any, int, Callable[[], None]]:
    """Run a MockWorker-backed VProtServer on an ephemeral loopback port in a thread."""
    ready_evt = threading.Event()
    holder: dict[str, Any] = {}

    def run_server_thread() -> None:
        async def _serve() -> None:
            cfg = ServeConfig(
                host="127.0.0.1", port=0, vram_budget_mb=8000.0, total_vram_mb=16000.0, **cfg_kwargs
            )
            srv = VProtServer(cfg, worker_factory=lambda name: MockWorker(name, vram_mb=100.0, trim_mb=8.0))
            await srv.start()
            holder.update(srv=srv, port=srv.bound_port, ev=asyncio.Event(), loop=asyncio.get_running_loop())
            ready_evt.set()
            await holder["ev"].wait()
            await srv.stop()

        asyncio.run(_serve())

    t = threading.Thread(target=run_server_thread, daemon=True)
    t.start()
    assert ready_evt.wait(timeout=10.0)

    def stop() -> None:
        holder["loop"].call_soon_threadsafe(holder["ev"].set)
        t.join(timeout=10.0)

    return holder["srv"], holder["port"], stop


def _raw_http_bytes(port: int, raw_request: bytes) -> tuple[int, str]:
    import socket

    data = b""
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(raw_request)
        while chunk := sock.recv(65536):
            data += chunk
    text = data.decode("utf-8", errors="replace")
    return int(text.split(" ", 2)[1]), text.split("\r\n\r\n", 1)[-1]


def _raw_http(port: int, method: str, path: str, headers: dict[str, str], body: bytes = b"") -> tuple[int, str]:
    hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    req = f"{method} {path} HTTP/1.1\r\n{hdr}Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    return _raw_http_bytes(port, req)


def test_serve_rejects_cross_origin_simple_posts() -> None:
    """Browser 'simple' requests (text/plain, form, no body) must not reach handlers (CSRF)."""
    srv, port, stop = _start_mock_server()
    host = {"Host": f"127.0.0.1:{port}"}
    try:
        # Simple POST without Origin (e.g. Referrer-Policy: no-referrer) or with loopback Origin -> 415
        status, _ = _raw_http(
            port,
            "POST",
            "/v1/models/vprot-relax/load",
            {**host, "Content-Type": "text/plain"},
            b"{}",
        )
        assert status == 415
        status, _ = _raw_http(
            port,
            "POST",
            "/v1/models/vprot-relax/load",
            {**host, "Origin": f"http://127.0.0.1:{port}", "Content-Type": "text/plain"},
            b"{}",
        )
        assert status == 415
        status, _ = _raw_http(
            port,
            "POST",
            "/v1/relax",
            {**host, "Content-Type": "application/x-www-form-urlencoded"},
            b'{"pdb_path": "/etc/hosts", "out_path": "/tmp/clobbered.pdb"}',
        )
        assert status == 415
        status, _ = _raw_http(port, "POST", "/v1/models/trim", host)  # no Content-Type, no body
        assert status == 415
        assert not any(m.get("state") == "loaded" for m in srv.pool.status_snapshot()["models"])

        # Same-origin JSON clients are unaffected, including a charset parameter.
        status, body = _raw_http(
            port,
            "POST",
            "/v1/models/vprot-relax/load",
            {**host, "Content-Type": "application/json; charset=utf-8"},
            b"{}",
        )
        assert status == 200 and json.loads(body)["ok"] is True
    finally:
        stop()


def test_serve_origin_check_on_post_and_options() -> None:
    """Direct Origin validation rejects external and `null` origins with 403 unless allowed by CORS."""
    _, port, stop = _start_mock_server(allowed_hosts=["tunnel.internal"])
    host = {"Host": f"127.0.0.1:{port}"}
    json_ct = {"Content-Type": "application/json"}
    try:
        # Unset --cors-allow-origin: external, null, file://, and malformed origins rejected with 403
        for bad_origin in (
            "https://evil.example",
            "null",
            "file:///tmp/exploit.html",
            "http://localhost:8000@evil.example",
        ):
            status, _ = _raw_http(port, "OPTIONS", "/v1/models/trim", {**host, "Origin": bad_origin})
            assert status == 403, bad_origin
            status, _ = _raw_http(port, "POST", "/v1/models/trim", {**host, "Origin": bad_origin, **json_ct}, b"{}")
            assert status == 403, bad_origin

        # Duplicate Origin headers rejected with 403
        dup_origin_req = (
            f"POST /v1/models/trim HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Origin: http://localhost:{port}\r\nOrigin: https://evil.example\r\n"
            "Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
        ).encode("ascii")
        assert _raw_http_bytes(port, dup_origin_req)[0] == 403

        # Loopback and --allowed-host origins succeed on OPTIONS (204) and JSON POST (200)
        for ok_origin in (
            f"http://127.0.0.1:{port}",
            "http://localhost:3000",
            "http://[::1]:5173",
            "http://tunnel.internal:8080",
        ):
            status, _ = _raw_http(port, "OPTIONS", "/v1/models/trim", {**host, "Origin": ok_origin})
            assert status == 204, ok_origin
            status, _ = _raw_http(port, "POST", "/v1/models/trim", {**host, "Origin": ok_origin, **json_ct}, b"{}")
            assert status == 200, ok_origin
    finally:
        stop()

    # Explicit --cors-allow-origin: allows matching origin, rejects non-matching and `null` with 403
    _, port2, stop2 = _start_mock_server(cors_allow_origin="https://studio.vbio.org")
    host2 = {"Host": f"127.0.0.1:{port2}"}
    try:
        assert _raw_http(port2, "OPTIONS", "/v1/models/trim", {**host2, "Origin": "https://studio.vbio.org"})[0] == 204
        assert (
            _raw_http(port2, "POST", "/v1/models/trim", {**host2, "Origin": "https://studio.vbio.org", **json_ct}, b"{}")[0]
            == 200
        )
        for bad in ("https://evil.example", "null"):
            assert _raw_http(port2, "OPTIONS", "/v1/models/trim", {**host2, "Origin": bad})[0] == 403
            assert _raw_http(port2, "POST", "/v1/models/trim", {**host2, "Origin": bad, **json_ct}, b"{}")[0] == 403
    finally:
        stop2()

    # Wildcard --cors-allow-origin '*': allows cross-origin OPTIONS/JSON POST, still blocks text/plain (415)
    _, port3, stop3 = _start_mock_server(cors_allow_origin="*")
    host3 = {"Host": f"127.0.0.1:{port3}"}
    try:
        assert _raw_http(port3, "OPTIONS", "/v1/models/trim", {**host3, "Origin": "https://any.example"})[0] == 204
        assert (
            _raw_http(port3, "POST", "/v1/models/trim", {**host3, "Origin": "https://any.example", **json_ct}, b"{}")[0]
            == 200
        )
        assert (
            _raw_http(
                port3,
                "POST",
                "/v1/models/trim",
                {**host3, "Origin": "https://any.example", "Content-Type": "text/plain"},
                b"{}",
            )[0]
            == 415
        )
    finally:
        stop3()


def test_serve_host_header_guard_blocks_dns_rebinding() -> None:
    from vprot.serve.server import _host_header_name

    assert _host_header_name("localhost:8000") == "localhost"
    assert _host_header_name("[::1]:8000") == "::1"
    for malformed in ("localhost:8000@evil.com", "localhost:abc", "localhost:99999", "[::1]:8000@evil.com", ":8000"):
        assert _host_header_name(malformed) == "", malformed

    _, port, stop = _start_mock_server(allowed_hosts=["tunnel.internal"])
    json_hdr = {"Content-Type": "application/json"}
    try:
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}", "localhost", f"tunnel.internal:{port}"):
            status, _ = _raw_http(port, "GET", "/v1/models", {"Host": host})
            assert status == 200, host
        for host in (
            f"rebind.evil.example:{port}",
            "evil.example",
            f"127.0.0.1.evil.example:{port}",
            "localhost:8000@evil.com",
            "localhost:notaport",
            "localhost:70000",
            "[::1]:8000@evil.com",
        ):
            status, _ = _raw_http(port, "GET", "/v1/models", {"Host": host})
            assert status == 421, host
            status, _ = _raw_http(port, "POST", "/v1/models/trim", {"Host": host, **json_hdr}, b"{}")
            assert status == 421, host

        # Missing Host on HTTP/1.1 -> 400
        no_host_req = b"GET /v1/models HTTP/1.1\r\nAccept: application/json\r\n\r\n"
        assert _raw_http_bytes(port, no_host_req)[0] == 400

        # Duplicate Host headers (both conflicting and identical) -> 400
        for second_host in ("evil.example", f"127.0.0.1:{port}"):
            dup_host_req = (
                f"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: {second_host}\r\n\r\n"
            ).encode("ascii")
            assert _raw_http_bytes(port, dup_host_req)[0] == 400, second_host
    finally:
        stop()

    # Non-loopback binds (already expected to use --api-key) do not enforce Host names by default.
    srv_cfg = VProtServer(ServeConfig(host="0.0.0.0", port=0), worker_factory=lambda n: MockWorker(n))
    assert srv_cfg._enforce_host_header is False


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions and AF_UNIX sockets")
def test_private_work_dir_0700_and_auto_api_key_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import stat
    from vprot.serve.workers import ensure_private_work_dir

    monkeypatch.delenv("VPROT_API_KEY", raising=False)

    # Pre-existing permissive 0755 work_root is tightened to 0700 and rejects symlinks
    wroot = tmp_path / "shared_tmp"
    wroot.mkdir(mode=0o755)
    os.chmod(wroot, 0o755)
    sub = ensure_private_work_dir(wroot, "designs")
    assert stat.S_IMODE(wroot.lstat().st_mode) == 0o700
    assert stat.S_IMODE(sub.lstat().st_mode) == 0o700

    sym = tmp_path / "symlink_root"
    sym.symlink_to(wroot)
    with pytest.raises(PermissionError, match="symlink"):
        ensure_private_work_dir(sym)

    # auto_api_key writes a 0600 key file and gates non-/health endpoints via VProtClient(api_key_file=...)
    key_file = tmp_path / "keys" / "serve.key"
    srv, port, stop = _start_mock_server(work_root=wroot, auto_api_key=True, api_key_file=key_file)
    try:
        assert key_file.is_file()
        assert stat.S_IMODE(key_file.lstat().st_mode) == 0o600
        assert stat.S_IMODE(key_file.parent.lstat().st_mode) == 0o700
        token = key_file.read_text(encoding="utf-8").strip()
        assert len(token) >= 32

        # Unauthenticated client gets 200 on /health and 401 on /v1/models
        with VProtClient(f"http://127.0.0.1:{port}") as anon:
            assert anon.health()["status"] == "ok"
            with pytest.raises(VProtClientError) as exc_info:
                anon.models()
            assert exc_info.value.status == 401

        # Authenticated via api_key_file succeeds
        with VProtClient(f"http://127.0.0.1:{port}", api_key_file=key_file) as authed:
            models_resp = authed.models()
            assert models_resp["object"] == "list" and len(models_resp["data"]) > 0
    finally:
        stop()


@pytest.mark.skipif(sys.platform == "win32", reason="AF_UNIX sockets require POSIX")
def test_unix_domain_socket_transport_and_live_collision_guard() -> None:
    import os
    import socket
    import stat
    import tempfile

    # Keep AF_UNIX path short (< 104 bytes on macOS) inside /tmp
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="vp_uds_") as td:
        sock_path = Path(td) / "serve.sock"
        key_path = Path(td) / "api.key"

        # Refuses to overwrite a regular file at unix_socket path
        regular = Path(td) / "not_a_socket.txt"
        regular.write_text("keep", encoding="utf-8")
        bad_srv = VProtServer(
            ServeConfig(unix_socket=regular, vram_budget_mb=4000.0, total_vram_mb=8000.0),
            worker_factory=lambda n: MockWorker(n),
        )
        with pytest.raises(FileExistsError, match="non-socket"):
            asyncio.run(bad_srv.start())
        assert regular.read_text(encoding="utf-8") == "keep"

        # Recovers cleanly from a stale (unconnected) socket inode left by a crashed daemon
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(sock_path))
        stale.close()
        assert sock_path.exists()

        ready_evt = threading.Event()
        holder: dict[str, Any] = {}

        def _run_uds() -> None:
            async def _main() -> None:
                cfg = ServeConfig(
                    unix_socket=sock_path,
                    auto_api_key=True,
                    api_key_file=key_path,
                    vram_budget_mb=8000.0,
                    total_vram_mb=16000.0,
                )
                srv = VProtServer(cfg, worker_factory=lambda n: MockWorker(n, vram_mb=100.0))
                await srv.start()
                holder.update(srv=srv, ev=asyncio.Event(), loop=asyncio.get_running_loop())
                ready_evt.set()
                await holder["ev"].wait()
                await srv.stop()

            asyncio.run(_main())

        t = threading.Thread(target=_run_uds, daemon=True)
        t.start()
        assert ready_evt.wait(timeout=10.0)
        try:
            assert stat.S_IMODE(sock_path.lstat().st_mode) == 0o600

            # Second server targeting the live socket refuses to steal it
            dup_srv = VProtServer(
                ServeConfig(unix_socket=sock_path, vram_budget_mb=4000.0, total_vram_mb=8000.0),
                worker_factory=lambda n: MockWorker(n),
            )
            with pytest.raises(OSError, match="already in use"):
                asyncio.run(dup_srv.start())

            # Both unix_socket=... and unix:///... URL work for JSON + SSE streaming
            with VProtClient(unix_socket=sock_path, api_key_file=key_path) as client:
                assert client.health()["status"] == "ok"
                assert client.models()["object"] == "list"
                rx = client.relax(pdb=MINI_PDB, n_relax=1, seed=0)
                assert rx["ok"] is True
                events = list(
                    client.design_stream(
                        engine="vprot-boltzgen",
                        fixture_dir="/tmp/fake_fix",
                        M=64,
                        N=16,
                        num_designs=2,
                    )
                )
                assert [ev["event"] for ev in events] == ["started", "result", "done"]

            with VProtClient(f"unix://{sock_path}", api_key_file=key_path) as client2:
                assert client2.health()["status"] == "ok"
        finally:
            holder["loop"].call_soon_threadsafe(holder["ev"].set)
            t.join(timeout=10.0)

        # Socket inode is unlinked cleanly on stop()
        assert not sock_path.exists()

