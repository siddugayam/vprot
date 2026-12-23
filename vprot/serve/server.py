"""Zero-dependency async HTTP/1.1 + SSE serving daemon for `vprot serve`."""
from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import os
import re
import secrets
import signal
import socket
import stat
import tempfile
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from vprot import __version__
from vprot.runtime import detect_gpus
from vprot.serve.batcher import (
    DEFAULT_L_BUCKETS,
    LengthBucketedBatcher,
    estimate_pdb_length,
    estimate_sequences_length,
)
from vprot.serve.vram_manager import ModelPool, VramBudgetError, resolve_model_name
from vprot.serve.workers import (
    CF_AF3_MODEL_DIALECTS,
    WorkerError,
    build_default_worker_factory,
    ensure_private_work_dir,
)

_UMASK_LOCK = threading.Lock()

_SEQUENCE_FOLD_MODELS: frozenset[str] = frozenset(
    (*CF_AF3_MODEL_DIALECTS.keys(), "vprot-af2", "vprot-esmfold2")
)
_PLM_MODELS: frozenset[str] = frozenset({"vprot-esmc", "vprot-progen2"})
_INVERSE_FOLD_MODELS: frozenset[str] = frozenset(
    {
        "vprot-mpnn",
        "vprot-solublempnn",
        "vprot-abmpnn",
        "vprot-boltzif",
        "vprot-esm-if1",
        "vprot-caliby",
    }
)

_MAX_HEADER_BYTES = 64 * 1024
_MAX_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB for large multi-chain complexes
_CONTENT_LEN_RE = re.compile(r"^[0-9]+$")
_DRAIN_TIMEOUT_S = 30.0

_STATUS_TEXT = {
    200: "OK",
    204: "No Content",
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    408: "Request Timeout",
    413: "Payload Too Large",
    415: "Unsupported Media Type",
    421: "Misdirected Request",
    422: "Unprocessable Entity",
    500: "Internal Server Error",
    501: "Not Implemented",
    503: "Service Unavailable",
}

# Explicit allowlist of kwargs permitted to reach vprot.hub.run() via HTTP /v1/design
_HUB_DESIGN_ALLOWED_KWARGS: frozenset[str] = frozenset(
    {
        "target",
        "targets",
        "framework",
        "design_loops",
        "hotspots",
        "forced_lengths",
        "num_designs",
        "seqs_per_design",
        "steps",
        "recycles",
        "temp",
        "seed",
        "preset",
        "target_chain",
        "framework_chain",
        "binder_chain",
        "cdr_lengths",
        "fw_lengths",
        "logits_steps",
        "softmax_steps",
        "search_steps",
        "ablm_model",
        "grad_merge_method",
        "multi_grad_merge_method",
        "max_mpnn_sequences",
        "refold_backend",
        "relax",
        "n_relax",
        "compute_amber_dE",
        "batch_size",
        "greedy",
        "refold",
        "refold_seeds",
        "M",
        "N",
        "S_msa",
        "fixture",
        "yaml_path",
        "settings",
    }
)


def _reject_nan_constant(tok: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {tok!r}")


_LOOPBACK_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})


def _is_loopback_host(host: str | None) -> bool:
    """True for `localhost`-style names and any 127.0.0.0/8 or ::1 literal."""
    if not host:
        return False
    h = host.strip("[]").rstrip(".").lower()
    if h in _LOOPBACK_NAMES or h.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _host_header_name(value: str) -> str:
    """Extract and validate the lowercase host from an HTTP `Host` header (`[::1]:8000` -> `::1`).

    Returns `""` on malformed syntax (userinfo `@`, path characters, whitespace, bad IPv6 brackets,
    or a non-numeric / out-of-range `:port` suffix) so callers fail closed.
    """
    v = value.strip()
    if not v or any(ch in v for ch in ("@", "/", "\\", "?", "#", " ", "\t")):
        return ""
    if v.startswith("["):
        if "]" not in v:
            return ""
        host_part, rest = v[1:].split("]", 1)
        try:
            ipaddress.IPv6Address(host_part)
        except ValueError:
            return ""
        if rest:
            if not rest.startswith(":"):
                return ""
            port_str = rest[1:]
            if not port_str or not port_str.isascii() or not port_str.isdigit() or int(port_str) > 65535:
                return ""
        return host_part.lower()
    if "]" in v:
        return ""
    if ":" in v:
        if v.count(":") != 1:
            return ""
        host_part, port_str = v.split(":", 1)
        if not host_part or not port_str or not port_str.isascii() or not port_str.isdigit() or int(port_str) > 65535:
            return ""
        v = host_part
    return v.rstrip(".").lower()


def _normalize_allowed_host(value: str) -> str:
    v = value.strip()
    if not v:
        return ""
    try:
        return str(ipaddress.IPv6Address(v)).lower()
    except ValueError:
        return _host_header_name(v)


def _escape_prom_label(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


@dataclass
class ServeConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    gpu_memory_utilization: float = 0.85
    vram_budget_mb: float | None = None
    total_vram_mb: float | None = None
    batch_wait_ms: float = 15.0
    max_batch_size: int = 16
    preload: list[str] = field(default_factory=list)
    weights_dir: Path | None = None
    precision: str = "fast"
    work_root: Path | None = None
    request_timeout_s: float = 600.0
    api_key: str | None = None
    api_key_file: Path | None = None
    auto_api_key: bool = False
    unix_socket: Path | None = None
    allow_read_roots: list[Path] = field(default_factory=list)
    allow_write_roots: list[Path] = field(default_factory=list)
    cors_allow_origin: str | None = None
    max_connections: int = 128
    # Extra `Host` header names accepted when bound to loopback (e.g. an SSH-tunnel alias or
    # reverse-proxy name). Loopback names are always accepted. Guards against DNS rebinding.
    allowed_hosts: list[str] = field(default_factory=list)


def _build_openapi_spec() -> dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "vProt Serving API",
            "version": __version__,
            "description": "High-throughput resident GPU inference & design server for protein foundation models.",
        },
        "paths": {
            "/health": {"get": {"summary": "Liveness, GPU VRAM, resident models, and batcher stats"}},
            "/metrics": {"get": {"summary": "Prometheus text telemetry"}},
            "/v1/models": {"get": {"summary": "List available and resident models"}},
            "/v1/models/{model}/load": {"post": {"summary": "Preload a resident GPU model daemon"}},
            "/v1/models/{model}/unload": {"post": {"summary": "Unload a resident GPU model daemon"}},
            "/v1/models/trim": {"post": {"summary": "Trim VMM physical scratch pages across idle daemons"}},
            "/v1/relax": {"post": {"summary": "vprot-relax native Amber99SB GPU relaxation + optional interface scoring"}},
            "/v1/inverse-fold": {
                "post": {
                    "summary": (
                        "Inverse folding & scoring via vprot-mpnn, vprot-solublempnn, vprot-abmpnn, "
                        "vprot-boltzif, vprot-esm-if1, or vprot-caliby"
                    )
                }
            },
            "/v1/fold": {
                "post": {
                    "summary": (
                        "Structure prediction via resident vprot-rf2, vprot-af2ig, vprot-af2, vprot-esmfold2, "
                        "vprot-atlasfold, or any cf-af3 dialect (vprot-boltz2, vprot-af3, vprot-openfold3, "
                        "vprot-chai1, vprot-protenix2, vprot-rf3, vprot-openbind0, vprot-opendde, "
                        "vprot-opendde2, vprot-intellifold2, vprot-mol1, vprot-helico)"
                    )
                }
            },
            "/v1/embed": {
                "post": {
                    "summary": (
                        "Protein language model embeddings, log-likelihood scoring, and generation "
                        "via resident vprot-esmc or vprot-progen2"
                    )
                }
            },
            "/v1/design": {
                "post": {
                    "summary": (
                        "Binder & backbone design via vprot-rfantibody, vprot-rfdiff1, vprot-rfd3, "
                        "vprot-pxdesign, vprot-genie3, vprot-complexa, vprot-ef2inv, vprot-mosaic, "
                        "vprot-boltzgen, vprot-bindcraft2, vprot-germinal, or vprot-germinal-multi"
                    )
                }
            },
        },
    }


def _write_private_key_file(key_path: Path, token: str) -> Path:
    """Atomically write `token` to `key_path` with mode 0600 inside a private parent directory."""
    target = Path(key_path).expanduser()
    if os.name != "nt" and target.is_symlink():
        raise PermissionError(f"Refusing symlinked api_key_file: {target}")
    parent = target.parent
    if not parent.exists():
        parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if os.name != "nt":
            os.chmod(parent, 0o700)
    tmp_path = parent / f".{target.name}.{uuid.uuid4().hex[:10]}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        if os.name != "nt":
            os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
        os.replace(tmp_path, target)
        if os.name != "nt":
            os.chmod(target, 0o600)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _resolve_server_api_key(config: ServeConfig) -> tuple[str | None, Path | None]:
    """Resolve active Bearer token and optional on-disk key file from `ServeConfig` and environment."""
    if config.auto_api_key and config.api_key:
        raise ValueError("Cannot combine api_key and auto_api_key")
    if config.api_key and config.api_key_file is not None:
        raise ValueError("Pass either api_key or api_key_file, not both (or combine auto_api_key with api_key_file)")

    if config.auto_api_key:
        token = secrets.token_urlsafe(32)
        key_dest = (
            Path(config.api_key_file).expanduser()
            if config.api_key_file is not None
            else (ensure_private_work_dir(config.work_root) / "api.key")
        )
        written = _write_private_key_file(key_dest, token)
        return token, written

    if config.api_key:
        return config.api_key, None

    if config.api_key_file is not None:
        kp = Path(config.api_key_file).expanduser()
        if not kp.is_file():
            raise FileNotFoundError(f"api_key_file does not exist: {kp}")
        tok = kp.read_text(encoding="utf-8").strip()
        if not tok:
            raise ValueError(f"api_key_file is empty: {kp}")
        return tok, kp

    env_tok = os.environ.get("VPROT_API_KEY", "").strip()
    return (env_tok or None), None


class _PathPolicyError(PermissionError):
    """Raised when a client-supplied path violates configured filesystem containment roots."""


class VProtServer:
    """Async multi-model resident GPU inference server with length-bucketed batching and SSE."""

    def __init__(
        self,
        config: ServeConfig | None = None,
        *,
        worker_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.config = config or ServeConfig()
        factory = worker_factory or build_default_worker_factory(
            weights_dir=self.config.weights_dir,
            precision=self.config.precision,
            work_root=self.config.work_root,
        )
        self.pool = ModelPool(
            factory,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            total_vram_mb=self.config.total_vram_mb,
            vram_budget_mb=self.config.vram_budget_mb,
        )
        self.batcher = LengthBucketedBatcher(
            self._execute_batch,
            batch_wait_ms=self.config.batch_wait_ms,
            max_batch_size=self.config.max_batch_size,
            buckets=DEFAULT_L_BUCKETS,
        )
        self._server: asyncio.AbstractServer | None = None
        self._conn_sem = asyncio.Semaphore(max(1, int(self.config.max_connections)))
        self._gpu_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])
        self._api_key, self.api_key_path = _resolve_server_api_key(self.config)
        self.bound_host: str = self.config.host
        self.bound_port: int = self.config.port
        self.bound_unix_socket: Path | None = None
        self.started_at: float = 0.0
        self._req_total: int = 0
        self._err_total: int = 0
        self._endpoint_counts: dict[str, int] = {}
        self._endpoint_latency_ms: dict[str, float] = {}

        self._read_roots = [Path(r).resolve() for r in self.config.allow_read_roots]
        self._write_roots = [Path(r).resolve() for r in self.config.allow_write_roots]
        self._enforce_host_header = (
            (self.config.unix_socket is not None)
            or _is_loopback_host(self.config.host)
            or bool(self.config.allowed_hosts)
        )
        self._allowed_host_names = {n for h in self.config.allowed_hosts if (n := _normalize_allowed_host(h))}

    def _is_origin_allowed(self, origin_hdr: str) -> bool:
        """Defense-in-depth `Origin` validation for `POST` and `OPTIONS` requests."""
        origin = origin_hdr.strip()
        if not origin:
            return False
        cors_cfg = (self.config.cors_allow_origin or "").strip()
        if cors_cfg:
            if cors_cfg == "*":
                return True
            return origin.lower() != "null" and origin == cors_cfg.rstrip("/")
        if origin.lower() == "null":
            return False
        parsed_origin = urllib.parse.urlsplit(origin)
        if parsed_origin.scheme.lower() not in ("http", "https"):
            return False
        if parsed_origin.path or parsed_origin.query or parsed_origin.fragment:
            return False
        hname = _host_header_name(parsed_origin.netloc)
        if not hname:
            return False
        return _is_loopback_host(hname) or hname in self._allowed_host_names

    def _validate_read_path(self, raw: str | Path, label: str) -> str:
        s = str(raw)
        if "\x00" in s:
            raise ValueError(f"Invalid NUL byte in {label}")
        if not self._read_roots:
            return s
        resolved = Path(s).resolve()
        for root in self._read_roots:
            try:
                resolved.relative_to(root)
                return str(resolved)
            except ValueError:
                continue
        raise _PathPolicyError(f"{label} {s!r} is outside allowed read roots")

    def _validate_write_path(self, raw: str | Path, label: str) -> str:
        s = str(raw)
        if "\x00" in s:
            raise ValueError(f"Invalid NUL byte in {label}")
        if not self._write_roots:
            return s
        resolved = Path(s).resolve()
        for root in self._write_roots:
            try:
                resolved.relative_to(root)
                return str(resolved)
            except ValueError:
                continue
        raise _PathPolicyError(f"{label} {s!r} is outside allowed write roots")

    async def start(self) -> None:
        self.started_at = time.time()
        try:
            for m in self.config.preload:
                m_clean = m.strip()
                if m_clean:
                    await self.pool.load(m_clean)

            if self.config.unix_socket is not None:
                if not hasattr(asyncio, "start_unix_server") or not hasattr(socket, "AF_UNIX"):
                    raise RuntimeError("Unix domain sockets are not supported on this platform")
                sock_path = Path(self.config.unix_socket).expanduser()
                if not sock_path.parent.exists():
                    sock_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                    if os.name != "nt":
                        os.chmod(sock_path.parent, 0o700)
                if sock_path.exists() or sock_path.is_symlink():
                    st = sock_path.lstat()
                    if not stat.S_ISSOCK(st.st_mode):
                        raise FileExistsError(f"Refusing to overwrite non-socket file at unix_socket={sock_path}")
                    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        probe.settimeout(0.5)
                        probe.connect(str(sock_path))
                    except ConnectionRefusedError:
                        sock_path.unlink(missing_ok=True)
                    except FileNotFoundError:
                        pass
                    else:
                        raise OSError(f"Unix socket {sock_path} is already in use by a running server")
                    finally:
                        probe.close()

                raw_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    with _UMASK_LOCK:
                        old_umask = os.umask(0o177)
                        try:
                            raw_sock.bind(str(sock_path))
                        except OSError as exc:
                            if "AF_UNIX path too long" in str(exc):
                                raise OSError(
                                    f"Unix socket path {str(sock_path)!r} exceeds OS AF_UNIX length limit; "
                                    "choose a shorter path such as /tmp/vprot-$UID/serve.sock"
                                ) from exc
                            raise
                        finally:
                            os.umask(old_umask)
                    if os.name != "nt":
                        os.chmod(sock_path, 0o600)
                    raw_sock.listen(max(128, int(self.config.max_connections)))
                    raw_sock.setblocking(False)
                    self._server = await asyncio.start_unix_server(self._handle_connection, sock=raw_sock)
                    self.bound_unix_socket = sock_path
                    self.bound_host = f"unix:{sock_path}"
                    self.bound_port = 0
                except BaseException:
                    raw_sock.close()
                    if self.bound_unix_socket is None:
                        try:
                            if sock_path.exists() and stat.S_ISSOCK(sock_path.lstat().st_mode):
                                sock_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    raise
            else:
                self._server = await asyncio.start_server(
                    self._handle_connection,
                    host=self.config.host,
                    port=self.config.port,
                )
                socks = self._server.sockets
                if socks:
                    addr = socks[0].getsockname()
                    self.bound_host = str(addr[0])
                    self.bound_port = int(addr[1])
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self.bound_unix_socket is not None:
            sock_p = self.bound_unix_socket
            self.bound_unix_socket = None
            try:
                if sock_p.exists() and stat.S_ISSOCK(sock_p.lstat().st_mode):
                    sock_p.unlink(missing_ok=True)
            except OSError:
                pass
        await self.batcher.shutdown()
        await self.pool.shutdown_all()

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        stop_ev = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_ev.set)
            except NotImplementedError:
                pass
        endpoint_str = (
            f"unix://{self.bound_unix_socket}"
            if self.bound_unix_socket is not None
            else f"http://{self.bound_host}:{self.bound_port}"
        )
        key_note = f", api_key_file={self.api_key_path}" if self.api_key_path is not None else ""
        print(
            f"[vprot serve] Listening on {endpoint_str} "
            f"(budget={self.pool.vram_budget_mb:.0f}/{self.pool.total_vram_mb:.0f} MiB, "
            f"batch_wait={self.config.batch_wait_ms:.0f}ms, max_batch={self.config.max_batch_size}{key_note})",
            flush=True,
        )
        try:
            await stop_ev.wait()
        finally:
            await self.stop()

    async def _execute_batch(
        self,
        model_name: str,
        op: str,
        l_bucket: int,
        payloads: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Dispatch a coalesced `(model, op, L_bucket)` batch onto a resident GPU daemon."""
        canonical, worker, gen = await self.pool.acquire(model_name)
        try:
            if len(payloads) > 1 and canonical in ("vprot-mpnn", "vprot-solublempnn", "vprot-abmpnn") and op == "design":
                batch_req = {"op": "design_batch", "items": payloads}
                resp = await worker.call(batch_req, timeout_s=self.config.request_timeout_s)
                results = resp.get("results")
                if not isinstance(results, list) or len(results) != len(payloads):
                    raise WorkerError(f"Malformed design_batch reply from {canonical}")
                for r in results:
                    r.setdefault("model", canonical)
                    r.setdefault("l_bucket", l_bucket)
                    r.setdefault("coalesced_batch_size", len(payloads))
                return results

            out: list[dict[str, Any]] = []
            for p in payloads:
                req = dict(p)
                req.setdefault("op", op)
                r = await worker.call(req, timeout_s=self.config.request_timeout_s)
                r.setdefault("model", canonical)
                r.setdefault("l_bucket", l_bucket)
                r.setdefault("coalesced_batch_size", len(payloads))
                out.append(r)
            return out
        finally:
            await self.pool.release(canonical, generation=gen, count_request=True)

    # ------------------------------------------------------------------
    # Endpoint handlers
    # ------------------------------------------------------------------
    async def handle_relax(self, body: dict[str, Any]) -> dict[str, Any]:
        pdb_text = body.get("pdb")
        pdb_path = body.get("pdb_path")
        if not pdb_text and not pdb_path:
            raise ValueError("POST /v1/relax requires 'pdb' (inline text) or 'pdb_path'")
        if pdb_path:
            pdb_path = self._validate_read_path(pdb_path, "pdb_path")

        out_path = body.get("out_path")
        if out_path:
            out_path = self._validate_write_path(out_path, "out_path")

        n_relax = int(body.get("n_relax", 1))
        if n_relax < 1 or n_relax > 16:
            raise ValueError("n_relax must be in [1, 16]")
        base_seed = int(body.get("seed", 0))
        want_score = bool(body.get("score", False))
        # Ensure relaxed PDB is returned whenever needed for multi-run out_path write or scoring
        need_inline_pdb = bool(body.get("return_pdb", want_score or not out_path))
        if (n_relax > 1 and out_path) or (want_score and not out_path):
            need_inline_pdb = True

        length = await asyncio.to_thread(estimate_pdb_length, pdb_text=pdb_text, pdb_path=pdb_path)

        best_resp: dict[str, Any] | None = None
        for r_idx in range(n_relax):
            req: dict[str, Any] = {
                "op": "relax",
                "seed": base_seed + r_idx,
                "max_outer": int(body.get("max_outer", 3)),
                "max_iterations": int(body.get("max_iterations", 0)),
                "tolerance": float(body.get("tolerance", 9.99976)),
                "return_pdb": need_inline_pdb,
            }
            if pdb_text:
                req["pdb"] = str(pdb_text)
            else:
                req["pdb_path"] = str(pdb_path)
            if out_path and n_relax == 1:
                req["out_path"] = str(out_path)
            resp = await self.batcher.submit("vprot-relax", "relax", req, length=length, coalesce=False)
            if best_resp is None or float(resp.get("final_energy", 1e30)) < float(best_resp.get("final_energy", 1e30)):
                best_resp = resp

        assert best_resp is not None
        if out_path and n_relax > 1:
            if not best_resp.get("relaxed_pdb"):
                raise RuntimeError("Internal error: missing relaxed_pdb for multi-run out_path write")
            await asyncio.to_thread(Path(out_path).write_text, str(best_resp["relaxed_pdb"]), encoding="utf-8")
            best_resp["out_path"] = str(out_path)

        if want_score:
            from vprot.design.relax.biophysics import score_interface_pyrosetta_free

            target_chain = str(body.get("target_chain", "A"))
            binder_chain = str(body.get("binder_chain", "B"))
            if out_path and Path(out_path).is_file():
                score_pdb_path = Path(out_path)
                cleanup = False
            else:
                wroot = ensure_private_work_dir(self.config.work_root)

                def _write_tmp(txt: str) -> Path:
                    tf = tempfile.NamedTemporaryFile(
                        mode="w", suffix=".pdb", dir=str(wroot), delete=False, encoding="utf-8"
                    )
                    tf.write(txt)
                    tf.close()
                    return Path(tf.name)

                score_pdb_path = await asyncio.to_thread(_write_tmp, str(best_resp.get("relaxed_pdb", "")))
                cleanup = True
            try:
                scores = await asyncio.to_thread(
                    score_interface_pyrosetta_free,
                    score_pdb_path,
                    target_chain=target_chain,
                    binder_chain=binder_chain,
                    relax=False,
                    compute_amber_dE=bool(body.get("amber_de", False)),
                )
                best_resp["biophysics"] = scores
            finally:
                if cleanup:
                    score_pdb_path.unlink(missing_ok=True)

        return best_resp

    async def handle_inverse_fold(self, body: dict[str, Any]) -> dict[str, Any]:
        model_raw = str(body.get("model", "vprot-mpnn"))
        canonical = resolve_model_name(model_raw)
        if canonical not in _INVERSE_FOLD_MODELS:
            raise ValueError(f"Unsupported inverse-fold model: {model_raw!r}")

        num_seqs = int(body.get("num_seqs", body.get("B", 1)))
        if num_seqs < 1 or num_seqs > 512:
            raise ValueError("num_seqs must be in [1, 512]")

        if canonical in ("vprot-esm-if1", "vprot-caliby"):
            op = str(body.get("op", "design")).strip().lower()
            if op not in ("design", "score"):
                raise ValueError(f"{canonical} supports op='design' or op='score', got {op!r}")

            pdb_text = body.get("pdb")
            pdb_path = body.get("pdb_path")
            pdbs = body.get("pdbs")
            if canonical == "vprot-caliby" and pdbs:
                if not isinstance(pdbs, list) or not pdbs or len(pdbs) > 32:
                    raise ValueError("vprot-caliby ensemble requires 'pdbs' list with 1..32 entries")
                validated_pdbs: list[str] = []
                for p in pdbs:
                    ps = str(p)
                    if "\n" not in ps:
                        ps = self._validate_read_path(ps, "pdbs[]")
                    validated_pdbs.append(ps)
                first = validated_pdbs[0]
                length = await asyncio.to_thread(
                    estimate_pdb_length,
                    pdb_text=first if "\n" in first else None,
                    pdb_path=None if "\n" in first else first,
                )
                req: dict[str, Any] = {"op": op, "pdbs": validated_pdbs}
            else:
                if not pdb_text and not pdb_path:
                    raise ValueError(f"POST /v1/inverse-fold with {canonical} requires 'pdb' or 'pdb_path'")
                if pdb_path:
                    pdb_path = self._validate_read_path(pdb_path, "pdb_path")
                length = await asyncio.to_thread(estimate_pdb_length, pdb_text=pdb_text, pdb_path=pdb_path)
                req = {"op": op}
                if pdb_text:
                    req["pdb"] = str(pdb_text)
                else:
                    req["pdb_path"] = str(pdb_path)

            if op == "score":
                seq = body.get("sequence") or body.get("seq")
                if seq is not None:
                    req["seq"] = str(seq)
                if body.get("chain"):
                    req["chain"] = str(body["chain"])
            else:
                default_temp = 1.0 if canonical == "vprot-esm-if1" else 0.01
                req["num_seqs"] = num_seqs
                req["temp"] = float(body["temp"]) if body.get("temp") is not None else default_temp
                req["seed"] = int(body.get("seed", 42))
                if "greedy" in body and body["greedy"] is not None:
                    req["greedy"] = bool(body["greedy"])
                if body.get("omit"):
                    req["omit"] = str(body["omit"])
                for opt_key in ("chain", "chains_to_design", "design_positions"):
                    if body.get(opt_key):
                        req[opt_key] = str(body[opt_key])
            return await self.batcher.submit(canonical, op, req, length=length, coalesce=False)

        if canonical == "vprot-boltzif":
            fixture_dir = body.get("fixture_dir")
            M = int(body.get("M", 0))
            N = int(body.get("N", 0))
            if not fixture_dir or M <= 0 or N <= 0:
                raise ValueError("vprot-boltzif inverse-fold requires fixture_dir, M > 0, and N > 0")
            fixture_dir = self._validate_read_path(fixture_dir, "fixture_dir")
            req = {
                "op": "ifold",
                "fixture_dir": fixture_dir,
                "M": M,
                "N": N,
                "num_seqs": num_seqs,
                "temp": float(body.get("temp", 0.1)),
                "greedy": bool(body.get("greedy", False)),
                "seed": int(body.get("seed", 42)),
            }
            return await self.batcher.submit("vprot-boltzif", "ifold", req, length=N, coalesce=False)

        if body.get("pdbs"):
            pdbs = body["pdbs"]
            if not isinstance(pdbs, list) or not pdbs or len(pdbs) > 32:
                raise ValueError("multistate inverse-fold requires 'pdbs' list with 1..32 entries")
            validated_pdbs: list[str] = []
            for p in pdbs:
                ps = str(p)
                if "\n" not in ps:
                    ps = self._validate_read_path(ps, "pdbs[]")
                validated_pdbs.append(ps)
            first = validated_pdbs[0]
            length = await asyncio.to_thread(
                estimate_pdb_length,
                pdb_text=first if "\n" in first else None,
                pdb_path=None if "\n" in first else first,
            )
            req = {
                "op": "multistate",
                "pdbs": validated_pdbs,
                "design_positions": str(body.get("design_positions", "")),
                "binder_chain": str(body.get("binder_chain", "B")),
                "num_seqs": num_seqs,
                "temp": float(body["temp"]) if body.get("temp") is not None else 0.1,
                "omit": str(body["omit"]) if body.get("omit") is not None else "CX",
                "seed": int(body.get("seed", 42)),
                "greedy": bool(body.get("greedy", False)),
            }
            if body.get("state_weights"):
                req["state_weights"] = [float(x) for x in body["state_weights"]]
            return await self.batcher.submit(canonical, "multistate", req, length=length, coalesce=False)

        pdb_text = body.get("pdb")
        pdb_path = body.get("pdb_path")
        if not pdb_text and not pdb_path:
            raise ValueError("POST /v1/inverse-fold requires 'pdb', 'pdb_path', or 'pdbs'")
        if pdb_path:
            pdb_path = self._validate_read_path(pdb_path, "pdb_path")
        length = await asyncio.to_thread(estimate_pdb_length, pdb_text=pdb_text, pdb_path=pdb_path)
        req = {
            "op": "design",
            "num_seqs": num_seqs,
            "temp": float(body["temp"]) if body.get("temp") is not None else 0.1,
            "omit": str(body["omit"]) if body.get("omit") is not None else "CX",
            "seed": int(body.get("seed", 42)),
        }
        if "greedy" in body and body["greedy"] is not None:
            req["greedy"] = bool(body["greedy"])
        if pdb_text:
            req["pdb"] = str(pdb_text)
        else:
            req["pdb_path"] = str(pdb_path)
        for opt_key in ("loops", "chains_to_design", "design_positions", "binder_chain"):
            if body.get(opt_key):
                req[opt_key] = str(body[opt_key])
        return await self.batcher.submit(canonical, "design", req, length=length, coalesce=True)

    async def handle_embed(self, body: dict[str, Any]) -> dict[str, Any]:
        """Handle `POST /v1/embed` for native CUDA pLMs (`vprot-esmc`, `vprot-progen2`)."""
        model_raw = str(body.get("model", "vprot-esmc"))
        canonical = resolve_model_name(model_raw)
        if canonical not in _PLM_MODELS:
            raise ValueError(
                f"Model {model_raw!r} does not support /v1/embed (use {', '.join(sorted(_PLM_MODELS))})"
            )

        op = str(body.get("op", "embed")).strip().lower()
        allowed_ops = ("embed", "score") if canonical == "vprot-esmc" else ("embed", "score", "generate")
        if op not in allowed_ops:
            raise ValueError(f"{canonical} supports op in {allowed_ops}, got {op!r}")

        if op == "generate":
            prompt = str(body.get("prompt", "1"))
            max_new_tokens = int(body.get("max_new_tokens", 128))
            num_samples = int(body.get("num_samples", 1))
            if not (1 <= max_new_tokens <= 4096):
                raise ValueError("max_new_tokens must be in [1, 4096]")
            if not (1 <= num_samples <= 64):
                raise ValueError("num_samples must be in [1, 64]")
            req: dict[str, Any] = {
                "op": "generate",
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "num_samples": num_samples,
                "temperature": float(body.get("temperature", body.get("temp", 1.0))),
                "top_p": float(body.get("top_p", 0.95)),
                "top_k": int(body.get("top_k", 0)),
                "seed": int(body.get("seed", 42)),
                "greedy": bool(body.get("greedy", False)),
            }
            est_len = max(1, len(prompt) + max_new_tokens)
            return await self.batcher.submit(canonical, "generate", req, length=est_len, coalesce=False)

        single_seq = body.get("sequence")
        seq_list = body.get("sequences")
        if single_seq is None and not seq_list:
            raise ValueError(f"POST /v1/embed (op={op!r}) requires 'sequence' or non-empty 'sequences'")

        req = {"op": op}
        if single_seq is not None and not seq_list:
            if not isinstance(single_seq, str) or not single_seq.strip():
                raise ValueError("'sequence' must be a non-empty string")
            s_clean = single_seq.strip()
            req["sequence"] = s_clean
            est_len = len(s_clean)
        else:
            if not isinstance(seq_list, list) or not seq_list:
                raise ValueError("'sequences' must be a non-empty list of strings")
            cleaned: list[str] = []
            for item in seq_list:
                if isinstance(item, dict) and isinstance(item.get("sequence"), str):
                    s = item["sequence"].strip()
                elif isinstance(item, str):
                    s = item.strip()
                else:
                    raise ValueError("Each entry in 'sequences' must be a string")
                if not s:
                    raise ValueError("Entries in 'sequences' must be non-empty")
                cleaned.append(s)
            req["sequences"] = cleaned
            est_len = max(len(s) for s in cleaned)

        if op == "embed":
            pool = str(body.get("pool", "mean")).strip().lower()
            if pool not in ("mean", "cls", "last", "none"):
                raise ValueError(f"pool must be one of 'mean', 'cls', 'last', 'none', got {pool!r}")
            req["layer"] = int(body.get("layer", -1))
            req["pool"] = pool
        elif op == "score":
            if "masked" in body and body["masked"] is not None:
                req["masked"] = bool(body["masked"])
            if "bidirectional" in body and body["bidirectional"] is not None:
                req["bidirectional"] = bool(body["bidirectional"])
            if "add_bos_eos" in body and body["add_bos_eos"] is not None:
                req["add_bos_eos"] = bool(body["add_bos_eos"])

        return await self.batcher.submit(canonical, op, req, length=est_len, coalesce=False)

    async def handle_fold(self, body: dict[str, Any]) -> dict[str, Any]:
        model_raw = str(body.get("model", "vprot-boltz2"))
        canonical = resolve_model_name(model_raw)
        if canonical == "vprot-rf2":
            pdb_text = body.get("pdb")
            pdb_path = body.get("pdb_path")
            if not pdb_text and not pdb_path:
                raise ValueError("vprot-rf2 fold requires 'pdb' or 'pdb_path' (HLT antibody-antigen complex)")
            if pdb_path:
                pdb_path = self._validate_read_path(pdb_path, "pdb_path")
            out_pdb = body.get("out_pdb")
            if out_pdb:
                out_pdb = self._validate_write_path(out_pdb, "out_pdb")
            recycles = int(body["recycles"]) if body.get("recycles") is not None else 10
            if recycles < 0 or recycles > 50:
                raise ValueError("recycles must be in [0, 50]")
            length = await asyncio.to_thread(estimate_pdb_length, pdb_text=pdb_text, pdb_path=pdb_path)
            req: dict[str, Any] = {
                "op": "rf2",
                "recycles": recycles,
                "seed": int(body.get("seed", 42)),
                "use_cuda_graph": bool(body.get("use_cuda_graph", True)),
                "return_pdb": bool(body.get("return_pdb", not out_pdb)),
            }
            if pdb_text:
                req["pdb"] = str(pdb_text)
            else:
                req["pdb_path"] = str(pdb_path)
            if out_pdb:
                req["out_pdb"] = out_pdb
            return await self.batcher.submit("vprot-rf2", "rf2", req, length=length, coalesce=False)

        if canonical == "vprot-af2ig":
            pdb_text = body.get("pdb")
            pdb_path = body.get("pdb_path")
            if not pdb_text and not pdb_path:
                raise ValueError("vprot-af2ig requires 'pdb' or 'pdb_path' (binder-target complex)")
            if pdb_path:
                pdb_path = self._validate_read_path(pdb_path, "pdb_path")
            out_pdb = body.get("out_pdb") or body.get("out_path")
            if out_pdb:
                out_pdb = self._validate_write_path(out_pdb, "out_pdb")
            recycles = int(body["recycles"]) if body.get("recycles") is not None else 3
            if recycles < 0 or recycles > 50:
                raise ValueError("recycles must be in [0, 50]")
            op = str(body.get("op", "score")).strip().lower()
            if op not in ("score", "fold"):
                raise ValueError(f"vprot-af2ig supports op='score' or op='fold', got {op!r}")
            length = await asyncio.to_thread(estimate_pdb_length, pdb_text=pdb_text, pdb_path=pdb_path)
            req = {
                "op": op,
                "recycles": recycles,
                "return_pdb": bool(body.get("return_pdb", not out_pdb)),
            }
            if pdb_text:
                req["pdb"] = str(pdb_text)
            else:
                req["pdb_path"] = str(pdb_path)
            if out_pdb:
                req["out_pdb"] = out_pdb
            if body.get("binder_chain"):
                req["binder_chain"] = str(body["binder_chain"])
            if body.get("target_chain"):
                req["target_chain"] = str(body["target_chain"])
            if body.get("binder_len") is not None:
                req["binder_len"] = int(body["binder_len"])
            if body.get("monomer") is not None:
                req["monomer"] = bool(body["monomer"])
            if body.get("use_initial_guess") is not None:
                req["use_initial_guess"] = bool(body["use_initial_guess"])
            if body.get("max_amide_dist") is not None:
                req["max_amide_dist"] = float(body["max_amide_dist"])
            return await self.batcher.submit("vprot-af2ig", op, req, length=length, coalesce=False)

        if canonical == "vprot-atlasfold":
            single_seq = body.get("sequence")
            seqs = body.get("sequences") or body.get("chains")
            if single_seq is None and not seqs:
                raise ValueError("POST /v1/fold with model='vprot-atlasfold' requires 'sequence' or 'sequences'")
            req = {
                "op": "fold",
                "seed": int(body.get("seed", 42)),
                "return_pae": bool(body.get("return_pae", False)),
            }
            if single_seq is not None and not seqs:
                if not isinstance(single_seq, str) or not single_seq.strip():
                    raise ValueError("'sequence' must be a non-empty string")
                s_clean = single_seq.strip()
                req["sequence"] = s_clean
                length = len(s_clean)
            else:
                if not isinstance(seqs, list) or not seqs:
                    raise ValueError("'sequences' must be a non-empty list")
                req["sequences"] = seqs
                length = sum(
                    len(x) if isinstance(x, str) else len(str(x.get("sequence", "")))
                    for x in seqs
                    if isinstance(x, (str, dict))
                ) or 256
            num_recycles = body.get("num_recycles", body.get("recycles"))
            if num_recycles is not None:
                req["num_recycles"] = int(num_recycles)
            num_samples = body.get("num_samples", body.get("samples"))
            if num_samples is not None:
                req["num_samples"] = int(num_samples)
            num_steps = body.get("num_steps", body.get("steps"))
            if num_steps is not None:
                req["num_steps"] = int(num_steps)
            if body.get("mlm_prob") is not None:
                req["mlm_prob"] = float(body["mlm_prob"])
            if body.get("templates"):
                tmpls = body["templates"]
                if not isinstance(tmpls, list):
                    raise ValueError("'templates' must be a list")
                validated_tmpls: list[Any] = []
                for t in tmpls:
                    if isinstance(t, str) and "\n" not in t:
                        validated_tmpls.append(self._validate_read_path(t, "templates[]"))
                    elif isinstance(t, dict) and t.get("pdb_path"):
                        td = dict(t)
                        td["pdb_path"] = self._validate_read_path(td["pdb_path"], "templates[].pdb_path")
                        validated_tmpls.append(td)
                    else:
                        validated_tmpls.append(t)
                req["templates"] = validated_tmpls
            return await self.batcher.submit("vprot-atlasfold", "fold", req, length=length, coalesce=False)

        if canonical in _SEQUENCE_FOLD_MODELS:
            seqs = body.get("sequences") or body.get("chains")
            if not seqs or not isinstance(seqs, list):
                raise ValueError(f"POST /v1/fold with model='{canonical}' requires a non-empty 'sequences' list")
            out_path = body.get("out_path")
            if out_path:
                out_path = self._validate_write_path(out_path, "out_path")
            length = estimate_sequences_length(seqs)
            use_defaults = bool(body.get("defaults", False))
            req = {
                "op": "fold",
                "sequences": seqs,
                "name": body.get("name"),
                "seed": int(body.get("seed", 42)),
                "return_structure": body.get("return_structure", not out_path),
            }
            if body.get("recycles") is not None:
                req["recycles"] = int(body["recycles"])
            elif not use_defaults:
                req["recycles"] = 3
            if body.get("samples") is not None:
                req["samples"] = int(body["samples"])
            elif not use_defaults:
                req["samples"] = 1
            if body.get("steps") is not None:
                req["steps"] = int(body["steps"])
            elif not use_defaults:
                req["steps"] = 200
            if out_path:
                req["out_path"] = out_path
            if body.get("seeds"):
                req["seeds"] = [int(s) for s in body["seeds"]]
            if body.get("checkpoint"):
                req["checkpoint"] = str(body["checkpoint"])
            if body.get("passes") is not None:
                req["passes"] = int(body["passes"])
            if body.get("defaults") is not None:
                req["defaults"] = use_defaults
            if body.get("msa_draw"):
                req["msa_draw"] = str(body["msa_draw"])
            if body.get("inputs_window") is not None:
                req["inputs_window"] = int(body["inputs_window"])
            if body.get("constraints"):
                req["constraints"] = body["constraints"]
            if body.get("bonded_atom_pairs"):
                req["bonded_atom_pairs"] = body["bonded_atom_pairs"]
            if body.get("contacts"):
                req["contacts"] = self._validate_read_path(body["contacts"], "contacts")
            if body.get("contacts_top") is not None:
                req["contacts_top"] = int(body["contacts_top"])
            return await self.batcher.submit(canonical, "fold", req, length=length, coalesce=False)

        supported = ", ".join(sorted((*_SEQUENCE_FOLD_MODELS, "vprot-rf2", "vprot-af2ig", "vprot-atlasfold")))
        raise ValueError(f"Model {model_raw!r} does not support /v1/fold (supported: {supported})")

    async def handle_design(self, body: dict[str, Any]) -> dict[str, Any]:
        engine_raw = str(body.get("engine", body.get("model", "vprot-rfantibody"))).strip().lower()
        if engine_raw == "vprot-rfdiff1":
            contig = body.get("contig") or body.get("contigs")
            if not contig:
                raise ValueError("vprot-rfdiff1 design requires 'contig' (e.g. '100-100' or 'A1-100/0 70-100')")
            pdb_text = body.get("pdb")
            pdb_path = body.get("pdb_path") or body.get("target")
            if pdb_path:
                pdb_path = self._validate_read_path(pdb_path, "pdb_path")
            out_dir = body.get("out_dir")
            if out_dir:
                out_dir = self._validate_write_path(out_dir, "out_dir")
            num_designs = int(body.get("num_designs", 1))
            steps = int(body.get("steps", 50))
            if not (1 <= num_designs <= 256):
                raise ValueError("num_designs must be in [1, 256]")
            if not (1 <= steps <= 500):
                raise ValueError("vprot-rfdiff1 steps must be in [1, 500]")
            est_len = (
                await asyncio.to_thread(estimate_pdb_length, pdb_text=pdb_text, pdb_path=pdb_path)
                if (pdb_text or pdb_path)
                else 128
            )
            req = {
                "op": "design",
                "contig": str(contig),
                "num_designs": num_designs,
                "steps": steps,
                "seed": int(body.get("seed", 42)),
                "noise_scale_ca": float(body.get("noise_scale_ca", body.get("noise_scale", 1.0))),
                "noise_scale_frame": float(body.get("noise_scale_frame", body.get("noise_scale", 1.0))),
                "use_cuda_graph": bool(body.get("use_cuda_graph", True)),
                "return_pdb": bool(body.get("return_pdb", not out_dir)),
            }
            if body.get("hotspots") is not None:
                hs = body["hotspots"]
                req["hotspots"] = [str(x) for x in hs] if isinstance(hs, list) else str(hs)
            if body.get("inpaint_seq"):
                req["inpaint_seq"] = str(body["inpaint_seq"])
            if body.get("length"):
                req["length"] = str(body["length"])
            if pdb_text:
                req["pdb"] = str(pdb_text)
            elif pdb_path:
                req["pdb_path"] = str(pdb_path)
            if out_dir:
                req["out_dir"] = out_dir
            return await self.batcher.submit("vprot-rfdiff1", "design", req, length=est_len, coalesce=False)

        if engine_raw == "vprot-mosaic":
            target_seq = body.get("target_sequence")
            if not target_seq or not isinstance(target_seq, str) or not target_seq.strip():
                raise ValueError("vprot-mosaic design requires non-empty 'target_sequence'")
            binder_length = int(body.get("binder_length", body.get("binder_len", 80)))
            steps = int(body.get("steps", 75))
            steps2 = int(body.get("steps2", 50))
            recycles = int(body.get("recycles", 1))
            if not (1 <= binder_length <= 2048):
                raise ValueError("binder_length must be in [1, 2048]")
            if not (1 <= steps <= 1000):
                raise ValueError("vprot-mosaic steps must be in [1, 1000]")
            if not (0 <= steps2 <= 1000):
                raise ValueError("vprot-mosaic steps2 must be in [0, 1000]")
            if not (0 <= recycles <= 20):
                raise ValueError("recycles must be in [0, 20]")

            req = {
                "op": "design",
                "target_sequence": target_seq.strip(),
                "binder_length": binder_length,
                "steps": steps,
                "steps2": steps2,
                "stepsize": float(body.get("stepsize", 0.1)),
                "stepsize2": float(body.get("stepsize2", 0.5)),
                "scale": float(body.get("scale", 1.0)),
                "scale2": float(body.get("scale2", 1.5)),
                "momentum": float(body.get("momentum", 0.0)),
                "recycles": recycles,
                "seed": int(body.get("seed", 0)),
            }
            if body.get("epitope"):
                ep = body["epitope"]
                req["epitope"] = ",".join(str(x) for x in ep) if isinstance(ep, list) else str(ep)
            for wkey, wdef in (
                ("w_bt_contact", 2.0),
                ("w_within_contact", 1.0),
                ("w_rg", 0.0),
                ("w_helix", 0.0),
                ("w_plddt", 0.0),
                ("w_pae", 0.0),
                ("w_iptm", 0.0),
            ):
                if wkey in body and body[wkey] is not None:
                    req[wkey] = float(body[wkey])
                else:
                    req[wkey] = wdef
            out_dir = body.get("out_dir")
            if out_dir:
                req["out_dir"] = self._validate_write_path(out_dir, "out_dir")
            est_len = len(target_seq.strip()) + binder_length
            return await self.batcher.submit("vprot-mosaic", "design", req, length=est_len, coalesce=False)

        if engine_raw == "vprot-ef2inv":
            target_seq = body.get("target_sequence")
            if not target_seq or not isinstance(target_seq, str) or not target_seq.strip():
                raise ValueError("vprot-ef2inv design requires non-empty 'target_sequence'")
            binder_len = int(body.get("binder_len", body.get("binder_length", 80)))
            steps = int(body.get("steps", 150))
            lm_passes = int(body.get("lm_passes", 4))
            if not (1 <= binder_len <= 2048):
                raise ValueError("binder_len must be in [1, 2048]")
            if not (1 <= steps <= 1000):
                raise ValueError("vprot-ef2inv steps must be in [1, 1000]")
            if not (0 <= lm_passes <= 32):
                raise ValueError("lm_passes must be in [0, 32]")

            req = {
                "op": "design",
                "target_sequence": target_seq.strip(),
                "prompt": str(body.get("prompt", "minibinder")),
                "binder_len": binder_len,
                "steps": steps,
                "seed": int(body.get("seed", 0)),
                "lr": float(body.get("lr", 0.1)),
                "temp_min": float(body.get("temp_min", 0.01)),
                "plm_weight": float(body.get("plm_weight", 0.15)),
                "lm_passes": lm_passes,
                "lm_dropout": float(body.get("lm_dropout", 0.5)),
                "compat_drop_rope_grad": bool(body.get("compat_drop_rope_grad", False)),
            }
            if body.get("hotspots") is not None:
                hs = body["hotspots"]
                req["hotspots"] = [str(x) for x in hs] if isinstance(hs, list) else [x.strip() for x in str(hs).split(",") if x.strip()]
            if body.get("binder_sequence"):
                req["binder_sequence"] = str(body["binder_sequence"])
            out_dir = body.get("out_dir")
            if out_dir:
                req["out_dir"] = self._validate_write_path(out_dir, "out_dir")
            est_len = len(target_seq.strip()) + binder_len
            return await self.batcher.submit("vprot-ef2inv", "design", req, length=est_len, coalesce=False)

        if engine_raw == "vprot-complexa":
            op = str(body.get("op", "design")).strip().lower()
            if op not in ("design", "decode"):
                raise ValueError(f"vprot-complexa supports op='design' or op='decode', got {op!r}")
            out_dir = body.get("out_dir")
            if out_dir:
                out_dir = self._validate_write_path(out_dir, "out_dir")
            else:
                wroot = ensure_private_work_dir(self.config.work_root, "complexa")
                out_dir = str(wroot / f"complexa_{uuid.uuid4().hex[:8]}")

            if op == "decode":
                ca_file = body.get("ca_nm_file")
                z_file = body.get("z_latent_file")
                n_res = int(body.get("n_res", 0))
                batch_size = int(body.get("batch_size", 1))
                if not ca_file or not z_file or not (1 <= n_res <= 2048):
                    raise ValueError("vprot-complexa decode requires 'ca_nm_file', 'z_latent_file', and 1 <= n_res <= 2048")
                if not (1 <= batch_size <= 64):
                    raise ValueError("batch_size must be in [1, 64]")
                req = {
                    "op": "decode",
                    "ca_nm_file": self._validate_read_path(ca_file, "ca_nm_file"),
                    "z_latent_file": self._validate_read_path(z_file, "z_latent_file"),
                    "n_res": n_res,
                    "batch_size": batch_size,
                    "out_dir": out_dir,
                }
                return await self.batcher.submit("vprot-complexa", "decode", req, length=n_res, coalesce=False)

            binder_length = int(body.get("binder_length", 80))
            if not (1 <= binder_length <= 2048):
                raise ValueError("binder_length must be in [1, 2048]")
            n_designs = int(body.get("n_designs", body.get("num_designs", 1)))
            batch_size = int(body.get("batch_size", min(max(1, n_designs), 4)))
            steps = int(body.get("steps", 400))
            if not (1 <= n_designs <= 256):
                raise ValueError("n_designs must be in [1, 256]")
            if not (1 <= batch_size <= 64):
                raise ValueError("batch_size must be in [1, 64]")
            if not (1 <= steps <= 1000):
                raise ValueError("vprot-complexa steps must be in [1, 1000]")

            req = {
                "op": "design",
                "binder_length": binder_length,
                "out_dir": out_dir,
                "n_designs": n_designs,
                "batch_size": batch_size,
                "steps": steps,
                "sampling_mode": str(body.get("sampling_mode", "sc")),
                "self_cond": bool(body.get("self_cond", True)),
                "seed": int(body.get("seed", 42)),
                "use_cuda_graph": bool(body.get("use_cuda_graph", True)),
            }
            est_len = binder_length
            target_pdb = body.get("target_pdb") or body.get("target") or body.get("pdb_path")
            if target_pdb:
                tp = self._validate_read_path(target_pdb, "target_pdb")
                req["target_pdb"] = tp
                est_len += await asyncio.to_thread(estimate_pdb_length, pdb_path=tp)
            if body.get("hotspots"):
                hs = body["hotspots"]
                req["hotspots"] = ",".join(str(x) for x in hs) if isinstance(hs, list) else str(hs)
            if body.get("chains"):
                req["chains"] = str(body["chains"])
            return await self.batcher.submit("vprot-complexa", "design", req, length=est_len, coalesce=False)

        if engine_raw == "vprot-rfd3":
            spec_json = body.get("spec_json")
            contig = body.get("contig") or body.get("contigs")
            input_pdb = body.get("input_pdb") or body.get("pdb") or body.get("pdb_path") or body.get("target_pdb")
            fixture_dir = body.get("fixture_dir")
            if not (spec_json or contig or input_pdb or fixture_dir):
                raise ValueError(
                    "vprot-rfd3 design requires at least one of 'spec_json', 'contig', 'input_pdb', or 'fixture_dir'"
                )
            n_designs = int(body.get("n_designs", body.get("num_designs", 1)))
            steps = int(body.get("steps", 100))
            if not (1 <= n_designs <= 256):
                raise ValueError("n_designs must be in [1, 256]")
            if not (1 <= steps <= 1000):
                raise ValueError("vprot-rfd3 steps must be in [1, 1000]")

            req = {
                "op": "design",
                "n_designs": n_designs,
                "steps": steps,
                "seed": int(body.get("seed", 42)),
                "cfg_scale": float(body.get("cfg_scale", 1.0)),
                "use_cfg": bool(body.get("use_cfg", False)),
                "n_recycle": int(body.get("n_recycle", 2)),
            }
            est_len = 128
            if spec_json is not None:
                if isinstance(spec_json, str) and not spec_json.lstrip().startswith("{"):
                    spec_json = self._validate_read_path(spec_json, "spec_json")
                req["spec_json"] = spec_json
            if contig:
                req["contig"] = str(contig)
            if input_pdb:
                ip = str(input_pdb)
                if "\n" not in ip:
                    ip = self._validate_read_path(ip, "input_pdb")
                    est_len = await asyncio.to_thread(estimate_pdb_length, pdb_path=ip)
                else:
                    est_len = await asyncio.to_thread(estimate_pdb_length, pdb_text=ip)
                req["input_pdb"] = ip
            if fixture_dir:
                req["fixture_dir"] = self._validate_read_path(fixture_dir, "fixture_dir")
            if body.get("hotspots") is not None:
                hs = body["hotspots"]
                req["hotspots"] = [str(x) for x in hs] if isinstance(hs, list) else str(hs)
            if body.get("symmetry"):
                req["symmetry"] = str(body["symmetry"])
            return await self.batcher.submit("vprot-rfd3", "design", req, length=est_len, coalesce=False)

        if engine_raw == "vprot-genie3":
            mode = str(body.get("mode", "uncond")).strip().lower()
            if mode not in ("uncond", "motif", "binder"):
                raise ValueError(f"vprot-genie3 mode must be 'uncond', 'motif', or 'binder', got {mode!r}")
            length = int(body.get("length", 100))
            if not (1 <= length <= 2048):
                raise ValueError("vprot-genie3 length must be in [1, 2048]")
            steps = int(body.get("steps", 100))
            if not (1 <= steps <= 1000):
                raise ValueError("vprot-genie3 steps must be in [1, 1000]")
            n_designs = int(body.get("n_designs", body.get("num_designs", 1)))
            if not (1 <= n_designs <= 256):
                raise ValueError("n_designs must be in [1, 256]")
            sampler = str(body.get("sampler", "ddim")).strip().lower()
            if sampler not in ("ddim", "ddpm"):
                raise ValueError(f"vprot-genie3 sampler must be 'ddim' or 'ddpm', got {sampler!r}")

            req = {
                "op": "design",
                "mode": mode,
                "length": length,
                "steps": steps,
                "n_designs": n_designs,
                "batch_size": int(body.get("batch_size", 0)),
                "seed": int(body.get("seed", 42)),
                "predict_sequence": bool(body.get("predict_sequence", False)),
                "eta": float(body.get("eta", 1.0)),
                "noise_scale": float(body.get("noise_scale", 1.0)),
                "sampler": sampler,
            }
            if body.get("direction_scale") is not None:
                req["direction_scale"] = float(body["direction_scale"])
            target_pdb = body.get("target_pdb") or body.get("target") or body.get("pdb") or body.get("pdb_path")
            est_len = length
            if target_pdb:
                tp = str(target_pdb)
                if "\n" not in tp:
                    tp = self._validate_read_path(tp, "target_pdb")
                    est_len += await asyncio.to_thread(estimate_pdb_length, pdb_path=tp)
                else:
                    est_len += await asyncio.to_thread(estimate_pdb_length, pdb_text=tp)
                req["target_pdb"] = tp
            if body.get("hotspots") is not None:
                hs = body["hotspots"]
                req["hotspots"] = [str(x) for x in hs] if isinstance(hs, list) else str(hs)
            if body.get("motif_config"):
                mc = str(body["motif_config"])
                if not mc.lstrip().startswith("{"):
                    mc = self._validate_read_path(mc, "motif_config")
                req["motif_config"] = mc
            return await self.batcher.submit("vprot-genie3", "design", req, length=est_len, coalesce=False)

        if engine_raw == "vprot-pxdesign":
            fixture_dir = body.get("fixture_dir")
            target_pdb = body.get("target_pdb") or body.get("target") or body.get("pdb_path")
            binder_length = body.get("binder_length")
            if fixture_dir:
                fixture_dir = self._validate_read_path(fixture_dir, "fixture_dir")
                est_len = int(body.get("n_token", 128))
            else:
                if not target_pdb or binder_length is None:
                    raise ValueError(
                        "vprot-pxdesign design requires 'fixture_dir' OR both 'target_pdb' and 'binder_length'"
                    )
                target_pdb = self._validate_read_path(target_pdb, "target_pdb")
                binder_length_int = int(binder_length)
                if not (1 <= binder_length_int <= 2048):
                    raise ValueError("binder_length must be in [1, 2048]")
                t_len = await asyncio.to_thread(estimate_pdb_length, pdb_path=target_pdb)
                est_len = t_len + binder_length_int

            out_dir = body.get("out_dir")
            if out_dir:
                out_dir = self._validate_write_path(out_dir, "out_dir")
            else:
                wroot = ensure_private_work_dir(self.config.work_root, "pxdesign")
                out_dir = str(wroot / f"pxdesign_{uuid.uuid4().hex[:8]}")

            num_designs = int(body.get("num_designs", 1))
            batch_size = int(body.get("batch_size", min(max(1, num_designs), 4)))
            steps = int(body.get("steps", 400))
            if not (1 <= num_designs <= 256):
                raise ValueError("num_designs must be in [1, 256]")
            if not (1 <= batch_size <= 64):
                raise ValueError("batch_size must be in [1, 64]")
            if not (1 <= steps <= 1000):
                raise ValueError("vprot-pxdesign steps must be in [1, 1000]")

            req = {
                "op": "design",
                "out_dir": out_dir,
                "num_designs": num_designs,
                "batch_size": batch_size,
                "steps": steps,
                "eta_type": str(body.get("eta_type", "piecewise_65")),
                "seed": int(body.get("seed", 42)),
                "use_cuda_graph": bool(body.get("use_cuda_graph", True)),
            }
            if fixture_dir:
                req["fixture_dir"] = fixture_dir
            else:
                req["target_pdb"] = str(target_pdb)
                req["binder_length"] = int(binder_length)
            if body.get("hotspots"):
                req["hotspots"] = str(body["hotspots"])
            if body.get("chains"):
                req["chains"] = str(body["chains"])
            return await self.batcher.submit("vprot-pxdesign", "design", req, length=est_len, coalesce=False)

        if engine_raw == "vprot-rfantibody":
            target = body.get("target")
            framework = body.get("framework")
            design_loops = body.get("design_loops")
            if not target or not framework or not design_loops:
                raise ValueError("vprot-rfantibody design requires 'target', 'framework', and 'design_loops'")
            target = self._validate_read_path(target, "target")
            framework = self._validate_read_path(framework, "framework")
            out_quiver = body.get("out_quiver", "")
            if out_quiver:
                out_quiver = self._validate_write_path(out_quiver, "out_quiver")

            num_designs = int(body.get("num_designs", 1))
            seqs_per_design = int(body.get("seqs_per_design", 1))
            steps = int(body.get("steps", 50))
            recycles = int(body["recycles"]) if body.get("recycles") is not None else 10
            if not (1 <= num_designs <= 256):
                raise ValueError("num_designs must be in [1, 256]")
            if not (1 <= seqs_per_design <= 64):
                raise ValueError("seqs_per_design must be in [1, 64]")
            if not (15 <= steps <= 200):
                raise ValueError("vprot-rfantibody steps must be in [15, 200]")
            if not (0 <= recycles <= 50):
                raise ValueError("recycles must be in [0, 50]")

            l_t = await asyncio.to_thread(estimate_pdb_length, pdb_path=target)
            l_f = await asyncio.to_thread(estimate_pdb_length, pdb_path=framework)
            req: dict[str, Any] = {
                "op": "design",
                "target": target,
                "framework": framework,
                "design_loops": str(design_loops),
                "hotspots": str(body.get("hotspots", "")),
                "forced_lengths": str(body.get("forced_lengths", "")),
                "out_quiver": out_quiver,
                "omit": str(body.get("omit", "CX")),
                "num_designs": num_designs,
                "seqs_per_design": seqs_per_design,
                "steps": steps,
                "recycles": recycles,
                "temp": float(body.get("temp", 1e-6)),
                "seed": int(body.get("seed", 42)),
                "use_cuda_graph": bool(body.get("use_cuda_graph", True)),
            }
            return await self.batcher.submit("vprot-rfantibody", "design", req, length=l_t + l_f, coalesce=False)

        if engine_raw == "vprot-boltzgen" and body.get("fixture_dir"):
            fixture_dir = self._validate_read_path(body["fixture_dir"], "fixture_dir")
            out_dir = body.get("out_dir", "")
            if out_dir:
                out_dir = self._validate_write_path(out_dir, "out_dir")
            N = int(body.get("N", 0))
            M = int(body.get("M", 0))
            if M <= 0 or N <= 0:
                raise ValueError("Resident vprot-boltzgen design requires M > 0 and N > 0 alongside fixture_dir")
            num_designs = int(body.get("num_designs", 1))
            batch_size = int(body.get("batch_size", min(max(1, num_designs), 4)))
            steps = int(body.get("steps", 50))
            recycles = int(body["recycles"]) if body.get("recycles") is not None else 3
            seqs_per_design = int(body.get("seqs_per_design", 2))
            if not (1 <= num_designs <= 256):
                raise ValueError("num_designs must be in [1, 256]")
            if not (1 <= batch_size <= 64):
                raise ValueError("batch_size must be in [1, 64]")
            if not (1 <= steps <= 1000):
                raise ValueError("steps must be in [1, 1000]")
            if not (0 <= recycles <= 20):
                raise ValueError("recycles must be in [0, 20]")
            if not (0 <= seqs_per_design <= 64):
                raise ValueError("seqs_per_design must be in [0, 64]")
            req = {
                "op": "design",
                "fixture_dir": fixture_dir,
                "out_dir": out_dir,
                "M": M,
                "N": N,
                "S": int(body.get("S", 1)),
                "recycles": recycles,
                "steps": steps,
                "num_designs": num_designs,
                "batch_size": batch_size,
                "seqs_per_design": seqs_per_design,
                "temp": float(body.get("temp", 0.1)),
                "greedy": bool(body.get("greedy", False)),
                "seed": int(body.get("seed", 42)),
                "use_cuda_graph": bool(body.get("use_cuda_graph", True)),
            }
            return await self.batcher.submit("vprot-boltzgen", "design", req, length=N, coalesce=False)

        # Fallback to unified hub runner with strict kwargs allowlist (no CLI flag/weight injection!)
        from vprot.hub import normalize_engine_name, run as hub_run

        canonical_eng = normalize_engine_name(engine_raw)
        out_dir_raw = body.get("out_dir")
        if out_dir_raw:
            out_dir = Path(self._validate_write_path(out_dir_raw, "out_dir"))
        else:
            wroot = ensure_private_work_dir(self.config.work_root, "designs")
            out_dir = wroot / f"{canonical_eng}_{uuid.uuid4().hex[:8]}"

        kwargs: dict[str, Any] = {}
        for k, v in body.items():
            if k in _HUB_DESIGN_ALLOWED_KWARGS:
                if k in ("target", "framework", "fixture", "yaml_path", "settings") and v:
                    v = self._validate_read_path(v, k)
                elif k == "targets" and isinstance(v, list):
                    v = [self._validate_read_path(x, "targets[]") for x in v]
                kwargs[k] = v

        # Trim idle VMM pages before running an out-of-pool hub design job
        await self.pool.trim_idle_vmm()
        res = await asyncio.to_thread(
            hub_run,
            canonical_eng,
            out_dir=out_dir,
            precision=str(body.get("precision", self.config.precision)),
            weights_dir=self.config.weights_dir,
            **kwargs,
        )
        return {"ok": res.exit_code == 0, **res.to_dict()}

    async def _get_gpus_cached(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        ts, cached = self._gpu_cache
        if now - ts < 5.0 and ts > 0:
            return cached
        try:
            gpus = await asyncio.wait_for(asyncio.to_thread(detect_gpus), timeout=5.0)
            data = [
                {
                    "index": i,
                    "name": g.name,
                    "compute_cap": g.compute_cap,
                    "memory_mib": g.memory_mib,
                    "driver_version": g.driver_version,
                }
                for i, g in enumerate(gpus)
            ]
        except Exception:
            data = cached
        self._gpu_cache = (now, data)
        return data

    async def health_payload_async(self) -> dict[str, Any]:
        gpus = await self._get_gpus_cached()
        pool_snap = self.pool.status_snapshot()
        return {
            "status": "ok",
            "version": __version__,
            "uptime_sec": round(max(0.0, time.time() - self.started_at), 2) if self.started_at else 0.0,
            "gpus": gpus,
            "vram": {
                "total_mb": pool_snap["total_vram_mb"],
                "budget_mb": pool_snap["vram_budget_mb"],
                "allocated_mb": pool_snap["allocated_vram_mb"],
                "available_mb": pool_snap["available_budget_mb"],
                "utilization_cap": pool_snap["gpu_memory_utilization"],
                "evictions": pool_snap["evictions"],
                "vmm_trims": pool_snap["vmm_trims"],
                "vmm_reclaimed_mb": pool_snap["vmm_reclaimed_mb"],
            },
            "loaded_models": pool_snap["loaded_models"],
            "batcher": self.batcher.stats(),
            "requests_total": self._req_total,
            "errors_total": self._err_total,
        }

    def prometheus_metrics(self) -> str:
        snap = self.pool.status_snapshot()
        bstats = self.batcher.stats()
        lines = [
            "# HELP vprot_requests_total Total HTTP requests handled",
            "# TYPE vprot_requests_total counter",
            f"vprot_requests_total {self._req_total}",
            "# HELP vprot_errors_total Total HTTP errors",
            "# TYPE vprot_errors_total counter",
            f"vprot_errors_total {self._err_total}",
            "# HELP vprot_vram_budget_mb Configured GPU VRAM budget in MiB",
            "# TYPE vprot_vram_budget_mb gauge",
            f"vprot_vram_budget_mb {snap['vram_budget_mb']}",
            "# HELP vprot_vram_allocated_mb Estimated/measured resident VRAM in MiB",
            "# TYPE vprot_vram_allocated_mb gauge",
            f"vprot_vram_allocated_mb {snap['allocated_vram_mb']}",
            "# HELP vprot_lru_evictions_total Total resident model LRU evictions",
            "# TYPE vprot_lru_evictions_total counter",
            f"vprot_lru_evictions_total {snap['evictions']}",
            "# HELP vprot_vmm_trims_total Total VMM physical page trim operations",
            "# TYPE vprot_vmm_trims_total counter",
            f"vprot_vmm_trims_total {snap['vmm_trims']}",
            "# HELP vprot_vmm_reclaimed_mb_total Cumulative VMM physical MiB reclaimed",
            "# TYPE vprot_vmm_reclaimed_mb_total counter",
            f"vprot_vmm_reclaimed_mb_total {snap['vmm_reclaimed_mb']}",
            "# HELP vprot_batcher_batches_total Batches dispatched by LengthBucketedBatcher",
            "# TYPE vprot_batcher_batches_total counter",
            f"vprot_batcher_batches_total {bstats['batches_dispatched']}",
            "# HELP vprot_batcher_coalesced_requests_total Requests coalesced into multi-item batches",
            "# TYPE vprot_batcher_coalesced_requests_total counter",
            f"vprot_batcher_coalesced_requests_total {bstats['coalesced_requests']}",
        ]
        for ep, cnt in sorted(self._endpoint_counts.items()):
            safe_ep = _escape_prom_label(ep)
            lines.append(f'vprot_endpoint_requests_total{{endpoint="{safe_ep}"}} {cnt}')
            lines.append(
                f'vprot_endpoint_latency_ms_sum{{endpoint="{safe_ep}"}} {self._endpoint_latency_ms.get(ep, 0.0):.2f}'
            )
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------
    # Raw asyncio HTTP/1.1 + SSE transport (zero third-party deps)
    # ------------------------------------------------------------------
    def _cors_headers(self) -> list[str]:
        if not self.config.cors_allow_origin:
            return []
        return [
            f"Access-Control-Allow-Origin: {self.config.cors_allow_origin}",
            "Access-Control-Allow-Headers: Content-Type, Accept, Authorization",
            "Access-Control-Allow-Methods: GET, POST, OPTIONS",
        ]

    async def _drain_bounded(self, writer: asyncio.StreamWriter) -> None:
        await asyncio.wait_for(writer.drain(), timeout=_DRAIN_TIMEOUT_S)

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        body_bytes: bytes,
        *,
        content_type: str = "application/json; charset=utf-8",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        reason = _STATUS_TEXT.get(status, "OK")
        hdrs = [
            f"HTTP/1.1 {status} {reason}",
            f"Content-Type: {content_type}",
            f"Content-Length: {len(body_bytes)}",
            "Connection: close",
            *self._cors_headers(),
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                hdrs.append(f"{k}: {v}")
        raw = ("\r\n".join(hdrs) + "\r\n\r\n").encode("ascii") + body_bytes
        writer.write(raw)
        await self._drain_bounded(writer)

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, data: Any) -> None:
        payload = (json.dumps(data, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            await self._send_response(writer, status, payload)
        except Exception:
            pass

    async def _send_sse_headers(self, writer: asyncio.StreamWriter) -> None:
        hdrs = [
            "HTTP/1.1 200 OK",
            "Content-Type: text/event-stream; charset=utf-8",
            "Cache-Control: no-cache",
            "Connection: close",
            "X-Accel-Buffering: no",
            *self._cors_headers(),
        ]
        writer.write(("\r\n".join(hdrs) + "\r\n\r\n").encode("ascii"))
        await self._drain_bounded(writer)

    async def _write_sse_event(self, writer: asyncio.StreamWriter, event: str, data: Any) -> None:
        chunk = f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode("utf-8")
        writer.write(chunk)
        await self._drain_bounded(writer)

    def _canonical_route_label(self, path: str) -> str:
        if path in (
            "/health",
            "/metrics",
            "/openapi.json",
            "/v1/models",
            "/v1/models/trim",
            "/v1/relax",
            "/v1/inverse-fold",
            "/v1/fold",
            "/v1/embed",
            "/v1/design",
        ):
            return path
        if path.startswith("/v1/models/") and path.endswith("/load"):
            return "/v1/models/{model}/load"
        if path.startswith("/v1/models/") and path.endswith("/unload"):
            return "/v1/models/{model}/unload"
        return "other"

    def _check_auth(self, headers: dict[str, str], path: str) -> bool:
        if not self._api_key:
            return True
        if path == "/health":
            return True
        auth = headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            return False
        token = auth[len("Bearer ") :].strip()
        return hmac.compare_digest(token, self._api_key)

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        async with self._conn_sem:
            await self._handle_connection_inner(reader, writer)

    async def _handle_connection_inner(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        t0 = time.monotonic()
        route_label = ""
        sse_started = False
        try:
            try:
                raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=30.0)
            except asyncio.TimeoutError:
                self._err_total += 1
                await self._send_json(writer, 408, {"error": "Timed out reading HTTP headers"})
                return

            if len(raw_hdr) > _MAX_HEADER_BYTES:
                self._err_total += 1
                await self._send_json(writer, 413, {"error": "Headers too large"})
                return

            header_text = raw_hdr.decode("iso-8859-1")
            lines = header_text.split("\r\n")
            if not lines or not lines[0]:
                self._err_total += 1
                await self._send_json(writer, 400, {"error": "Empty request line"})
                return
            parts = lines[0].split(" ")
            if len(parts) < 2:
                self._err_total += 1
                await self._send_json(writer, 400, {"error": "Malformed HTTP request line"})
                return
            method = parts[0].upper()
            parsed = urllib.parse.urlsplit(parts[1])
            path = parsed.path
            http_version = parts[2].strip().upper() if len(parts) >= 3 else "HTTP/1.0"

            headers: dict[str, str] = {}
            content_len_values: list[str] = []
            host_values: list[str] = []
            origin_values: list[str] = []
            for ln in lines[1:]:
                if not ln:
                    continue
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    kl = k.strip().lower()
                    vl = v.strip()
                    if kl == "content-length":
                        content_len_values.append(vl)
                    elif kl == "host":
                        host_values.append(vl)
                    elif kl == "origin":
                        origin_values.append(vl)
                    headers[kl] = vl

            if len(host_values) > 1:
                self._err_total += 1
                await self._send_json(writer, 400, {"error": "Duplicate Host headers are not allowed"})
                return

            if http_version == "HTTP/1.1" and not host_values:
                self._err_total += 1
                await self._send_json(writer, 400, {"error": "Missing Host header on HTTP/1.1 request"})
                return

            # DNS-rebinding guard: a loopback-bound server only answers to loopback Host names
            # (plus --allowed-host), so a hostile page served from attacker.example cannot
            # re-point its own domain at 127.0.0.1 and read or drive this API.
            if self._enforce_host_header:
                host_hdr = host_values[0] if host_values else ""
                hname = _host_header_name(host_hdr)
                if not (_is_loopback_host(hname) or hname in self._allowed_host_names):
                    self._err_total += 1
                    await self._send_json(
                        writer,
                        421,
                        {"error": f"Host {host_hdr!r} not allowed; pass --allowed-host to permit it"},
                    )
                    return

            # Defense-in-depth Origin check on POST and OPTIONS: reject non-loopback and `null`
            # origins when --cors-allow-origin is unset (or non-matching when set and not '*').
            if method in ("POST", "OPTIONS") and origin_values:
                if len(origin_values) > 1 or not self._is_origin_allowed(origin_values[0]):
                    self._err_total += 1
                    await self._send_json(
                        writer,
                        403,
                        {"error": f"Origin {origin_values[0]!r} is not allowed"},
                    )
                    return

            if method == "OPTIONS":
                await self._send_response(writer, 204, b"", content_type="text/plain")
                return

            if "transfer-encoding" in headers:
                self._err_total += 1
                await self._send_json(
                    writer,
                    501,
                    {"error": "Transfer-Encoding (chunked) is not supported; send explicit Content-Length"},
                )
                return

            content_len = 0
            if content_len_values:
                if len(set(content_len_values)) > 1:
                    self._err_total += 1
                    await self._send_json(writer, 400, {"error": "Conflicting duplicate Content-Length headers"})
                    return
                cl_str = content_len_values[0]
                if not _CONTENT_LEN_RE.match(cl_str):
                    self._err_total += 1
                    await self._send_json(writer, 400, {"error": f"Invalid Content-Length: {cl_str!r}"})
                    return
                content_len = int(cl_str)
                if content_len > _MAX_BODY_BYTES:
                    self._err_total += 1
                    await self._send_json(writer, 413, {"error": f"Payload exceeds {_MAX_BODY_BYTES} bytes"})
                    return

            if not self._check_auth(headers, path):
                self._err_total += 1
                await self._send_json(writer, 401, {"error": "Unauthorized: missing or invalid Bearer token"})
                return

            # CSRF guard: browsers send text/plain, form-encoded, or body-less POSTs cross-origin
            # without a CORS preflight. Requiring application/json forces a preflight, which this
            # server only approves when --cors-allow-origin is set.
            if method == "POST":
                media_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if media_type != "application/json":
                    self._err_total += 1
                    await self._send_json(
                        writer,
                        415,
                        {"error": "POST requests must send 'Content-Type: application/json'"},
                    )
                    return

            raw_body = b""
            if content_len > 0:
                try:
                    raw_body = await asyncio.wait_for(reader.readexactly(content_len), timeout=60.0)
                except asyncio.TimeoutError:
                    self._err_total += 1
                    await self._send_json(writer, 408, {"error": "Timed out reading HTTP request body"})
                    return

            route_label = self._canonical_route_label(path)
            self._req_total += 1
            self._endpoint_counts[route_label] = self._endpoint_counts.get(route_label, 0) + 1

            # GET routes
            if method == "GET" and path == "/health":
                await self._send_json(writer, 200, await self.health_payload_async())
                return
            if method == "GET" and path == "/v1/models":
                snap = self.pool.status_snapshot()
                await self._send_json(writer, 200, {"object": "list", "data": snap["models"], "vram": snap})
                return
            if method == "GET" and path == "/metrics":
                await self._send_response(
                    writer,
                    200,
                    self.prometheus_metrics().encode("utf-8"),
                    content_type="text/plain; version=0.0.4; charset=utf-8",
                )
                return
            if method == "GET" and path == "/openapi.json":
                await self._send_json(writer, 200, _build_openapi_spec())
                return

            if method != "POST":
                self._err_total += 1
                await self._send_json(writer, 405, {"error": f"Method {method} not allowed for {path}"})
                return

            body: dict[str, Any] = {}
            if raw_body:
                try:
                    parsed_body = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_nan_constant)
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    self._err_total += 1
                    await self._send_json(writer, 400, {"error": f"Invalid JSON body: {exc}"})
                    return
                if not isinstance(parsed_body, dict):
                    self._err_total += 1
                    await self._send_json(writer, 400, {"error": "Request body must be a JSON object"})
                    return
                body = parsed_body

            if path == "/v1/models/trim":
                reclaimed = await self.pool.trim_idle_vmm()
                await self._send_json(writer, 200, {"ok": True, "reclaimed_mb": round(reclaimed, 2)})
                return

            if path.startswith("/v1/models/") and path.endswith("/load"):
                mname = path[len("/v1/models/") : -len("/load")].strip("/")
                res = await self.pool.load(mname)
                await self._send_json(writer, 200, {"ok": True, **res})
                return

            if path.startswith("/v1/models/") and path.endswith("/unload"):
                mname = path[len("/v1/models/") : -len("/unload")].strip("/")
                res = await self.pool.unload(mname, force=bool(body.get("force", False)))
                await self._send_json(writer, 200, {"ok": True, **res})
                return

            route_map = {
                "/v1/relax": self.handle_relax,
                "/v1/inverse-fold": self.handle_inverse_fold,
                "/v1/fold": self.handle_fold,
                "/v1/embed": self.handle_embed,
                "/v1/design": self.handle_design,
            }
            handler = route_map.get(path)
            if handler is None:
                self._err_total += 1
                await self._send_json(writer, 404, {"error": f"Unknown endpoint: {path}"})
                return

            want_stream = bool(body.get("stream", False)) or ("text/event-stream" in headers.get("accept", ""))
            req_id = f"req_{uuid.uuid4().hex[:12]}"

            if want_stream:
                sse_started = True
                await self._send_sse_headers(writer)
                await self._write_sse_event(
                    writer,
                    "started",
                    {
                        "request_id": req_id,
                        "endpoint": path,
                        "model": body.get("model") or body.get("engine") or path.split("/")[-1],
                    },
                )
                try:
                    result = await handler(body)
                    await self._write_sse_event(writer, "result", result)
                    await self._write_sse_event(
                        writer,
                        "done",
                        {
                            "request_id": req_id,
                            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        },
                    )
                except Exception as exc:
                    self._err_total += 1
                    try:
                        await self._write_sse_event(writer, "error", {"request_id": req_id, "error": str(exc)})
                    except Exception:
                        pass
                return

            result = await handler(body)
            await self._send_json(writer, 200, result)

        except asyncio.IncompleteReadError:
            pass
        except asyncio.LimitOverrunError:
            self._err_total += 1
            if not sse_started:
                await self._send_json(writer, 413, {"error": "Request exceeds line buffer limit"})
        except _PathPolicyError as exc:
            self._err_total += 1
            if not sse_started:
                await self._send_json(writer, 403, {"error": str(exc)})
        except VramBudgetError as exc:
            self._err_total += 1
            if not sse_started:
                await self._send_json(writer, 503, {"error": str(exc), "code": "vram_budget_exhausted"})
        except (ValueError, KeyError, TypeError) as exc:
            self._err_total += 1
            if not sse_started:
                await self._send_json(writer, 400, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._err_total += 1
            if not sse_started:
                await self._send_json(writer, 404, {"error": str(exc)})
        except Exception as exc:
            self._err_total += 1
            if not sse_started:
                await self._send_json(writer, 500, {"error": str(exc)})
        finally:
            if route_label:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                self._endpoint_latency_ms[route_label] = self._endpoint_latency_ms.get(route_label, 0.0) + elapsed_ms
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
