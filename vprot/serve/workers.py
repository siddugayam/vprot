"""Persistent resident GPU daemon wrappers for `vprot serve`."""
from __future__ import annotations

import asyncio
import collections
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from vprot.design.boltzgen.refold_bridge import (
    Af3DialectRefoldServer,
    Boltz2RefoldServer,
    _load_summary_confidences,
    _validate_design_id,
    _validate_no_newlines,
    build_af3_job_spec,
    normalize_cf_af3_dialect,
)
from vprot.design.boltzgen.runner import find_colabfold_cuda_binary
from vprot.hub import resolve_boltz2_weights_root, resolve_weight_path
from vprot.design.rfantibody.runner import find_native_binary
from vprot.runtime import native_library_env
from vprot.serve.vram_manager import DEFAULT_MODEL_SPECS

# Canonical `vprot-*` model name -> `cf-af3 --model=<dialect>` mapping.
def ensure_private_work_dir(work_root: Path | None, *subdirs: str) -> Path:
    """Create and return a 0700-isolated runtime directory for `vprot serve`."""
    root = Path(work_root).expanduser() if work_root is not None else (Path.cwd() / "tmp" / "vprot_serve")
    if os.name != "nt" and root.is_symlink():
        raise PermissionError(f"Refusing symlinked work_root directory: {root}")
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if os.name != "nt":
        st = root.lstat()
        if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
            raise PermissionError(
                f"work_root {root} is owned by uid {st.st_uid}, expected current uid {os.geteuid()}"
            )
        os.chmod(root, 0o700)
    cur = root
    for sub in subdirs:
        cur = cur / sub
        if os.name != "nt" and cur.is_symlink():
            raise PermissionError(f"Refusing symlinked work subdirectory: {cur}")
        cur.mkdir(parents=True, mode=0o700, exist_ok=True)
        if os.name != "nt":
            os.chmod(cur, 0o700)
    return cur


# Canonical `vprot-*` model name -> `cf-af3 --model=<dialect>` mapping.
CF_AF3_MODEL_DIALECTS: dict[str, str] = {
    "vprot-af3": "af3",
    "vprot-boltz2": "boltz2",
    "vprot-openfold3": "openbind0",
    "vprot-chai1": "chai1",
    "vprot-protenix2": "protenix2",
    "vprot-rf3": "rosettafold3",
    "vprot-openbind0": "openbind0",
    "vprot-opendde": "opendde",
    "vprot-opendde2": "opendde_v2",
    "vprot-intellifold2": "intellifold2",
    "vprot-mol1": "mol1",
    "vprot-helico": "helico",
}

# Supported ESMFold2 checkpoints for `third_party/colabfold-cuda/cf-ef2`.
EF2_VARIANTS: tuple[str, ...] = (
    "ef2-fast-600m",
    "ef2-fast-300m",
    "ef2-fast",
    "ef2",
    "ef2.1-fast",
    "ef2.1",
)

# Pre-populated local weight subdirs under `--weights-dir` for offline ESMFold2 startup.
_EF2_LOCAL_DIRS: dict[str, tuple[str, str]] = {
    "ef2-fast-600m": ("model-esmfold2-int5", "model-esmc-600m-int3"),
    "ef2-fast-300m": ("model-ef2-fast-300m-int5", "model-esmc-300m-int3"),
    "ef2-fast": ("af3am-esmfold2_fast", "af3am-esmc"),
    "ef2": ("af3am-esmfold2", "af3am-esmc"),
    "ef2.1-fast": ("af3am-esmfold2_1_fast", "af3am-esmc"),
    "ef2.1": ("af3am-esmfold2_1", "af3am-esmc"),
}


class WorkerError(RuntimeError):
    """Raised when a resident native GPU daemon fails or returns an error."""


class JsonStdioWorker:
    """Manages a persistent native C++/CUDA binary speaking newline-delimited JSON over stdio."""

    def __init__(
        self,
        model_name: str,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        startup_timeout_s: float = 120.0,
        stream_limit: int = 64 * 1024 * 1024,
    ) -> None:
        self.model_name = model_name
        self.cmd = list(cmd)
        self.env = env
        self.startup_timeout_s = startup_timeout_s
        self.stream_limit = stream_limit
        self._proc: asyncio.subprocess.Process | None = None
        self._io_lock = asyncio.Lock()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=120)
        self._stderr_task: asyncio.Task[None] | None = None
        self.vram_footprint_mb: float = 0.0
        self.ready_info: dict[str, Any] = {}

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def _stderr_summary(self) -> str:
        return "\n".join(self._stderr_tail)

    async def _drain_stderr(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        buf = ""
        try:
            while True:
                chunk = await self._proc.stderr.read(65536)
                if not chunk:
                    if buf.strip():
                        self._stderr_tail.append(buf.strip()[-4096:])
                    break
                text = chunk.decode("utf-8", errors="replace")
                buf += text
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    self._stderr_tail.append(line.rstrip()[-4096:])
                if len(buf) > 8192:
                    self._stderr_tail.append(buf[-4096:])
                    buf = ""
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def start(self) -> dict[str, Any]:
        if self.is_running:
            return dict(self.ready_info)

        proc_env = self.env if self.env is not None else native_library_env()
        self._stderr_tail.clear()
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self.cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=proc_env,
                limit=self.stream_limit,
            )
            self._stderr_task = asyncio.create_task(self._drain_stderr())

            assert self._proc.stdout is not None
            try:
                raw = await asyncio.wait_for(self._proc.stdout.readline(), timeout=self.startup_timeout_s)
            except asyncio.TimeoutError as exc:
                raise WorkerError(
                    f"Resident daemon '{self.model_name}' timed out after {self.startup_timeout_s:.1f}s "
                    f"waiting for ready banner.\nstderr:\n{self._stderr_summary()}"
                ) from exc

            if not raw:
                rc = await self._proc.wait()
                raise WorkerError(
                    f"Resident daemon '{self.model_name}' exited before ready (rc={rc}).\n"
                    f"cmd: {' '.join(self.cmd)}\nstderr:\n{self._stderr_summary()}"
                )

            line = raw.decode("utf-8", errors="replace").strip()
            try:
                info = json.loads(line)
            except json.JSONDecodeError as exc:
                raise WorkerError(
                    f"Resident daemon '{self.model_name}' emitted non-JSON startup line: {line!r}\n"
                    f"stderr:\n{self._stderr_summary()}"
                ) from exc

            if info.get("event") != "ready":
                raise WorkerError(f"Unexpected startup banner from '{self.model_name}': {info}")

            self.ready_info = info
            return dict(info)
        except BaseException:
            await self.stop()
            raise

    async def call(self, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
        desynced = False
        async with self._io_lock:
            if not self.is_running:
                raise WorkerError(f"Resident daemon '{self.model_name}' is not running")
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

            req = dict(payload)
            req_id = str(req.setdefault("id", uuid.uuid4().hex[:12]))
            wire = (json.dumps(req, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            try:
                self._proc.stdin.write(wire)
                await asyncio.wait_for(self._proc.stdin.drain(), timeout=min(15.0, max(1.0, timeout_s)))
                raw = await asyncio.wait_for(self._proc.stdout.readline(), timeout=timeout_s)
            except asyncio.TimeoutError as exc:
                desynced = True
                err = WorkerError(
                    f"Resident daemon '{self.model_name}' timed out after {timeout_s:.1f}s on op={req.get('op')}"
                )
                await self._terminate_locked()
                raise err from exc
            except (asyncio.CancelledError, ValueError, asyncio.LimitOverrunError, BrokenPipeError, ConnectionResetError) as exc:
                desynced = True
                await self._terminate_locked()
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise WorkerError(f"Resident daemon '{self.model_name}' stdio error: {exc}") from exc

            if not raw:
                rc = await self._proc.wait()
                await self._terminate_locked()
                raise WorkerError(
                    f"Resident daemon '{self.model_name}' exited unexpectedly (rc={rc}) during op={req.get('op')}.\n"
                    f"stderr:\n{self._stderr_summary()}"
                )

            line = raw.decode("utf-8", errors="replace").strip()
            try:
                resp = json.loads(line)
            except json.JSONDecodeError as exc:
                await self._terminate_locked()
                raise WorkerError(f"Malformed JSON reply from '{self.model_name}': {line[:200]!r}") from exc

            if resp.get("id") != req_id:
                await self._terminate_locked()
                raise WorkerError(
                    f"Mismatched response id from '{self.model_name}': expected {req_id!r}, got {resp.get('id')!r}"
                )
            if not resp.get("ok", False):
                raise WorkerError(str(resp.get("error", f"Daemon '{self.model_name}' returned ok=false")))
            return resp
        assert not desynced

    async def ping(self) -> dict[str, Any]:
        return await self.call({"op": "ping"}, timeout_s=15.0)

    async def trim(self) -> float:
        if not self.is_running:
            return 0.0
        resp = await self.call({"op": "trim"}, timeout_s=30.0)
        return float(resp.get("reclaimed_mb", 0.0))

    async def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None and not proc.stdin.is_closing():
                    proc.stdin.write(b'{"op":"quit"}\n')
                    await asyncio.wait_for(proc.stdin.drain(), timeout=2.0)
                    proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=4.0)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                        await proc.wait()
                    except Exception:
                        pass
        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except Exception:
                pass
        self._stderr_task = None

    async def stop(self) -> None:
        proc = self._proc
        if proc is not None and proc.returncode is None:
            # Try polite shutdown under lock with bounded wait; if lock is busy, terminate directly
            try:
                await asyncio.wait_for(self._io_lock.acquire(), timeout=2.0)
            except asyncio.TimeoutError:
                try:
                    proc.terminate()
                except Exception:
                    pass
                async with self._io_lock:
                    await self._terminate_locked()
                return
            try:
                await self._terminate_locked()
            finally:
                self._io_lock.release()
        else:
            async with self._io_lock:
                await self._terminate_locked()


class CfAf3DialectWorker:
    """Generic resident folding worker wrapping `Af3DialectRefoldServer` (`cf-af3 --model=<dialect> --serve`)."""

    def __init__(
        self,
        model_name: str,
        *,
        dialect: str | None = None,
        weights_dir: Path | None = None,
        recycles: int = 3,
        samples: int = 1,
        steps: int = 200,
        exact_fp32: bool = False,
        accept_model_terms: bool = False,
        extra_server_flags: list[str] | None = None,
        work_root: Path | None = None,
    ) -> None:
        self.model_name = model_name
        raw_dialect = dialect if dialect is not None else CF_AF3_MODEL_DIALECTS.get(model_name, model_name)
        self.dialect = normalize_cf_af3_dialect(raw_dialect)
        self.weights_dir = weights_dir
        self.recycles = recycles
        self.samples = samples
        self.steps = steps
        self.exact_fp32 = exact_fp32
        self.accept_model_terms = accept_model_terms
        self.extra_server_flags = list(extra_server_flags or [])
        self._work_root = work_root
        self._tmp_dir: Path | None = None
        self._server: Af3DialectRefoldServer | None = None
        self._lock = asyncio.Lock()
        spec = DEFAULT_MODEL_SPECS.get(model_name)
        self.vram_footprint_mb: float = spec.estimated_vram_mb if spec is not None else 3600.0

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._server._proc is not None and self._server._proc.poll() is None

    def _make_server(self, ipc_dir: Path) -> Af3DialectRefoldServer:
        return Af3DialectRefoldServer(
            ipc_dir,
            dialect=self.dialect,
            weights_dir=self.weights_dir,
            recycles=self.recycles,
            samples=self.samples,
            steps=self.steps,
            exact_fp32=self.exact_fp32,
            accept_model_terms=self.accept_model_terms,
            extra_server_flags=self.extra_server_flags,
        )

    async def start(self) -> dict[str, Any]:
        if self.is_running:
            return {"event": "ready", "model": self.model_name, "dialect": self.dialect}
        base_tmp = ensure_private_work_dir(self._work_root)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"{self.dialect}_serve_", dir=str(base_tmp)))
        srv = self._make_server(tmp_dir / "ipc")
        try:
            await asyncio.to_thread(srv.start)
        except BaseException:
            try:
                await asyncio.to_thread(srv.stop)
            except Exception:
                pass
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        self._tmp_dir = tmp_dir
        self._server = srv
        return {
            "event": "ready",
            "model": self.model_name,
            "dialect": self.dialect,
            "vmm_active": False,
        }

    async def ping(self) -> dict[str, Any]:
        return {"ok": self.is_running, "model": self.model_name, "dialect": self.dialect}

    async def trim(self) -> float:
        return 0.0

    async def call(self, payload: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
        async with self._lock:
            if not self.is_running or self._server is None or self._tmp_dir is None:
                raise WorkerError(f"{self.model_name} resident server is not running")
            t0 = time.monotonic()
            name = str(payload.get("name") or f"fold_{uuid.uuid4().hex[:8]}")
            chains = payload.get("sequences") or payload.get("chains")
            if not chains or not isinstance(chains, list):
                raise WorkerError(f"{self.model_name} fold requires non-empty 'sequences' list")
            seeds = payload.get("seeds") or [int(payload.get("seed", 42))]
            user_out = payload.get("out_path")
            out_path = Path(user_out) if user_out else (self._tmp_dir / f"{name}.cif")
            job_spec = build_af3_job_spec(
                name=name,
                chains=chains,
                seeds=seeds,
                constraints=payload.get("constraints"),
                bonded_atom_pairs=payload.get("bonded_atom_pairs"),
            )
            extra_featurise_flags: list[str] = []
            if payload.get("contacts"):
                extra_featurise_flags.append(f"--contacts={payload['contacts']}")
            if payload.get("contacts_top") is not None:
                extra_featurise_flags.append(f"--contacts-top={int(payload['contacts_top'])}")

            extra_job_flags: list[str] = []
            if payload.get("defaults"):
                extra_job_flags.append("--defaults")
            if payload.get("msa_draw"):
                extra_job_flags.append(f"--msa-draw={payload['msa_draw']}")

            try:
                res = await asyncio.to_thread(
                    self._server.refold_job_spec,
                    job_spec,
                    out_path,
                    recycles=payload.get("recycles"),
                    samples=payload.get("samples"),
                    steps=payload.get("steps"),
                    seed=payload.get("seed"),
                    extra_featurise_flags=extra_featurise_flags or None,
                    extra_job_flags=extra_job_flags or None,
                    timeout_s=timeout_s,
                )
                if not res.ok:
                    raise WorkerError(
                        f"{self.model_name} ({self.dialect}) folding failed (rc={res.exit_code}) for {name}"
                    )
                return_structure = bool(payload.get("return_structure", not user_out))
                out: dict[str, Any] = {
                    "ok": True,
                    "model": self.model_name,
                    "dialect": self.dialect,
                    "name": name,
                    "out_path": str(res.output_path),
                    "confidences": res.confidences,
                    "iptm": res.iptm,
                    "ptm": res.ptm,
                    "ranking_score": res.ranking_score,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                }
                if return_structure and res.output_path.is_file():
                    out["structure"] = res.output_path.read_text(encoding="utf-8", errors="replace")
                    out["format"] = res.output_path.suffix.lstrip(".") or "cif"
                return out
            finally:
                # Reclaim per-request featurised work dir & temp output file to prevent unbounded disk growth
                work_sub = self._tmp_dir / "ipc" / "work" / name
                if work_sub.is_dir():
                    shutil.rmtree(work_sub, ignore_errors=True)
                if not user_out:
                    out_path.unlink(missing_ok=True)
                    Path(f"{out_path.with_suffix('')}_summary_confidences.json").unlink(missing_ok=True)

    async def stop(self) -> None:
        async with self._lock:
            srv = self._server
            self._server = None
            tmp_dir = self._tmp_dir
            self._tmp_dir = None
            if srv is not None:
                await asyncio.to_thread(srv.stop)
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)


class Boltz2Worker(CfAf3DialectWorker):
    """Resident Boltz-2 folding worker wrapping `Boltz2RefoldServer` (`cf-af3 --model=boltz2 --serve`)."""

    def __init__(
        self,
        *,
        weights_dir: Path | None = None,
        recycles: int = 3,
        samples: int = 1,
        steps: int = 200,
        exact_fp32: bool = False,
        work_root: Path | None = None,
    ) -> None:
        super().__init__(
            "vprot-boltz2",
            dialect="boltz2",
            weights_dir=weights_dir,
            recycles=recycles,
            samples=samples,
            steps=steps,
            exact_fp32=exact_fp32,
            work_root=work_root,
        )

    def _make_server(self, ipc_dir: Path) -> Af3DialectRefoldServer:
        return Boltz2RefoldServer(
            ipc_dir,
            weights_dir=self.weights_dir,
            recycles=self.recycles,
            samples=self.samples,
            steps=self.steps,
            exact_fp32=self.exact_fp32,
        )


class EsmFold2Worker:
    """Resident ESMFold2 folding worker wrapping `third_party/colabfold-cuda/cf-ef2`.

    Launches `cf-ef2 - --fold-bundle=<trunk> --esmc-bundle=<tower> [--fast|--exact] --serve=<dir>`
    so both the ESM-C tower and ESMFold2 trunk stay resident in VRAM across requests.
    """

    def __init__(
        self,
        *,
        variant: str = "ef2-fast-600m",
        weights_dir: Path | None = None,
        fold_bundle: Path | None = None,
        esmc_bundle: Path | None = None,
        steps: int = 200,
        passes: int | None = None,
        exact_fp32: bool = False,
        work_root: Path | None = None,
        extra_server_flags: list[str] | None = None,
        startup_timeout_s: float = 180.0,
    ) -> None:
        if variant not in EF2_VARIANTS:
            raise ValueError(f"Unsupported ESMFold2 variant {variant!r}. Supported: {', '.join(EF2_VARIANTS)}")
        self.model_name = "vprot-esmfold2"
        self.variant = variant
        self.weights_dir = Path(weights_dir) if weights_dir is not None else None
        self.fold_bundle = Path(fold_bundle) if fold_bundle is not None else None
        self.esmc_bundle = Path(esmc_bundle) if esmc_bundle is not None else None
        self.steps = int(steps)
        self.passes = passes
        self.exact_fp32 = exact_fp32
        self._work_root = work_root
        self.extra_server_flags = list(extra_server_flags or [])
        self.startup_timeout_s = startup_timeout_s
        self._tmp_dir: Path | None = None
        self._serve_dir: Path | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._resolved_fold_bundle: Path | None = None
        self._resolved_esmc_bundle: Path | None = None
        self._job_counter = 0
        self._lock = asyncio.Lock()
        self.vram_footprint_mb: float = DEFAULT_MODEL_SPECS["vprot-esmfold2"].estimated_vram_mb

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _resolve_bundles(self) -> tuple[Path, Path]:
        if self.fold_bundle is not None and self.esmc_bundle is not None:
            return self.fold_bundle, self.esmc_bundle

        # Check pre-populated local bundles under weights_dir before invoking `fetch-weights`
        if self.weights_dir is not None and self.variant in _EF2_LOCAL_DIRS:
            trunk_sub, tower_sub = _EF2_LOCAL_DIRS[self.variant]
            t_dir = self.weights_dir / trunk_sub
            e_dir = self.weights_dir / tower_sub
            if t_dir.is_dir() and e_dir.is_dir():
                return t_dir, e_dir

        fetch_bin = find_colabfold_cuda_binary("fetch-weights")
        if fetch_bin is None:
            raise FileNotFoundError(
                "fetch-weights binary not found; build with `bash third_party/colabfold-cuda/build.sh featurise` "
                "or pass explicit fold_bundle and esmc_bundle."
            )
        cmd = [str(fetch_bin)]
        if self.weights_dir is not None:
            cmd.append(f"--weights-dir={self.weights_dir}")
        cmd.append(self.variant)
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise WorkerError(
                f"fetch-weights failed for {self.variant} (rc={proc.returncode}): {proc.stderr or proc.stdout}"
            )
        prefix = f"{self.variant}: "
        dirs = [
            Path(line[len(prefix) :].strip())
            for line in proc.stdout.splitlines()
            if line.startswith(prefix) and line[len(prefix) :].strip().startswith("/")
        ]
        if len(dirs) < 2:
            raise WorkerError(
                f"fetch-weights did not return [trunk, esmc] bundle paths for {self.variant}: {proc.stdout!r}"
            )
        return dirs[0], dirs[1]

    def _start_sync(self, serve_dir: Path) -> None:
        cf_ef2 = find_colabfold_cuda_binary("cf-ef2")
        if cf_ef2 is None:
            raise FileNotFoundError(
                "cf-ef2 binary not found; build with `bash third_party/colabfold-cuda/build.sh --archs=\"80 89 90 120\" ef2`."
            )
        trunk_dir, esmc_dir = self._resolve_bundles()
        self._resolved_fold_bundle = trunk_dir
        self._resolved_esmc_bundle = esmc_dir

        serve_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(cf_ef2),
            "-",
            f"--fold-bundle={trunk_dir}",
            f"--esmc-bundle={esmc_dir}",
            "--exact" if self.exact_fp32 else "--fast",
            f"--serve={serve_dir}",
        ]
        cmd.extend(self.extra_server_flags)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=native_library_env(),
        )
        self._proc = proc
        self._serve_dir = serve_dir

        deadline = time.monotonic() + self.startup_timeout_s
        assert proc.stdout is not None
        seen_lines: list[str] = []
        fd = proc.stdout.fileno()
        while True:
            rem_s = deadline - time.monotonic()
            if rem_s <= 0:
                self._stop_sync()
                raise TimeoutError(
                    f"cf-ef2 ({self.variant}) server did not report ready within {self.startup_timeout_s}s.\n"
                    + "".join(seen_lines[-20:])
                )
            ready, _, _ = select.select([fd], [], [], min(0.25, rem_s))
            if ready:
                line = proc.stdout.readline()
                if line:
                    seen_lines.append(line)
                    if "ef2: serving" in line:
                        return
                elif proc.poll() is not None:
                    raise RuntimeError(
                        f"cf-ef2 ({self.variant}) server exited early (rc={proc.returncode}):\n"
                        + "".join(seen_lines[-20:])
                    )
            elif proc.poll() is not None:
                rem = proc.stdout.read()
                if rem:
                    seen_lines.append(rem)
                raise RuntimeError(
                    f"cf-ef2 ({self.variant}) server exited early (rc={proc.returncode}):\n"
                    + "".join(seen_lines[-20:])
                )

    def _stop_sync(self) -> None:
        proc = self._proc
        serve_dir = self._serve_dir
        self._proc = None
        self._serve_dir = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if serve_dir is not None and serve_dir.is_dir():
                    quit_tmp = serve_dir / "zzzz_quit.job.tmp"
                    quit_job = serve_dir / "zzzz_quit.job"
                    try:
                        quit_tmp.write_text("quit\n", encoding="utf-8")
                        os.replace(quit_tmp, quit_job)
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5.0)
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

    def _run_job_sync(
        self,
        design_id: str,
        job_spec: dict[str, Any],
        out_path: Path,
        *,
        seed: int | None,
        steps: int | None,
        passes: int | None,
        defaults: bool,
        msa_draw: str | None,
        inputs_window: int | None,
        timeout_s: float,
    ) -> tuple[int, dict[str, Any]]:
        if self._proc is None or self._proc.poll() is not None or self._serve_dir is None:
            raise WorkerError("EsmFold2 resident server is not running")
        if self._resolved_fold_bundle is None:
            raise WorkerError("EsmFold2 fold bundle is not resolved")
        ef2_feat = find_colabfold_cuda_binary("ef2-featurise")
        if ef2_feat is None:
            raise FileNotFoundError(
                "ef2-featurise binary not found; build with `bash third_party/colabfold-cuda/build.sh featurise`."
            )

        safe_id = _validate_design_id(design_id)
        work_base = self._serve_dir / "work" / safe_id
        feat_dir = work_base / "feat"
        work_base.mkdir(parents=True, exist_ok=True)
        feat_dir.mkdir(parents=True, exist_ok=True)
        json_path = work_base / f"{safe_id}.json"
        json_path.write_text(json.dumps(job_spec, indent=2), encoding="utf-8")

        fcmd = [
            str(ef2_feat),
            str(feat_dir),
            f"--fold-bundle={self._resolved_fold_bundle}",
            f"--job={json_path}",
        ]
        if self.weights_dir is not None:
            local_ccd = self.weights_dir / "ccd" / "components.cif"
            if local_ccd.is_file():
                fcmd.append(f"--ccd={local_ccd}")
        fproc = subprocess.run(fcmd, check=False, capture_output=True, text=True)
        if fproc.returncode != 0:
            raise WorkerError(
                f"ef2-featurise failed for {safe_id} (rc={fproc.returncode}): {fproc.stderr or fproc.stdout}"
            )

        self._job_counter += 1
        job_id = f"{self._job_counter:06d}_{safe_id}"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        feat_str = _validate_no_newlines(str(feat_dir.resolve()), "featurised_dir")
        out_str = _validate_no_newlines(str(out_path.resolve()), "out_path")
        lines = [feat_str, f"--out={out_str}"]
        if seed is not None:
            lines.append(f"--seed={int(seed)}")
        if steps is not None:
            lines.append(f"--steps={int(steps)}")
        if passes is not None:
            lines.append(f"--passes={int(passes)}")
        if defaults:
            lines.append("--defaults")
        if msa_draw:
            lines.append(f"--msa-draw={_validate_no_newlines(str(msa_draw), 'msa_draw')}")
        if inputs_window is not None:
            lines.append(f"--inputs-window={int(inputs_window)}")

        tmp_job = self._serve_dir / f"{job_id}.job.tmp"
        final_job = self._serve_dir / f"{job_id}.job"
        done_file = self._serve_dir / f"{job_id}.done"
        tmp_job.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp_job, final_job)

        deadline = time.monotonic() + timeout_s
        empty_since: float | None = None
        while time.monotonic() < deadline:
            if done_file.is_file():
                try:
                    raw = done_file.read_text(encoding="utf-8").strip()
                except OSError:
                    raw = ""
                if not raw:
                    now = time.monotonic()
                    if empty_since is None:
                        empty_since = now
                    if now - empty_since < 1.0:
                        time.sleep(0.02)
                        continue
                code = int(raw or "1")
                conf = _load_summary_confidences(out_path) if code == 0 else {}
                return code, conf
            if self._proc.poll() is not None:
                raise WorkerError(
                    f"cf-ef2 ({self.variant}) server crashed while running job {job_id} (rc={self._proc.returncode})."
                )
            time.sleep(0.02)
        for orphan in (tmp_job, final_job):
            try:
                orphan.unlink(missing_ok=True)
            except OSError:
                pass
        raise TimeoutError(f"cf-ef2 ({self.variant}) job {job_id} timed out after {timeout_s}s.")

    async def start(self) -> dict[str, Any]:
        if self.is_running:
            return {"event": "ready", "model": self.model_name, "variant": self.variant}
        base_tmp = ensure_private_work_dir(self._work_root)
        tmp_dir = Path(tempfile.mkdtemp(prefix="ef2_serve_", dir=str(base_tmp)))
        try:
            await asyncio.to_thread(self._start_sync, tmp_dir / "ipc")
        except BaseException:
            try:
                await asyncio.to_thread(self._stop_sync)
            except Exception:
                pass
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        self._tmp_dir = tmp_dir
        return {
            "event": "ready",
            "model": self.model_name,
            "variant": self.variant,
            "vmm_active": False,
        }

    async def ping(self) -> dict[str, Any]:
        return {"ok": self.is_running, "model": self.model_name, "variant": self.variant}

    async def trim(self) -> float:
        return 0.0

    async def call(self, payload: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
        async with self._lock:
            if not self.is_running or self._tmp_dir is None:
                raise WorkerError("EsmFold2 resident server is not running")
            t0 = time.monotonic()
            name = str(payload.get("name") or f"ef2_{uuid.uuid4().hex[:8]}")
            chains = payload.get("sequences") or payload.get("chains")
            if not chains or not isinstance(chains, list):
                raise WorkerError("vprot-esmfold2 fold requires non-empty 'sequences' list")
            seed = payload.get("seed")
            use_defaults = bool(payload.get("defaults", False))
            if payload.get("steps") is not None:
                steps = int(payload["steps"])
            else:
                steps = None if use_defaults else self.steps
            passes_raw = payload.get("passes")
            if passes_raw is None and payload.get("recycles") is not None:
                passes_raw = int(payload["recycles"]) + 1
            elif passes_raw is None and not use_defaults:
                passes_raw = self.passes
            user_out = payload.get("out_path")
            out_path = Path(user_out) if user_out else (self._tmp_dir / f"{name}.pdb")
            job_spec = build_af3_job_spec(
                name=name,
                chains=chains,
                seeds=[int(seed)] if seed is not None else [0],
                bonded_atom_pairs=payload.get("bonded_atom_pairs"),
            )
            try:
                code, conf = await asyncio.to_thread(
                    self._run_job_sync,
                    name,
                    job_spec,
                    out_path,
                    seed=int(seed) if seed is not None else None,
                    steps=int(steps) if steps is not None else None,
                    passes=int(passes_raw) if passes_raw is not None else None,
                    defaults=bool(payload.get("defaults", False)),
                    msa_draw=payload.get("msa_draw"),
                    inputs_window=payload.get("inputs_window"),
                    timeout_s=timeout_s,
                )
                if code != 0 or not out_path.is_file():
                    raise WorkerError(f"vprot-esmfold2 ({self.variant}) folding failed (rc={code}) for {name}")
                return_structure = bool(payload.get("return_structure", not user_out))
                out: dict[str, Any] = {
                    "ok": True,
                    "model": self.model_name,
                    "variant": self.variant,
                    "name": name,
                    "out_path": str(out_path),
                    "confidences": conf,
                    "iptm": float(conf["iptm"]) if conf.get("iptm") is not None else None,
                    "ptm": float(conf["ptm"]) if conf.get("ptm") is not None else None,
                    "mean_plddt": float(conf["mean_plddt"]) if conf.get("mean_plddt") is not None else None,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                }
                if return_structure and out_path.is_file():
                    out["structure"] = out_path.read_text(encoding="utf-8", errors="replace")
                    out["format"] = out_path.suffix.lstrip(".") or "pdb"
                return out
            finally:
                work_sub = self._tmp_dir / "ipc" / "work" / name
                if work_sub.is_dir():
                    shutil.rmtree(work_sub, ignore_errors=True)
                if not user_out:
                    out_path.unlink(missing_ok=True)
                    Path(f"{out_path.with_suffix('')}_summary_confidences.json").unlink(missing_ok=True)

    async def stop(self) -> None:
        async with self._lock:
            tmp_dir = self._tmp_dir
            self._tmp_dir = None
            await asyncio.to_thread(self._stop_sync)
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)


class Af2Worker:
    """Resident AlphaFold2 folding worker wrapping `third_party/colabfold-cuda/cf-af2`."""

    def __init__(
        self,
        *,
        weights_dir: Path | None = None,
        model_name_af2: str = "model_1_multimer_v3",
        work_root: Path | None = None,
    ) -> None:
        self.model_name = "vprot-af2"
        self.weights_dir = weights_dir
        self.model_name_af2 = model_name_af2
        self._work_root = work_root
        self._cf_bin: Path | None = None
        self._af2_weights: Path | None = None
        self._running = False
        self._lock = asyncio.Lock()
        self.vram_footprint_mb: float = 2600.0

    @property
    def is_running(self) -> bool:
        return self._running

    async def start(self) -> dict[str, Any]:
        cf = find_colabfold_cuda_binary("cf-af2")
        if cf is None:
            raise WorkerError("cf-af2 binary not found; build third_party/colabfold-cuda/cf-af2 first.")
        try:
            import vprot.design.bindcraft2.cf_af2_predictor  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise WorkerError(
                "Resident AF2 folding requires vprot.design.bindcraft2 (install optional cuda12/cuda13 deps).",
            ) from exc
        af2_weights = self.weights_dir or resolve_weight_path(
            None,
            ("alphafold", "af2"),
            label="AlphaFold2 weights directory",
            expect_dir=True,
        )
        self._cf_bin = cf
        self._af2_weights = af2_weights
        self._running = True
        return {"event": "ready", "model": "vprot-af2", "binary": str(cf), "vmm_active": False}

    async def ping(self) -> dict[str, Any]:
        return {"ok": self._running, "model": "vprot-af2"}

    async def trim(self) -> float:
        return 0.0

    async def call(self, payload: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
        async with self._lock:
            if not self._running or self._cf_bin is None or self._af2_weights is None:
                raise WorkerError("AF2 worker is not running")
            t0 = time.monotonic()
            from vprot.design.bindcraft2.cf_af2_predictor import predict_complex_cf_af2  # type: ignore[import-not-found]

            sequences = payload.get("sequences") or []
            if not sequences:
                raise WorkerError("af2 fold requires non-empty 'sequences' list")
            chain_seqs = [str(s["sequence"]) for s in sequences if isinstance(s, dict) and s.get("sequence")]
            if not chain_seqs:
                raise WorkerError("af2 fold requires at least one protein sequence")
            model_ckpt = str(payload.get("checkpoint", self.model_name_af2))
            num_recycles = int(payload.get("recycles", 3))
            base_tmp = ensure_private_work_dir(self._work_root)
            user_out = payload.get("out_path")
            out_pdb = Path(user_out) if user_out else (base_tmp / f"af2_{uuid.uuid4().hex[:8]}.pdb")
            try:
                res = await asyncio.wait_for(
                    asyncio.to_thread(
                        predict_complex_cf_af2,
                        chain_seqs,
                        weights_dir=self._af2_weights,
                        model_name=model_ckpt,
                        num_recycles=num_recycles,
                        out_pdb=out_pdb,
                    ),
                    timeout=timeout_s,
                )
                out: dict[str, Any] = {
                    "ok": True,
                    "model": "vprot-af2",
                    "checkpoint": model_ckpt,
                    "out_path": str(out_pdb),
                    "metrics": res if isinstance(res, dict) else {},
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                }
                if bool(payload.get("return_structure", not user_out)) and out_pdb.is_file():
                    out["structure"] = out_pdb.read_text(encoding="utf-8", errors="replace")
                    out["format"] = "pdb"
                return out
            finally:
                if not user_out:
                    out_pdb.unlink(missing_ok=True)

    async def stop(self) -> None:
        async with self._lock:
            self._running = False
            try:
                from vprot.design.bindcraft2.cf_af2_predictor import shutdown_cf_af2_server  # type: ignore[import-not-found]

                await asyncio.to_thread(shutdown_cf_af2_server)
            except Exception:
                pass


def build_default_worker_factory(
    *,
    weights_dir: Path | str | None = None,
    precision: str = "fast",
    work_root: Path | str | None = None,
) -> Callable[[str], Any]:
    """Return a factory `(canonical_model_name) -> ResidentWorker` backed by native binaries."""
    wdir = Path(weights_dir) if weights_dir is not None else None
    wroot = Path(work_root) if work_root is not None else None
    prec_flag = "--exact" if precision == "exact" else "--fast"

    def _need_bin(name: str) -> str:
        p = find_native_binary(name)
        if p is None:
            raise FileNotFoundError(
                f"Native CUDA binary '{name}' not found. Build with CMake or run `vprot fetch --all`."
            )
        return str(p)

    def factory(model_name: str) -> Any:
        if model_name == "vprot-relax":
            return JsonStdioWorker("vprot-relax", [_need_bin("vprot-relax"), "--serve"])

        if model_name == "vprot-mpnn":
            w = resolve_weight_path(
                None,
                ("rfantibody/proteinmpnn_v48_020.cudw", "proteinmpnn_v48_020.cudw"),
                weights_dir=wdir,
                label="ProteinMPNN weights",
                hint="Run `vprot weights setup`.",
            )
            return JsonStdioWorker(
                "vprot-mpnn",
                [_need_bin("vprot-mpnn"), "serve", "--weights", str(w), "--model-name", "vprot-mpnn"],
            )

        if model_name == "vprot-solublempnn":
            w = resolve_weight_path(
                None,
                (
                    "boltzgen/solublempnn_v48_020.cudw",
                    "solublempnn/solublempnn_v48_020.cudw",
                    "rfantibody/solublempnn_v48_020.cudw",
                    "solublempnn_v48_020.cudw",
                ),
                weights_dir=wdir,
                label="SolubleMPNN weights",
            )
            return JsonStdioWorker(
                "vprot-solublempnn",
                [_need_bin("vprot-mpnn"), "serve", "--weights", str(w), "--model-name", "vprot-solublempnn"],
            )

        if model_name == "vprot-abmpnn":
            w = resolve_weight_path(
                None,
                ("germinal/abmpnn.cudw", "abmpnn.cudw", "rfantibody/proteinmpnn_v48_020.cudw"),
                weights_dir=wdir,
                label="AbMPNN weights",
            )
            return JsonStdioWorker(
                "vprot-abmpnn",
                [_need_bin("vprot-mpnn"), "serve", "--weights", str(w), "--model-name", "vprot-abmpnn"],
            )

        if model_name == "vprot-boltzif":
            w = resolve_weight_path(
                None,
                ("boltzgen/boltzgen1_ifold.cudw", "boltzgen1_ifold.cudw"),
                weights_dir=wdir,
                label="BoltzIF weights",
            )
            return JsonStdioWorker("vprot-boltzif", [_need_bin("vprot-boltzif"), "serve", "--weights", str(w)])

        if model_name == "vprot-rf2":
            rf2_w = resolve_weight_path(
                None,
                ("rfantibody/rf2_ab.cudw", "rf2_ab.cudw"),
                weights_dir=wdir,
                label="RF2_Ab weights",
            )
            return JsonStdioWorker("vprot-rf2", [_need_bin("vprot-rfab"), "serve", "--rf2-weights", str(rf2_w), prec_flag])

        if model_name == "vprot-rfantibody":
            rfd_w = resolve_weight_path(
                None,
                ("rfantibody/rfdiffusion_ab.cudw", "rfdiffusion_ab.cudw"),
                weights_dir=wdir,
                label="RFdiffusion_Ab weights",
            )
            mpnn_w = resolve_weight_path(
                None,
                ("rfantibody/proteinmpnn_v48_020.cudw", "proteinmpnn_v48_020.cudw"),
                weights_dir=wdir,
                label="ProteinMPNN weights",
            )
            rf2_w = resolve_weight_path(
                None,
                ("rfantibody/rf2_ab.cudw", "rf2_ab.cudw"),
                weights_dir=wdir,
                label="RF2_Ab weights",
            )
            return JsonStdioWorker(
                "vprot-rfantibody",
                [
                    _need_bin("vprot-rfab"),
                    "serve",
                    "--rfdiff-weights",
                    str(rfd_w),
                    "--mpnn-weights",
                    str(mpnn_w),
                    "--rf2-weights",
                    str(rf2_w),
                    prec_flag,
                ],
            )

        if model_name == "vprot-boltzgen":
            bg_w = resolve_weight_path(
                None,
                ("boltzgen/boltzgen1_diverse.cudw", "boltzgen1_diverse.cudw"),
                weights_dir=wdir,
                label="BoltzGen-1 weights",
            )
            if_w = resolve_weight_path(
                None,
                ("boltzgen/boltzgen1_ifold.cudw", "boltzgen1_ifold.cudw"),
                weights_dir=wdir,
                label="BoltzIF weights",
                required=False,
            )
            cmd = [_need_bin("vprot-boltzgen"), "serve", "--weights", str(bg_w), prec_flag]
            if if_w is not None:
                cmd.extend(["--if-weights", str(if_w)])
            return JsonStdioWorker("vprot-boltzgen", cmd)

        if model_name == "vprot-boltz2":
            b2_w = resolve_boltz2_weights_root(None, weights_dir=wdir, required=False)
            return Boltz2Worker(
                weights_dir=b2_w or wdir,
                exact_fp32=(precision == "exact"),
                work_root=wroot,
            )

        if model_name in CF_AF3_MODEL_DIALECTS:
            dialect = CF_AF3_MODEL_DIALECTS[model_name]
            cf_w = resolve_weight_path(
                None,
                ("localfold", "colabfold", dialect),
                weights_dir=wdir,
                label=f"{model_name} weights directory",
                expect_dir=True,
                required=False,
            )
            return CfAf3DialectWorker(
                model_name,
                dialect=dialect,
                weights_dir=cf_w or wdir,
                exact_fp32=(precision == "exact"),
                work_root=wroot,
            )

        if model_name == "vprot-esmfold2":
            ef2_w = resolve_weight_path(
                None,
                ("localfold", "esmfold2", "ef2"),
                weights_dir=wdir,
                label="ESMFold2 weights directory",
                expect_dir=True,
                required=False,
            )
            return EsmFold2Worker(
                weights_dir=ef2_w or wdir,
                exact_fp32=(precision == "exact"),
                work_root=wroot,
            )

        if model_name == "vprot-af2":
            af2_w = resolve_weight_path(
                None,
                ("alphafold", "af2"),
                weights_dir=wdir,
                label="AlphaFold2 weights directory",
                expect_dir=True,
                required=False,
            )
            return Af2Worker(weights_dir=af2_w, work_root=wroot)

        # Wave 1 native C++/CUDA pLMs (`vprot-esmc`, `vprot-progen2`)
        if model_name == "vprot-esmc":
            w = resolve_weight_path(
                None,
                ("plm/esmc_300m.cudw", "plm/esmc_600m.cudw", "plm/esmc_6b.cudw", "esmc_300m.cudw"),
                weights_dir=wdir,
                label="ESM-C weights",
            )
            return JsonStdioWorker(
                "vprot-esmc",
                [_need_bin("vprot-esmc"), "serve", "--weights", str(w), prec_flag, "--model-name", "vprot-esmc"],
            )

        if model_name == "vprot-progen2":
            w = resolve_weight_path(
                None,
                (
                    "plm/progen2_small.cudw",
                    "plm/progen2_medium.cudw",
                    "plm/progen2_base.cudw",
                    "plm/progen2_large.cudw",
                    "plm/progen2_xlarge.cudw",
                    "progen2_small.cudw",
                ),
                weights_dir=wdir,
                label="ProGen2 weights",
            )
            return JsonStdioWorker(
                "vprot-progen2",
                [
                    _need_bin("vprot-progen2"),
                    "serve",
                    "--weights",
                    str(w),
                    prec_flag,
                    "--model-name",
                    "vprot-progen2",
                ],
            )

        # Wave 1 native C++/CUDA inverse folding (`vprot-esm-if1`, `vprot-caliby`)
        if model_name == "vprot-esm-if1":
            w = resolve_weight_path(
                None,
                ("invfold/esm_if1.cudw", "esm_if1.cudw"),
                weights_dir=wdir,
                label="ESM-IF1 weights",
            )
            return JsonStdioWorker(
                "vprot-esm-if1",
                [
                    _need_bin("vprot-esm-if1"),
                    "serve",
                    "--weights",
                    str(w),
                    prec_flag,
                    "--model-name",
                    "vprot-esm-if1",
                ],
            )

        if model_name == "vprot-caliby":
            w = resolve_weight_path(
                None,
                ("invfold/caliby.cudw", "caliby.cudw"),
                weights_dir=wdir,
                label="Caliby weights",
            )
            return JsonStdioWorker(
                "vprot-caliby",
                [
                    _need_bin("vprot-caliby"),
                    "serve",
                    "--weights",
                    str(w),
                    prec_flag,
                    "--model-name",
                    "vprot-caliby",
                ],
            )

        # Wave 1 native C++/CUDA general RFdiffusion v1 & AF2 Initial Guess
        if model_name == "vprot-rfdiff1":
            w = resolve_weight_path(
                None,
                (
                    "rfdiff1/base_ckpt.cudw",
                    "rfdiff1/complex_base_ckpt.cudw",
                    "rfdiff1/rfdiff1_base.cudw",
                    "base_ckpt.cudw",
                ),
                weights_dir=wdir,
                label="RFdiffusion v1 weights",
            )
            return JsonStdioWorker(
                "vprot-rfdiff1",
                [_need_bin("vprot-rfdiff1"), "serve", "--weights", str(w), prec_flag],
            )

        if model_name == "vprot-af2ig":
            af2_w = resolve_weight_path(
                None,
                ("alphafold", "af2"),
                weights_dir=wdir,
                label="AlphaFold2 weights directory (AF2 Initial Guess)",
                expect_dir=True,
                required=False,
            )
            cmd = [sys.executable, "-m", "vprot.design.af2ig", "serve"]
            if af2_w is not None:
                cmd.extend(["--weights-dir", str(af2_w)])
            cmd.extend(["--checkpoint", "model_1_ptm", prec_flag])
            return JsonStdioWorker("vprot-af2ig", cmd)

        # Wave 2A native C++/CUDA binder design (`vprot-pxdesign`) & folding (`vprot-atlasfold`)
        if model_name == "vprot-pxdesign":
            w = resolve_weight_path(
                None,
                ("pxdesign/pxdesign_v0.1.0.cudw", "pxdesign_v0.1.0.cudw"),
                weights_dir=wdir,
                label="PXDesign weights",
            )
            return JsonStdioWorker(
                "vprot-pxdesign",
                [_need_bin("vprot-pxdesign"), "serve", "--weights", str(w), prec_flag],
            )

        if model_name == "vprot-atlasfold":
            lm_w = resolve_weight_path(
                None,
                ("atlasfold/atlaslm_3b.cudw", "atlaslm_3b.cudw"),
                weights_dir=wdir,
                label="AtlasLM-3B weights",
            )
            fold_w = resolve_weight_path(
                None,
                (
                    "atlasfold/atlasfold_multimer.cudw",
                    "atlasfold/atlasfold_monomer.cudw",
                    "atlasfold_multimer.cudw",
                    "atlasfold_monomer.cudw",
                ),
                weights_dir=wdir,
                label="AtlasFold weights",
            )
            return JsonStdioWorker(
                "vprot-atlasfold",
                [
                    _need_bin("vprot-atlasfold"),
                    "serve",
                    "--lm",
                    str(lm_w),
                    "--weights",
                    str(fold_w),
                    prec_flag,
                    "--model-name",
                    "vprot-atlasfold",
                ],
            )

        if model_name == "vprot-genie3":
            w = resolve_weight_path(
                None,
                ("genie3/genie3_v1.cudw", "genie3_v1.cudw"),
                weights_dir=wdir,
                label="Genie 3 weights",
            )
            return JsonStdioWorker(
                "vprot-genie3",
                [_need_bin("vprot-genie3"), "serve", "--weights", str(w), prec_flag],
            )

        if model_name == "vprot-rfd3":
            w = resolve_weight_path(
                None,
                ("rfd3/rfd3_latest.cudw", "rfd3_latest.cudw"),
                weights_dir=wdir,
                label="RFdiffusion3 weights",
            )
            return JsonStdioWorker(
                "vprot-rfd3",
                [
                    _need_bin("vprot-rfd3"),
                    "serve",
                    "--weights",
                    str(w),
                    prec_flag,
                    "--model-name",
                    "vprot-rfd3",
                ],
            )

        if model_name == "vprot-complexa":
            w = resolve_weight_path(
                None,
                ("complexa/complexa_binder.cudw", "complexa_binder.cudw"),
                weights_dir=wdir,
                label="Proteina-Complexa denoiser weights",
            )
            ae_w = resolve_weight_path(
                None,
                ("complexa/complexa_ae.cudw", "complexa_ae.cudw"),
                weights_dir=wdir,
                label="Proteina-Complexa AE weights",
            )
            return JsonStdioWorker(
                "vprot-complexa",
                [
                    _need_bin("vprot-complexa"),
                    "serve",
                    "--weights",
                    str(w),
                    "--ae",
                    str(ae_w),
                    prec_flag,
                ],
            )

        # Wave 2B native C++/CUDA differentiable binder hallucination (`vprot-ef2inv`)
        if model_name == "vprot-ef2inv":
            esmc_w = resolve_weight_path(
                None,
                (
                    "ef2inv/esmc_6b.cudw",
                    "ef2inv/esmc_600m.cudw",
                    "ef2inv/esmc_300m.cudw",
                    "esmc_6b.cudw",
                    "esmc_300m.cudw",
                ),
                weights_dir=wdir,
                label="ESMFold2-Inv ESM-C weights",
            )
            ef2_w = resolve_weight_path(
                None,
                (
                    "ef2inv/ef2_fast.cudw",
                    "ef2inv/ef2_fast_600m.cudw",
                    "ef2inv/ef2_fast_300m.cudw",
                    "ef2_fast.cudw",
                    "ef2_fast_300m.cudw",
                ),
                weights_dir=wdir,
                label="ESMFold2-Inv trunk weights",
            )
            ef2_alt_w = resolve_weight_path(
                None,
                ("ef2inv/ef2_fast_cutoff2025.cudw",),
                weights_dir=wdir,
                label="ESMFold2-Inv alternate trunk weights",
                required=False,
            )
            cmd = [
                _need_bin("vprot-ef2inv"),
                "serve",
                "--esmc",
                str(esmc_w),
                "--ef2",
                str(ef2_w),
            ]
            if ef2_alt_w is not None:
                cmd.extend(["--ef2-alt", str(ef2_alt_w)])
            cf_ef2 = find_colabfold_cuda_binary("cf-ef2")
            if cf_ef2 is not None:
                cmd.extend(["--cf-ef2", str(cf_ef2)])
            cmd.append(prec_flag)
            return JsonStdioWorker("vprot-ef2inv", cmd)

        if model_name == "vprot-mosaic":
            bundle_dir = resolve_weight_path(
                None,
                ("mosaic/af3am-boltz2", "localfold/af3am-boltz2", "boltz2/af3am-boltz2"),
                weights_dir=wdir,
                label="Mosaic Boltz-2 bundle directory",
                expect_dir=True,
            )
            return JsonStdioWorker(
                "vprot-mosaic",
                [
                    _need_bin("vprot-mosaic"),
                    "serve",
                    "--bundle",
                    str(bundle_dir),
                    "--family",
                    "boltz2",
                    prec_flag,
                ],
            )

        raise KeyError(f"Unsupported resident model: {model_name!r}")

    return factory
