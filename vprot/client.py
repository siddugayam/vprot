"""Zero-dependency Python SDK client (`VProtClient`) for `vprot serve`."""
from __future__ import annotations

import http.client
import ipaddress
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterator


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


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Stdlib `HTTPConnection` bound to a local `AF_UNIX` domain socket."""

    def __init__(self, unix_socket: str, timeout: float = 300.0) -> None:
        super().__init__("localhost", port=80, timeout=timeout)
        self._unix_socket = unix_socket

    def connect(self) -> None:
        if not hasattr(socket, "AF_UNIX"):
            raise RuntimeError("Unix domain sockets are not supported on this platform")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
            sock.settimeout(self.timeout)
        try:
            sock.connect(self._unix_socket)
        except BaseException:
            sock.close()
            raise
        self.sock = sock


class VProtClientError(RuntimeError):
    """Raised when a `vprot serve` HTTP call returns a non-2xx status."""

    def __init__(self, status: int, message: str, body: Any = None) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.body = body


class VProtClient:
    """Thin typed Python client for a running `vprot serve` daemon.

    Example:
        >>> with VProtClient("http://127.0.0.1:8000") as client:
        ...     print(client.health()["loaded_models"])
        ...     res = client.inverse_fold(pdb_path="vhh.pdb", model="vprot-mpnn", num_seqs=8)
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout_s: float = 300.0,
        api_key: str | None = None,
        api_key_file: str | Path | None = None,
        unix_socket: str | Path | None = None,
    ) -> None:
        resolved_uds: Path | None = Path(unix_socket).expanduser() if unix_socket is not None else None
        if base_url.startswith(("unix://", "http+unix://")):
            parsed_u = urllib.parse.urlsplit(base_url)
            raw_sock = urllib.parse.unquote(parsed_u.netloc + parsed_u.path) if parsed_u.netloc else parsed_u.path
            if not raw_sock:
                raise ValueError(f"Unix socket URL must specify a socket path, got {base_url!r}")
            resolved_uds = Path(raw_sock).expanduser()
            base_url = "http://localhost"

        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"base_url must use http://, https://, or unix:// scheme, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.unix_socket: Path | None = resolved_uds
        self.timeout_s = float(timeout_s)
        if api_key is not None and api_key_file is not None:
            raise ValueError("Pass either api_key or api_key_file, not both")
        if api_key is not None:
            self.api_key: str | None = api_key
        elif api_key_file is not None:
            tok = Path(api_key_file).expanduser().read_text(encoding="utf-8").strip()
            if not tok:
                raise ValueError(f"api_key_file is empty: {api_key_file}")
            self.api_key = tok
        else:
            env_tok = os.environ.get("VPROT_API_KEY", "").strip()
            self.api_key = env_tok or None
        # A local `vprot serve` must never be reached through HTTP(S)_PROXY: cluster login
        # nodes often export a proxy without NO_PROXY, which breaks or leaks loopback calls.
        # `stream_post` already connects directly, so this keeps both paths consistent.
        if self.unix_socket is not None or _is_loopback_host(parsed.hostname):
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        else:
            self._opener = urllib.request.build_opener()

    def __enter__(self) -> VProtClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        return None

    def _headers(self, *, accept: str = "application/json") -> dict[str, str]:
        hdrs = {"Content-Type": "application/json", "Accept": accept}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        data = json.dumps(payload, allow_nan=False).encode("utf-8") if payload is not None else None
        eff_timeout = timeout_s or self.timeout_s
        if self.unix_socket is not None:
            conn = _UnixHTTPConnection(str(self.unix_socket), timeout=eff_timeout)
            try:
                conn.request(method, path, body=data, headers=self._headers())
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                if not (200 <= resp.status < 300):
                    try:
                        parsed_err = json.loads(raw)
                        msg = str(parsed_err.get("error", raw)) if isinstance(parsed_err, dict) else raw
                    except json.JSONDecodeError:
                        parsed_err = raw
                        msg = raw or f"HTTP {resp.status}"
                    raise VProtClientError(int(resp.status), msg, parsed_err)
                return json.loads(raw) if raw.strip() else {}
            finally:
                conn.close()

        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with self._opener.open(req, timeout=eff_timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                msg = str(parsed.get("error", raw)) if isinstance(parsed, dict) else raw
            except json.JSONDecodeError:
                parsed = raw
                msg = raw or str(exc)
            raise VProtClientError(int(exc.code), msg, parsed) from exc

    def stream_post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """POST with `stream=True` and yield parsed Server-Sent Events `{"event": ..., "data": ...}`."""
        parsed_url = urllib.parse.urlsplit(f"{self.base_url}{path}")
        eff_timeout = timeout_s or self.timeout_s
        if self.unix_socket is not None:
            conn: http.client.HTTPConnection = _UnixHTTPConnection(str(self.unix_socket), timeout=eff_timeout)
        else:
            host = parsed_url.hostname or "127.0.0.1"
            port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
            conn_cls = http.client.HTTPSConnection if parsed_url.scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(host, port, timeout=eff_timeout)
        try:
            body_obj = dict(payload)
            body_obj["stream"] = True
            body_bytes = json.dumps(body_obj, allow_nan=False).encode("utf-8")
            req_path = parsed_url.path + (f"?{parsed_url.query}" if parsed_url.query else "")
            conn.request("POST", req_path, body=body_bytes, headers=self._headers(accept="text/event-stream"))
            resp = conn.getresponse()
            if resp.status != 200:
                err_raw = resp.read().decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(err_raw)
                    msg = str(parsed.get("error", err_raw)) if isinstance(parsed, dict) else err_raw
                except json.JSONDecodeError:
                    parsed = err_raw
                    msg = err_raw
                raise VProtClientError(int(resp.status), msg, parsed)

            event_name = "message"
            data_lines: list[str] = []

            def _make_event(ev: str, dlines: list[str]) -> dict[str, Any]:
                joined = "\n".join(dlines)
                try:
                    data_val: Any = json.loads(joined)
                except json.JSONDecodeError:
                    data_val = joined
                return {"event": ev, "data": data_val}

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    if data_lines:
                        yield _make_event(event_name, data_lines)
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        yield _make_event(event_name, data_lines)
                    event_name = "message"
                    data_lines = []
                elif line.startswith(":"):
                    continue  # SSE comment / keepalive
                elif line.startswith("event:"):
                    val = line[len("event:") :]
                    event_name = val[1:] if val.startswith(" ") else val
                elif line.startswith("data:"):
                    val = line[len("data:") :]
                    data_lines.append(val[1:] if val.startswith(" ") else val)
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # High-level endpoints
    # ------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def models(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/models")

    def metrics_text(self) -> str:
        url = f"{self.base_url}/metrics"
        req = urllib.request.Request(url, headers=self._headers(accept="text/plain"), method="GET")
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            raise VProtClientError(int(exc.code), raw or str(exc), raw) from exc

    def load_model(self, model: str) -> dict[str, Any]:
        return self._request_json("POST", f"/v1/models/{urllib.parse.quote(model, safe='')}/load", {})

    def unload_model(self, model: str, *, force: bool = False) -> dict[str, Any]:
        return self._request_json(
            "POST",
            f"/v1/models/{urllib.parse.quote(model, safe='')}/unload",
            {"force": force},
        )

    def trim_vmm(self) -> dict[str, Any]:
        return self._request_json("POST", "/v1/models/trim", {})

    def relax(
        self,
        *,
        pdb: str | None = None,
        pdb_path: str | Path | None = None,
        out_path: str | Path | None = None,
        n_relax: int = 1,
        seed: int = 0,
        score: bool = False,
        target_chain: str = "A",
        binder_chain: str = "B",
        amber_de: bool = False,
        return_pdb: bool | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "n_relax": n_relax,
            "seed": seed,
            "score": score,
            "target_chain": target_chain,
            "binder_chain": binder_chain,
            "amber_de": amber_de,
            **extra,
        }
        if pdb is not None:
            payload["pdb"] = pdb
        if pdb_path is not None:
            payload["pdb_path"] = str(pdb_path)
        if out_path is not None:
            payload["out_path"] = str(out_path)
        if return_pdb is not None:
            payload["return_pdb"] = return_pdb
        return self._request_json("POST", "/v1/relax", payload)

    def inverse_fold(
        self,
        *,
        model: str = "vprot-mpnn",
        pdb: str | None = None,
        pdb_path: str | Path | None = None,
        pdbs: list[str | Path] | None = None,
        op: str = "design",
        num_seqs: int = 1,
        temp: float | None = None,
        omit: str | None = None,
        seed: int = 42,
        greedy: bool | None = None,
        chain: str | None = None,
        sequence: str | None = None,
        loops: str | None = None,
        chains_to_design: str | None = None,
        design_positions: str | None = None,
        binder_chain: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Run inverse folding or sequence scoring via `POST /v1/inverse-fold`.

        Supported models: `vprot-mpnn`, `vprot-solublempnn`, `vprot-abmpnn`,
        `vprot-boltzif`, `vprot-esm-if1`, `vprot-caliby`.
        """
        payload: dict[str, Any] = {
            "model": model,
            "op": op,
            "num_seqs": num_seqs,
            "seed": seed,
            **extra,
        }
        if omit is not None:
            payload["omit"] = omit
        if temp is not None:
            payload["temp"] = temp
        if pdb is not None:
            payload["pdb"] = pdb
        if pdb_path is not None:
            payload["pdb_path"] = str(pdb_path)
        if pdbs is not None:
            payload["pdbs"] = [str(p) for p in pdbs]
        if greedy is not None:
            payload["greedy"] = greedy
        if chain is not None:
            payload["chain"] = chain
        if sequence is not None:
            payload["sequence"] = sequence
        if loops is not None:
            payload["loops"] = loops
        if chains_to_design is not None:
            payload["chains_to_design"] = chains_to_design
        if design_positions is not None:
            payload["design_positions"] = design_positions
        if binder_chain is not None:
            payload["binder_chain"] = binder_chain
        return self._request_json("POST", "/v1/inverse-fold", payload)

    def fold(
        self,
        *,
        model: str = "vprot-boltz2",
        sequences: list[dict[str, Any]] | None = None,
        pdb: str | None = None,
        pdb_path: str | Path | None = None,
        out_path: str | Path | None = None,
        name: str | None = None,
        recycles: int | None = None,
        samples: int | None = None,
        steps: int | None = None,
        passes: int | None = None,
        seed: int = 42,
        **extra: Any,
    ) -> dict[str, Any]:
        """Run structure prediction or initial-guess scoring via `POST /v1/fold`.

        Supported models:
          - `cf-af3` dialects: `vprot-boltz2` (default), `vprot-af3`, `vprot-openfold3`,
            `vprot-chai1`, `vprot-protenix2`, `vprot-rf3`, `vprot-openbind0`,
            `vprot-opendde`, `vprot-opendde2`, `vprot-intellifold2`, `vprot-mol1`, `vprot-helico`
          - `cf-ef2`: `vprot-esmfold2`
          - `cf-af2`: `vprot-af2`
          - Native antibody / interface models: `vprot-rf2`, `vprot-af2ig`
        """
        payload: dict[str, Any] = {"model": model, "seed": seed, **extra}
        if recycles is not None:
            payload["recycles"] = recycles
        if sequences is not None:
            payload["sequences"] = sequences
        if pdb is not None:
            payload["pdb"] = pdb
        if pdb_path is not None:
            payload["pdb_path"] = str(pdb_path)
        if out_path is not None:
            payload["out_path"] = str(out_path)
        if name is not None:
            payload["name"] = name
        if samples is not None:
            payload["samples"] = samples
        if steps is not None:
            payload["steps"] = steps
        if passes is not None:
            payload["passes"] = passes
        return self._request_json("POST", "/v1/fold", payload)

    def embed(
        self,
        *,
        model: str = "vprot-esmc",
        sequence: str | None = None,
        sequences: list[str] | None = None,
        op: str = "embed",
        layer: int = -1,
        pool: str = "mean",
        masked: bool | None = None,
        prompt: str | None = None,
        max_new_tokens: int | None = None,
        num_samples: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        greedy: bool | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Extract pLM embeddings, score sequences, or generate with `POST /v1/embed`.

        Supported models:
          - `vprot-esmc` (default): `op="embed"` or `op="score"`
          - `vprot-progen2`: `op="embed"`, `op="score"`, or `op="generate"`
        """
        payload: dict[str, Any] = {"model": model, "op": op, **extra}
        if sequence is not None:
            payload["sequence"] = sequence
        if sequences is not None:
            payload["sequences"] = list(sequences)
        if op == "embed":
            payload["layer"] = layer
            payload["pool"] = pool
        if masked is not None:
            payload["masked"] = masked
        if prompt is not None:
            payload["prompt"] = prompt
        if max_new_tokens is not None:
            payload["max_new_tokens"] = max_new_tokens
        if num_samples is not None:
            payload["num_samples"] = num_samples
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if seed is not None:
            payload["seed"] = seed
        if greedy is not None:
            payload["greedy"] = greedy
        return self._request_json("POST", "/v1/embed", payload)

    def design(
        self,
        *,
        engine: str = "vprot-rfantibody",
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._request_json("POST", "/v1/design", {"engine": engine, **kwargs})

    def design_stream(
        self,
        *,
        engine: str = "vprot-rfantibody",
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        return self.stream_post("/v1/design", {"engine": engine, **kwargs})
