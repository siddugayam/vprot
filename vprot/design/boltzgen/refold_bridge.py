"""Resident & one-shot AF3-dialect refolding bridge over `third_party/colabfold-cuda/cf-af3`.

Supports all native `cf-af3 --model=<dialect>` checkpoints (`af3`, `boltz2`, `chai1`,
`protenix2`, `rosettafold3`, `openbind0`, `opendde`, `opendde_v2`, `intellifold2`,
`mol1`, `helico`) in two modes:
  1. One-shot standalone refolding (`cf-af3 --model=<dialect> --job=<job.json> --out=<out.cif>`),
     which featurises and folds in a single process.
  2. Resident weight-pinned server (`Af3DialectRefoldServer`, with backwards-compatible
     subclass `Boltz2RefoldServer`), which launches `cf-af3 --model=<dialect> --serve=<dir>`
     once so weights stay resident in VRAM across a batch of folding jobs, using
     `af3-featurise --family=<dialect>` + atomic `<id>.job` drops.
"""

from __future__ import annotations

import json
import os
import re
import select
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vprot.design.boltzgen.runner import find_colabfold_cuda_binary

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# All `--model=` checkpoints supported natively by `third_party/colabfold-cuda/cf-af3`
# (see `third_party/colabfold-cuda/cpp/featurise/fetch.h:af3Models()`).
CF_AF3_DIALECTS: tuple[str, ...] = (
    "af3",
    "boltz2",
    "chai1",
    "protenix2",
    "rosettafold3",
    "openbind0",
    "opendde",
    "opendde_v2",
    "intellifold2",
    "mol1",
    "helico",
)

_DIALECT_ALIASES: dict[str, str] = {
    "af3": "af3",
    "vprot-af3": "af3",
    "alphafold3": "af3",
    "boltz2": "boltz2",
    "vprot-boltz2": "boltz2",
    "chai1": "chai1",
    "vprot-chai1": "chai1",
    "protenix2": "protenix2",
    "vprot-protenix2": "protenix2",
    "rosettafold3": "rosettafold3",
    "rf3": "rosettafold3",
    "vprot-rf3": "rosettafold3",
    "openbind0": "openbind0",
    "vprot-openbind0": "openbind0",
    # OpenFold3 (`of3-ob` checkpoint) runs via the `openbind0` dialect in `cf-af3`
    "openfold3": "openbind0",
    "vprot-openfold3": "openbind0",
    "opendde": "opendde",
    "vprot-opendde": "opendde",
    "opendde_v2": "opendde_v2",
    "opendde2": "opendde_v2",
    "vprot-opendde2": "opendde_v2",
    "intellifold2": "intellifold2",
    "vprot-intellifold2": "intellifold2",
    "mol1": "mol1",
    "vprot-mol1": "mol1",
    "helico": "helico",
    "vprot-helico": "helico",
}


def normalize_cf_af3_dialect(dialect: str) -> str:
    """Normalize a `cf-af3` dialect or `vprot-*` model name to its `--model=` token."""
    key = str(dialect).strip().lower()
    resolved = _DIALECT_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"Unsupported cf-af3 dialect {dialect!r}. Supported: {', '.join(CF_AF3_DIALECTS)}"
        )
    return resolved


def _validate_design_id(design_id: str) -> str:
    if not design_id or design_id in (".", "..") or not _SAFE_ID_RE.match(design_id):
        raise ValueError(
            f"Invalid design_id {design_id!r}: must match {_SAFE_ID_RE.pattern} without path separators."
        )
    return design_id


def _validate_no_newlines(val: str, label: str) -> str:
    if "\n" in val or "\r" in val:
        raise ValueError(f"{label} must not contain newline characters: {val!r}")
    return val


@dataclass
class RefoldResult:
    """Parsed output of a Boltz-2 refolding job via `cf-af3`."""

    design_id: str
    exit_code: int
    output_path: Path
    log_path: Path | None = None
    confidences: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and self.output_path.is_file()

    @property
    def iptm(self) -> float | None:
        val = self.confidences.get("iptm")
        return float(val) if val is not None else None

    @property
    def ptm(self) -> float | None:
        val = self.confidences.get("ptm")
        return float(val) if val is not None else None

    @property
    def ranking_score(self) -> float | None:
        val = self.confidences.get("ranking_score")
        return float(val) if val is not None else None


def build_af3_job_spec(
    name: str,
    chains: list[dict[str, Any]],
    seeds: list[int] | None = None,
    *,
    constraints: list[dict[str, Any]] | None = None,
    bonded_atom_pairs: list[Any] | None = None,
) -> dict[str, Any]:
    """Construct an AF3-dialect job JSON consumable by `af3-featurise`, `ef2-featurise`, & `cf-af3 --job`."""
    _validate_design_id(name)
    sequences: list[dict[str, Any]] = []
    for ch in chains:
        kind = ch.get("kind", "protein")
        chain_id = ch["id"]
        if kind == "protein":
            entry: dict[str, Any] = {
                "id": chain_id,
                "sequence": ch["sequence"],
            }
            if "unpairedMsa" in ch:
                entry["unpairedMsa"] = ch["unpairedMsa"]
            if "pairedMsa" in ch:
                entry["pairedMsa"] = ch["pairedMsa"]
            if "templates" in ch:
                entry["templates"] = ch["templates"]
            if "modifications" in ch:
                entry["modifications"] = ch["modifications"]
            sequences.append({"protein": entry})
        elif kind == "ligand":
            lig: dict[str, Any] = {"id": chain_id}
            if "smiles" in ch:
                lig["smiles"] = ch["smiles"]
            elif "ccdCodes" in ch:
                lig["ccdCodes"] = ch["ccdCodes"]
            else:
                raise ValueError(f"Ligand chain '{chain_id}' requires 'smiles' or 'ccdCodes'.")
            sequences.append({"ligand": lig})
        elif kind in ("dna", "rna"):
            nuc: dict[str, Any] = {"id": chain_id, "sequence": ch["sequence"]}
            if "modifications" in ch:
                nuc["modifications"] = ch["modifications"]
            sequences.append({kind: nuc})
        else:
            raise ValueError(f"Unsupported chain kind: {kind!r}")

    spec: dict[str, Any] = {
        "name": name,
        "modelSeeds": list(seeds) if seeds else [1],
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": 1,
    }
    if constraints:
        spec["constraints"] = list(constraints)
    if bonded_atom_pairs:
        spec["bondedAtomPairs"] = list(bonded_atom_pairs)
    return spec


def _load_summary_confidences(out_path: Path) -> dict[str, Any]:
    """Load `<stem>_summary_confidences.json` emitted beside `out_path` if present."""
    stem = out_path.with_suffix("")
    candidates = (
        Path(f"{stem}_summary_confidences.json"),
        out_path.parent / "summary_confidences.json",
    )
    for cand in candidates:
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
    return {}


def refold_oneshot(
    job_spec: dict[str, Any],
    out_path: Path | str,
    *,
    dialect: str = "boltz2",
    weights_dir: Path | str | None = None,
    recycles: int = 3,
    samples: int = 1,
    steps: int = 200,
    seed: int = 42,
    exact_fp32: bool = False,
    accept_model_terms: bool = False,
    extra_flags: list[str] | None = None,
) -> RefoldResult:
    """Fold a single design via standalone `cf-af3 --model=<dialect> --job=<json>`."""
    norm_dialect = normalize_cf_af3_dialect(dialect)
    cf_af3 = find_colabfold_cuda_binary("cf-af3")
    if cf_af3 is None:
        raise FileNotFoundError(
            "cf-af3 binary not found; build with `bash third_party/colabfold-cuda/build.sh af3`."
        )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", dir=str(out.parent), delete=False, encoding="utf-8"
    ) as tf:
        json.dump(job_spec, tf, indent=2)
        job_path = Path(tf.name)
    try:
        cmd = [
            str(cf_af3),
            f"--model={norm_dialect}",
            f"--job={job_path}",
            f"--out={out}",
            f"--recycles={recycles}",
            f"--samples={samples}",
            f"--steps={steps}",
            f"--seed={seed}",
        ]
        if weights_dir is not None:
            cmd.append(f"--weights-dir={weights_dir}")
        if exact_fp32:
            cmd.append("--exact")
        if accept_model_terms and norm_dialect == "af3":
            cmd.append("--accept-model-terms=alphafold3")
        if extra_flags:
            cmd.extend(extra_flags)
        from vprot.runtime import native_library_env

        proc = subprocess.run(cmd, check=False, env=native_library_env())
        conf = _load_summary_confidences(out) if proc.returncode == 0 else {}
        return RefoldResult(
            design_id=str(job_spec.get("name", out.stem)),
            exit_code=int(proc.returncode),
            output_path=out,
            confidences=conf,
        )
    finally:
        try:
            job_path.unlink(missing_ok=True)
        except OSError:
            pass


class Af3DialectRefoldServer:
    """Resident-weight `cf-af3 --model=<dialect> --serve=<dir>` daemon wrapper.

    Supports every dialect built into `third_party/colabfold-cuda/cf-af3`:
    `af3`, `boltz2`, `chai1`, `protenix2`, `rosettafold3`, `openbind0` (OpenFold3),
    `opendde`, `opendde_v2`, `intellifold2`, `mol1`, and `helico`.

    Protocol (`third_party/colabfold-cuda/cpp/featurise/standalone.cpp` + `af3/src/common.cuh:serveJobs`):
      - Server starts via `cf-af3 --model=<dialect> --serve=<dir>` (standalone front-end resolves
        weights/family and starts the resident server, printing `af3: serving <dir>`).
      - Each design is featurised to `<feat_dir>` via
        `af3-featurise <feat_dir> --no-weights --family=<dialect> --wide-tokens --job=<json>`,
        then submitted by atomically renaming `<dir>/<id>.job.tmp` -> `<dir>/<id>.job`.
      - Completion is signalled by `<dir>/<id>.done` containing the integer exit code.
      - Shutdown sends a job whose first line is `quit`.
    """

    def __init__(
        self,
        serve_dir: Path | str,
        *,
        dialect: str = "boltz2",
        weights_dir: Path | str | None = None,
        recycles: int = 3,
        samples: int = 1,
        steps: int = 200,
        exact_fp32: bool = False,
        accept_model_terms: bool = False,
        extra_server_flags: list[str] | None = None,
        startup_timeout_s: float = 180.0,
    ) -> None:
        self.dialect = normalize_cf_af3_dialect(dialect)
        self.serve_dir = Path(serve_dir)
        self.weights_dir = Path(weights_dir) if weights_dir is not None else None
        self.recycles = recycles
        self.samples = samples
        self.steps = steps
        self.exact_fp32 = exact_fp32
        self.accept_model_terms = accept_model_terms
        self.extra_server_flags = list(extra_server_flags or [])
        self.startup_timeout_s = startup_timeout_s
        self._proc: subprocess.Popen[str] | None = None
        self._job_counter = 0

    def start(self) -> None:
        if self._proc is not None:
            return
        cf_af3 = find_colabfold_cuda_binary("cf-af3")
        if cf_af3 is None:
            raise FileNotFoundError(
                "cf-af3 binary not found; build with `bash third_party/colabfold-cuda/build.sh af3`."
            )
        self.serve_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(cf_af3),
            f"--model={self.dialect}",
            f"--serve={self.serve_dir}",
            f"--recycles={self.recycles}",
            f"--samples={self.samples}",
            f"--steps={self.steps}",
        ]
        if self.weights_dir is not None:
            cmd.append(f"--weights-dir={self.weights_dir}")
        if self.exact_fp32:
            cmd.append("--exact")
        if self.accept_model_terms and self.dialect == "af3":
            cmd.append("--accept-model-terms=alphafold3")
        cmd.extend(self.extra_server_flags)

        from vprot.runtime import native_library_env

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=native_library_env(),
        )
        deadline = time.monotonic() + self.startup_timeout_s
        assert self._proc.stdout is not None
        seen_lines: list[str] = []
        fd = self._proc.stdout.fileno()
        while True:
            rem_s = deadline - time.monotonic()
            if rem_s <= 0:
                self.stop()
                raise TimeoutError(
                    f"cf-af3 ({self.dialect}) server did not report ready within {self.startup_timeout_s}s.\n"
                    + "".join(seen_lines[-20:])
                )
            ready, _, _ = select.select([fd], [], [], min(0.25, rem_s))
            if ready:
                line = self._proc.stdout.readline()
                if line:
                    seen_lines.append(line)
                    if "af3: serving" in line:
                        return
                elif self._proc.poll() is not None:
                    raise RuntimeError(
                        f"cf-af3 ({self.dialect}) server exited early (rc={self._proc.returncode}):\n"
                        + "".join(seen_lines[-20:])
                    )
            elif self._proc.poll() is not None:
                rem = self._proc.stdout.read()
                if rem:
                    seen_lines.append(rem)
                raise RuntimeError(
                    f"cf-af3 ({self.dialect}) server exited early (rc={self._proc.returncode}):\n"
                    + "".join(seen_lines[-20:])
                )

    def submit_featurised(
        self,
        design_id: str,
        featurised_dir: Path | str,
        out_path: Path | str,
        *,
        recycles: int | None = None,
        samples: int | None = None,
        steps: int | None = None,
        seed: int | None = None,
        extra_job_flags: list[str] | None = None,
        timeout_s: float = 600.0,
    ) -> RefoldResult:
        """Submit an already-featurised directory to the resident `cf-af3` server."""
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError(f"{type(self).__name__} ({self.dialect}) is not running.")
        safe_id = _validate_design_id(design_id)
        feat_str = _validate_no_newlines(str(Path(featurised_dir).resolve()), "featurised_dir")
        out = Path(out_path)
        out_str = _validate_no_newlines(str(out.resolve()), "out_path")

        self._job_counter += 1
        job_id = f"{self._job_counter:06d}_{safe_id}"
        out.parent.mkdir(parents=True, exist_ok=True)

        lines = [feat_str, f"--out={out_str}"]
        if recycles is not None:
            lines.append(f"--recycles={recycles}")
        if samples is not None:
            lines.append(f"--samples={samples}")
        if steps is not None:
            lines.append(f"--steps={steps}")
        if seed is not None:
            lines.append(f"--seed={seed}")
        if extra_job_flags:
            for flg in extra_job_flags:
                lines.append(_validate_no_newlines(str(flg), "extra_job_flags"))

        tmp_job = self.serve_dir / f"{job_id}.job.tmp"
        final_job = self.serve_dir / f"{job_id}.job"
        done_file = self.serve_dir / f"{job_id}.done"
        log_file = self.serve_dir / f"{job_id}.log"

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
                conf = _load_summary_confidences(out) if code == 0 else {}
                return RefoldResult(
                    design_id=safe_id,
                    exit_code=code,
                    output_path=out,
                    log_path=log_file if log_file.is_file() else None,
                    confidences=conf,
                )
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"cf-af3 ({self.dialect}) server crashed while running job {job_id} (rc={self._proc.returncode})."
                )
            time.sleep(0.02)
        for orphan in (tmp_job, final_job):
            try:
                orphan.unlink(missing_ok=True)
            except OSError:
                pass
        raise TimeoutError(f"cf-af3 ({self.dialect}) job {job_id} timed out after {timeout_s}s.")

    def refold_job_spec(
        self,
        job_spec: dict[str, Any],
        out_path: Path | str,
        *,
        work_dir: Path | str | None = None,
        recycles: int | None = None,
        samples: int | None = None,
        steps: int | None = None,
        seed: int | None = None,
        extra_featurise_flags: list[str] | None = None,
        extra_job_flags: list[str] | None = None,
        timeout_s: float = 600.0,
    ) -> RefoldResult:
        """Featurise a job JSON with `af3-featurise --family=<dialect>` and fold it on the resident server."""
        featurise = find_colabfold_cuda_binary("af3-featurise")
        if featurise is None:
            raise FileNotFoundError(
                "af3-featurise binary not found; build with `bash third_party/colabfold-cuda/build.sh featurise`."
            )
        design_id = _validate_design_id(str(job_spec.get("name", Path(out_path).stem)))
        base = Path(work_dir) if work_dir is not None else self.serve_dir / "work"
        job_dir = base / design_id
        feat_dir = job_dir / "feat"
        job_dir.mkdir(parents=True, exist_ok=True)
        feat_dir.mkdir(parents=True, exist_ok=True)
        json_path = job_dir / f"{design_id}.json"
        json_path.write_text(json.dumps(job_spec, indent=2), encoding="utf-8")

        fcmd = [
            str(featurise),
            str(feat_dir),
            "--no-weights",
            f"--family={self.dialect}",
            "--wide-tokens",
            f"--job={json_path}",
        ]
        if self.weights_dir is not None:
            local_ccd = self.weights_dir / "ccd" / "components.cif"
            if local_ccd.is_file():
                fcmd.append(f"--ccd={local_ccd}")
        if extra_featurise_flags:
            fcmd.extend(extra_featurise_flags)

        fproc = subprocess.run(
            fcmd,
            check=False,
            capture_output=True,
            text=True,
        )
        if fproc.returncode != 0:
            raise RuntimeError(
                f"af3-featurise ({self.dialect}) failed for {design_id} (rc={fproc.returncode}): "
                f"{fproc.stderr or fproc.stdout}"
            )
        return self.submit_featurised(
            design_id=design_id,
            featurised_dir=feat_dir,
            out_path=out_path,
            recycles=recycles,
            samples=samples,
            steps=steps,
            seed=seed,
            extra_job_flags=extra_job_flags,
            timeout_s=timeout_s,
        )

    def stop(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        self._proc = None
        try:
            if proc.poll() is None:
                quit_tmp = self.serve_dir / "zzzz_quit.job.tmp"
                quit_job = self.serve_dir / "zzzz_quit.job"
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

    def __enter__(self) -> Af3DialectRefoldServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class Boltz2RefoldServer(Af3DialectRefoldServer):
    """Backwards-compatible Boltz-2 specialization of `Af3DialectRefoldServer` (`--model=boltz2`)."""

    def __init__(
        self,
        serve_dir: Path | str,
        *,
        weights_dir: Path | str | None = None,
        recycles: int = 3,
        samples: int = 1,
        steps: int = 200,
        exact_fp32: bool = False,
        extra_server_flags: list[str] | None = None,
        startup_timeout_s: float = 180.0,
    ) -> None:
        super().__init__(
            serve_dir,
            dialect="boltz2",
            weights_dir=weights_dir,
            recycles=recycles,
            samples=samples,
            steps=steps,
            exact_fp32=exact_fp32,
            extra_server_flags=extra_server_flags,
            startup_timeout_s=startup_timeout_s,
        )

    def __enter__(self) -> Boltz2RefoldServer:
        self.start()
        return self
