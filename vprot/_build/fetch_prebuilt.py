"""Fetch and verify prebuilt native binaries (`_core`, `cf-af2`, and all `cuDesign` CUDA binaries) from GitHub Releases.

Pure stdlib so it works before compiling anything and without a local CUDA toolkit:

    python3 vprot/_build/fetch_prebuilt.py --all
    python3 vprot/_build/fetch_prebuilt.py [--with-cf-af2] [--with-vprot-bins] [--cuda cuda12|cuda13] [--repo owner/name]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
import platform
import shutil
import ssl
import stat
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from source_hash import compute_source_hash  # noqa: E402

DEFAULT_REPO = "vbio-project/vprot"

# Explicit allowlist of relative destinations permitted inside `vprot-bins-*.tar.gz`
VPROT_BUNDLE_FILES: frozenset[str] = frozenset(
    {
        "build/vprot-mpnn",
        "build/vprot-rf2",
        "build/vprot-rfdiff",
        "build/vprot-rfab",
        "build/vprot-test-se3",
        "build/vprot-test-vmm",
        "build/vprot-boltzif",
        "build/vprot-boltzgen",
        "build/vprot-relax",
        "build/vprot-esmc",
        "build/vprot-progen2",
        "build/vprot-esm-if1",
        "build/vprot-caliby",
        "build/vprot-rfdiff1",
        "build/vprot-pxdesign",
        "build/vprot-genie3",
        "build/vprot-atlasfold",
        "build/vprot-complexa",
        "build/vprot-rfd3",
        "build/vprot-ef2inv",
        "build/vprot-mosaic",
        "third_party/colabfold-cuda/cf-af3",
        "third_party/colabfold-cuda/af3-featurise",
    }
)


def detect_cuda_major(explicit: str | None = None) -> str:
    """Detect installed JAX/NVIDIA CUDA major ('cuda12' or 'cuda13') from package metadata."""
    if explicit:
        val = explicit.strip().lower()
        if val in ("12", "cuda12", "cu12"):
            return "cuda12"
        if val in ("13", "cuda13", "cu13"):
            return "cuda13"
        raise ValueError(f"Unsupported --cuda value: {explicit!r} (expected cuda12 or cuda13)")

    for pkg, major in (
        ("jax-cuda13-plugin", "cuda13"),
        ("nvidia-cublas", "cuda13"),
        ("cuequivariance-ops-cu13", "cuda13"),
        ("jax-cuda12-plugin", "cuda12"),
        ("nvidia-cublas-cu12", "cuda12"),
        ("cuequivariance-ops-cu12", "cuda12"),
    ):
        try:
            importlib.metadata.version(pkg)
            return major
        except importlib.metadata.PackageNotFoundError:
            continue
    return "cuda12"


def detect_arch(explicit: str | None = None) -> str:
    arch = (explicit or platform.machine()).strip().lower()
    if arch in ("x86_64", "amd64"):
        return "x86_64"
    if arch in ("aarch64", "arm64"):
        return "aarch64"
    raise ValueError(f"Unsupported host architecture: {arch!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_text(text: str) -> str:
    first = text.strip().splitlines()[0].strip().split()[0].lower()
    if len(first) != 64 or any(c not in "0123456789abcdef" for c in first):
        raise ValueError(f"Malformed sha256 checksum line: {text!r}")
    return first


def _build_ssl_context() -> ssl.SSLContext:
    cert_dir_raw = os.environ.get("SSL_CERT_DIR", "").strip()
    capath: str | None = None
    if cert_dir_raw:
        cert_dir = Path(cert_dir_raw).expanduser()
        if not cert_dir.is_dir():
            raise FileNotFoundError(f"TLS CA directory from SSL_CERT_DIR={cert_dir_raw!r} does not exist")
        capath = str(cert_dir)

    for var_name in ("VPROT_CA_BUNDLE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        raw_val = os.environ.get(var_name, "").strip()
        if not raw_val:
            continue
        p = Path(raw_val).expanduser()
        if p.is_file():
            return ssl.create_default_context(cafile=str(p), capath=capath)
        if p.is_dir():
            return ssl.create_default_context(capath=str(p))
        raise FileNotFoundError(f"TLS CA bundle from {var_name}={raw_val!r} does not exist")

    if capath is not None:
        return ssl.create_default_context(capath=capath)
    return ssl.create_default_context()


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "vprot-prebuilt-fetcher"})
    ssl_ctx = _build_ssl_context() if url.lower().startswith("https://") else None
    with urllib.request.urlopen(req, timeout=180, context=ssl_ctx) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def fetch_verified_asset(
    *,
    repo: str,
    tag: str,
    asset_name: str,
    dest_path: Path,
    executable: bool = False,
) -> Path:
    base_url = f"https://github.com/{repo}/releases/download/{tag}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vprot_fetch_", dir=str(dest_path.parent)) as td:
        tmp_dir = Path(td)
        tmp_bin = tmp_dir / asset_name
        tmp_sha = tmp_dir / f"{asset_name}.sha256"
        _download(f"{base_url}/{asset_name}.sha256", tmp_sha)
        expected = parse_sha256_text(tmp_sha.read_text(encoding="utf-8"))
        _download(f"{base_url}/{asset_name}", tmp_bin)
        actual = sha256_file(tmp_bin)
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {asset_name}: expected {expected}, got {actual}"
            )
        if executable:
            tmp_bin.chmod(tmp_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        os.replace(tmp_bin, dest_path)
    return dest_path


def extract_verified_bundle(tar_path: Path, repo_root: Path = REPO_ROOT) -> list[Path]:
    """Safely extract an allowlisted `vprot-bins-*.tar.gz` archive into `repo_root`."""
    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            norm = m.name.lstrip("./")
            if m.isdir():
                continue
            if not m.isfile() or norm not in VPROT_BUNDLE_FILES:
                raise RuntimeError(f"Refusing unexpected archive member in {tar_path.name}: {m.name!r}")
            dest = repo_root / norm
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                raise RuntimeError(f"Could not read archive member {m.name!r}")
            with tempfile.NamedTemporaryFile(dir=str(dest.parent), delete=False) as tmp:
                shutil.copyfileobj(src, tmp)
                tmp_path = Path(tmp.name)
            tmp_path.chmod(0o755)
            os.replace(tmp_path, dest)
            extracted.append(dest)
    if not extracted:
        raise RuntimeError(f"Archive {tar_path.name} contained no valid cuDesign binaries.")
    return extracted


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch verified prebuilt native binaries for vProt (cuDesign).")
    ap.add_argument(
        "--repo",
        default=os.environ.get("VPROT_PREBUILT_REPO", os.environ.get("CUDESIGN_PREBUILT_REPO", os.environ.get("BC2_PREBUILT_REPO", DEFAULT_REPO))),
    )
    ap.add_argument(
        "--cuda",
        default=os.environ.get("VPROT_PREBUILT_CUDA", os.environ.get("CUDESIGN_PREBUILT_CUDA", os.environ.get("BC2_PREBUILT_CUDA"))),
    )
    ap.add_argument("--arch", default=None)
    ap.add_argument("--with-cf-af2", action="store_true", help="Also fetch resident cf-af2 binary")
    ap.add_argument(
        "--with-vprot-bins",
        "--with-cudesign-bins",
        dest="with_vprot_bins",
        action="store_true",
        help="Also fetch standalone vProt binaries (rfantibody, boltzgen, mpnn, relax, cf-af3, af3-featurise)",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Fetch all prebuilt native artifacts (_core, cf-af2, and all standalone cuDesign binaries)",
    )
    ap.add_argument(
        "--bins-only",
        action="store_true",
        help="Fetch only standalone cuDesign binaries (skip CPython 3.12 _core extension)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print resolved tag/asset names without downloading.")
    args = ap.parse_args(argv)

    want_core = not args.bins_only
    want_cf_af2 = bool(args.with_cf_af2 or args.all)
    want_bins = bool(args.with_vprot_bins or args.all or args.bins_only)

    if want_core and sys.version_info[:2] != (3, 12):
        print(
            f"Prebuilt _core targets CPython 3.12 (found {sys.version_info.major}.{sys.version_info.minor}); "
            "pass --bins-only for standalone CUDA binaries or build locally from source.",
            file=sys.stderr,
        )
        return 2

    cuda_major = detect_cuda_major(args.cuda)
    arch = detect_arch(args.arch)
    src_hash = compute_source_hash(REPO_ROOT)
    tag = f"native-{src_hash}"
    stamp = f"{src_hash} {cuda_major} {arch}"

    core_asset = f"_core-cp312-{cuda_major}-{arch}.so"
    core_dest = REPO_ROOT / "vprot" / "design" / "bindcraft2" / f"_core.cpython-312-{arch}-linux-gnu.so"
    core_marker = REPO_ROOT / "vprot" / "design" / "bindcraft2" / "_core.srchash"

    cf_asset = f"cf-af2-{cuda_major}-{arch}"
    cf_dest = REPO_ROOT / "third_party" / "colabfold-cuda" / "cf-af2"
    cf_marker = REPO_ROOT / "third_party" / "colabfold-cuda" / "cf-af2.srchash"

    bins_asset = f"vprot-bins-{cuda_major}-{arch}.tar.gz"
    bins_marker = REPO_ROOT / "build" / ".vprot-bins.srchash"

    if args.dry_run:
        if want_core:
            print(f"repo={args.repo} tag={tag} core={core_asset} -> {core_dest}")
        if want_cf_af2:
            print(f"cf_af2={cf_asset} -> {cf_dest}")
        if want_bins:
            print(f"vprot_bins={bins_asset} -> {REPO_ROOT / 'build'} (+ cf-af3/af3-featurise)")
        return 0

    try:
        if want_core:
            if core_dest.is_file() and core_marker.is_file() and core_marker.read_text().strip() == stamp:
                print(f"Prebuilt {core_dest.name} already matches {tag} ({cuda_major}/{arch}).")
            else:
                print(f"Fetching {core_asset} from {args.repo} release {tag}...")
                fetch_verified_asset(repo=args.repo, tag=tag, asset_name=core_asset, dest_path=core_dest, executable=True)
                core_marker.write_text(f"{stamp}\n", encoding="utf-8")
                print(f"Installed verified {core_dest.name} ({core_dest.stat().st_size / (1024**2):.1f} MiB).")

        if want_cf_af2:
            if cf_dest.is_file() and cf_marker.is_file() and cf_marker.read_text().strip() == stamp:
                print(f"Prebuilt {cf_dest.name} already matches {tag} ({cuda_major}/{arch}).")
            else:
                print(f"Fetching {cf_asset} from {args.repo} release {tag}...")
                fetch_verified_asset(repo=args.repo, tag=tag, asset_name=cf_asset, dest_path=cf_dest, executable=True)
                cf_marker.write_text(f"{stamp}\n", encoding="utf-8")
                print(f"Installed verified {cf_dest.name} ({cf_dest.stat().st_size / (1024**2):.1f} MiB).")

        if want_bins:
            if bins_marker.is_file() and bins_marker.read_text().strip() == stamp and (REPO_ROOT / "build" / "vprot-rfab").is_file():
                print(f"Prebuilt cuDesign binary bundle already matches {tag} ({cuda_major}/{arch}).")
            else:
                print(f"Fetching {bins_asset} from {args.repo} release {tag}...")
                with tempfile.TemporaryDirectory(prefix="vprot_bundle_") as td:
                    tar_dest = Path(td) / bins_asset
                    fetch_verified_asset(repo=args.repo, tag=tag, asset_name=bins_asset, dest_path=tar_dest)
                    extracted = extract_verified_bundle(tar_dest, REPO_ROOT)
                bins_marker.parent.mkdir(parents=True, exist_ok=True)
                bins_marker.write_text(f"{stamp}\n", encoding="utf-8")
                print(f"Installed {len(extracted)} verified native binaries from {bins_asset}.")
    except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, tarfile.TarError) as exc:
        print(f"Prebuilt fetch unavailable for {tag} ({cuda_major}/{arch}): {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
