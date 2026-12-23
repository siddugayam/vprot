#!/usr/bin/env python3
"""Stage and verify weights for vprot-mosaic under weights/mosaic/.

vprot-mosaic loads LocalFold / af3-any-model bundles directly via colabfold-cuda's
native bundle loader (M.loadBundle + af3WeightLines), supporting Boltz-2 (primary),
OpenFold3 (openbind0), Protenix-2, and AF3.

Usage:
    python3 -m vprot._packers.pack_mosaic
    python3 -m vprot._packers.pack_mosaic --out weights/mosaic --copy
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

VPROT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = VPROT_ROOT / "weights" / "mosaic"

# Known local pre-staged LocalFold / af3-any-model weight bundles in the vbio workspace.
KNOWN_BUNDLES = {
    "boltz2": [
        VPROT_ROOT.parent / "colabfold-challenge" / "weights" / "af3am-boltz2",
        VPROT_ROOT / "weights" / "mosaic" / "af3am-boltz2",
    ],
    "openbind0": [
        VPROT_ROOT.parent / "colabfold-challenge" / "weights" / "af3am-openbind0",
        VPROT_ROOT / "weights" / "mosaic" / "af3am-openbind0",
    ],
}

HF_BOLTZ2_URL = (
    "https://huggingface.co/sokrypton/af3-any-model/resolve/"
    "ba282d31e471ec044458e8653dcbbe22150ff346/boltz2/boltz2.int8.bin.zst"
)


def inspect_bundle(path: Path) -> dict | None:
    if not path.exists():
        return None
    blobs = sorted(path.glob("*.bin.zst"))
    manifest = path / "manifest.json"
    if not blobs and not manifest.is_file():
        return None
    total_bytes = 0
    files = []
    for p in sorted(path.iterdir()):
        if p.is_file():
            sz = p.stat().st_size
            total_bytes += sz
            files.append({"name": p.name, "bytes": sz})
        elif p.is_dir() and p.name.endswith(".raw"):
            raw_bytes = sum(f.stat().st_size for f in p.iterdir() if f.is_file())
            files.append({"name": p.name, "bytes": raw_bytes, "unpacked_cache": (p / "done").is_file()})
    return {
        "path": str(path.resolve()),
        "blob": blobs[0].name if blobs else None,
        "has_manifest": manifest.is_file(),
        "total_bytes": total_bytes,
        "files": files,
    }


def stage_bundle(src: Path, dst: Path, copy: bool) -> None:
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        if dst.resolve() == src.resolve():
            return
        if copy:
            shutil.rmtree(dst)
        else:
            return
    if copy:
        shutil.copytree(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def download_boltz2(dst: Path) -> None:
    import urllib.request

    dst.mkdir(parents=True, exist_ok=True)
    blob = dst / "boltz2.int8.bin.zst"
    tmp = dst / "boltz2.int8.bin.zst.part"
    print(f"[pack_mosaic] Downloading {HF_BOLTZ2_URL} -> {blob} ...", flush=True)
    urllib.request.urlretrieve(HF_BOLTZ2_URL, tmp)
    tmp.replace(blob)
    (dst / ".source").write_text(HF_BOLTZ2_URL)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage & verify weights for vprot-mosaic")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory (default: weights/mosaic)")
    ap.add_argument("--copy", action="store_true", help="Copy bundle directories instead of symlinking")
    ap.add_argument("--download", action="store_true", help="Download af3am-boltz2 from HuggingFace if absent")
    args = ap.parse_args()

    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema": "vprot-mosaic-weights-v1",
        "default_family": "boltz2",
        "default_bundle": str(out_dir / "af3am-boltz2"),
        "bundles": {},
    }

    for family, candidates in KNOWN_BUNDLES.items():
        dst = out_dir / f"af3am-{family}"
        found = None
        for cand in candidates:
            info = inspect_bundle(cand)
            if info is not None:
                found = cand
                break
        if found is None and family == "boltz2" and args.download:
            download_boltz2(dst)
            found = dst
        if found is not None:
            if found.resolve() != dst.resolve() if dst.exists() else True:
                stage_bundle(found, dst, args.copy)
            info = inspect_bundle(dst)
            manifest["bundles"][family] = {
                "bundle_dir": str(dst),
                "source_dir": str(found.resolve()),
                "blob": info["blob"],
                "total_mb": round(info["total_bytes"] / (1024.0 * 1024.0), 2),
                "files": info["files"],
            }
            print(
                f"[pack_mosaic] {family}: staged at {dst} "
                f"({manifest['bundles'][family]['total_mb']} MiB, blob={info['blob']})"
            )
        else:
            print(f"[pack_mosaic] {family}: not found locally (optional)")

    if "boltz2" not in manifest["bundles"]:
        print(
            "[pack_mosaic] ERROR: af3am-boltz2 bundle not found. Pass --download or stage "
            "boltz2.int8.bin.zst under weights/mosaic/af3am-boltz2/.",
            file=sys.stderr,
        )
        return 1

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[pack_mosaic] Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
