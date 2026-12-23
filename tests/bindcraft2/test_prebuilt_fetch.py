"""CPU-only tests for native source hashing and prebuilt binary SHA-256 verification."""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]

from vprot._build import fetch_prebuilt, source_hash  # noqa: E402


class PrebuiltFetchTests(unittest.TestCase):
    def test_source_hash_is_deterministic_16_hex(self) -> None:
        h1 = source_hash.compute_source_hash(REPO_ROOT)
        h2 = source_hash.compute_source_hash(REPO_ROOT)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 16)
        int(h1, 16)  # valid hex

    def test_detect_cuda_major_explicit_overrides(self) -> None:
        self.assertEqual(fetch_prebuilt.detect_cuda_major("12"), "cuda12")
        self.assertEqual(fetch_prebuilt.detect_cuda_major("cu12"), "cuda12")
        self.assertEqual(fetch_prebuilt.detect_cuda_major("cuda13"), "cuda13")
        with self.assertRaises(ValueError):
            fetch_prebuilt.detect_cuda_major("cuda11")

    def test_parse_sha256_text(self) -> None:
        digest = "a" * 64
        self.assertEqual(fetch_prebuilt.parse_sha256_text(f"{digest}  _core-cp312-cuda12-x86_64.so\n"), digest)
        with self.assertRaises(ValueError):
            fetch_prebuilt.parse_sha256_text("not-a-hash  file.so\n")

    def test_fetch_verified_asset_checks_sha256(self) -> None:
        payload = b"bc2-cuda-prebuilt-binary-payload"
        good_sha = hashlib.sha256(payload).hexdigest()

        def fake_download(url: str, dest: Path) -> None:
            if url.endswith(".sha256"):
                dest.write_text(f"{good_sha}  asset.so\n", encoding="utf-8")
            else:
                dest.write_bytes(payload)

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "asset.so"
            with patch.object(fetch_prebuilt, "_download", side_effect=fake_download):
                out = fetch_prebuilt.fetch_verified_asset(
                    repo=fetch_prebuilt.DEFAULT_REPO,
                    tag="native-0123456789abcdef",
                    asset_name="asset.so",
                    dest_path=dest,
                    executable=True,
                )
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), payload)

        def bad_download(url: str, dest: Path) -> None:
            if url.endswith(".sha256"):
                dest.write_text(f"{'0' * 64}  asset.so\n", encoding="utf-8")
            else:
                dest.write_bytes(payload)

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "asset.so"
            with patch.object(fetch_prebuilt, "_download", side_effect=bad_download):
                with self.assertRaises(RuntimeError):
                    fetch_prebuilt.fetch_verified_asset(
                        repo=fetch_prebuilt.DEFAULT_REPO,
                        tag="native-0123456789abcdef",
                        asset_name="asset.so",
                        dest_path=dest,
                    )
            self.assertFalse(dest.exists())

    def test_dry_run_cli_succeeds(self) -> None:
        rc = fetch_prebuilt.main(["--dry-run", "--cuda", "cuda12", "--arch", "x86_64", "--with-cf-af2"])
        self.assertEqual(rc, 0)
        rc_all = fetch_prebuilt.main(["--dry-run", "--all", "--cuda", "cuda13", "--arch", "aarch64"])
        self.assertEqual(rc_all, 0)
        rc_bins = fetch_prebuilt.main(["--dry-run", "--bins-only", "--cuda", "cuda12", "--arch", "x86_64"])
        self.assertEqual(rc_bins, 0)

    def test_extract_verified_bundle_allowlist_and_traversal_guard(self) -> None:
        import io
        import tarfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir()
            good_tar = Path(td) / "good.tar.gz"
            with tarfile.open(good_tar, "w:gz") as tf:
                for rel in (
                    "build/vprot-mpnn",
                    "build/vprot-relax",
                    "build/vprot-genie3",
                    "build/vprot-mosaic",
                    "third_party/colabfold-cuda/cf-af3",
                ):
                    data = f"bin:{rel}".encode("utf-8")
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
            extracted = fetch_prebuilt.extract_verified_bundle(good_tar, repo_root=root)
            self.assertEqual(len(extracted), 5)
            self.assertEqual((root / "build/vprot-relax").read_bytes(), b"bin:build/vprot-relax")
            self.assertEqual((root / "build/vprot-genie3").read_bytes(), b"bin:build/vprot-genie3")

            bad_tar = Path(td) / "bad.tar.gz"
            with tarfile.open(bad_tar, "w:gz") as tf:
                data = b"evil"
                info = tarfile.TarInfo(name="../escape.bin")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            with self.assertRaises(RuntimeError):
                fetch_prebuilt.extract_verified_bundle(bad_tar, repo_root=root)

    def test_bundle_allowlist_matches_native_workflow(self) -> None:
        workflow_path = REPO_ROOT / ".github" / "workflows" / "native.yml"
        text = workflow_path.read_text(encoding="utf-8")
        for rel in fetch_prebuilt.VPROT_BUNDLE_FILES:
            if rel.startswith("build/"):
                bin_name = rel.split("/", 1)[1]
                self.assertIn(bin_name, text, f"{bin_name} missing from native.yml")


if __name__ == "__main__":
    unittest.main()
