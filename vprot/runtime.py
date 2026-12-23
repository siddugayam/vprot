"""GPU runtime detection (CUDA / AMD ROCm / Apple Silicon Metal) and environment helpers for vProt."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GpuInfo:
    name: str
    compute_cap: str
    memory_mib: int
    driver_version: str


def _detect_apple_metal_gpu() -> list[GpuInfo]:
    """Detect Apple Silicon Metal GPU and unified memory on macOS arm64."""
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return []
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        mem_bytes = int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except Exception:
        return []
    mem_mib = mem_bytes // (1024 * 1024)
    mac_ver = platform.mac_ver()[0] or "macOS"
    return [GpuInfo(name=brand or "Apple Silicon GPU", compute_cap="metal", memory_mib=mem_mib, driver_version=f"macOS {mac_ver}")]


def _find_rocm_tool(tool: str) -> str | None:
    """Locate a ROCm CLI tool on PATH or under $ROCM_PATH/bin / /opt/rocm/bin."""
    found = shutil.which(tool)
    if found:
        return found
    for root in (os.environ.get("ROCM_PATH", ""), "/opt/rocm"):
        if not root:
            continue
        cand = Path(root) / "bin" / tool
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _parse_gfx_arches_from_rocminfo() -> list[str]:
    """Return ordered list of AMD GPU gfx arch names (e.g. ['gfx908']) via rocminfo."""
    tool = _find_rocm_tool("rocminfo")
    if not tool:
        return []
    try:
        proc = subprocess.run([tool], capture_output=True, text=True, check=True, timeout=10)
    except Exception:
        return []
    arches: list[str] = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^\s*Name:\s*(gfx[0-9a-zA-Z]+)\b", line)
        if m:
            arches.append(m.group(1))
    return arches


def _detect_rocm_gpus() -> list[GpuInfo]:
    """Detect AMD ROCm GPUs via amd-smi or rocm-smi (plus rocminfo arch fallback)."""
    amd_smi = _find_rocm_tool("amd-smi")
    if amd_smi:
        try:
            proc = subprocess.run(
                [amd_smi, "static", "--json"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            data = json.loads(proc.stdout)
            entries = data.get("gpu_data", data) if isinstance(data, dict) else data
            if isinstance(entries, list) and entries:
                out: list[GpuInfo] = []
                arches = _parse_gfx_arches_from_rocminfo()
                for idx, item in enumerate(entries):
                    if not isinstance(item, dict):
                        continue
                    asic = item.get("asic", {}) if isinstance(item.get("asic"), dict) else {}
                    vram = item.get("vram", {}) if isinstance(item.get("vram"), dict) else {}
                    drv = item.get("driver", {}) if isinstance(item.get("driver"), dict) else {}
                    name = (
                        asic.get("market_name")
                        or asic.get("name")
                        or item.get("market_name")
                        or "AMD Radeon/Instinct GPU"
                    )
                    arch = (
                        asic.get("target_graphics_version")
                        or (arches[idx] if idx < len(arches) else "")
                        or "rocm"
                    )
                    mem_val = vram.get("size", 0)
                    mem_mib = 0
                    if isinstance(mem_val, dict):
                        val = float(mem_val.get("value", 0) or 0)
                        unit = str(mem_val.get("unit", "MB")).upper()
                        if unit in ("B", "BYTES"):
                            mem_mib = int(val // (1024 * 1024))
                        elif unit in ("KB", "KIB"):
                            mem_mib = int(val // 1024)
                        elif unit in ("GB", "GIB"):
                            mem_mib = int(val * 1024)
                        else:
                            mem_mib = int(val)
                    elif isinstance(mem_val, (int, float)):
                        mem_mib = int(mem_val)
                    driver_ver = str(drv.get("version") or "")
                    if not driver_ver or driver_ver.upper() == "N/A":
                        for root in (os.environ.get("ROCM_PATH", ""), "/opt/rocm"):
                            vfile = Path(root) / ".info" / "version" if root else None
                            if vfile and vfile.is_file():
                                driver_ver = f"ROCm {vfile.read_text().strip()}"
                                break
                        if not driver_ver or driver_ver.upper() == "N/A":
                            driver_ver = "ROCm"
                    out.append(GpuInfo(name=str(name), compute_cap=str(arch), memory_mib=mem_mib, driver_version=driver_ver))
                if out:
                    return out
        except Exception:
            pass

    rocm_smi = _find_rocm_tool("rocm-smi")
    if rocm_smi:
        try:
            proc = subprocess.run(
                [rocm_smi, "--showproductname", "--showmeminfo", "vram", "--showdriverversion", "--json"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            data = json.loads(proc.stdout)
            if isinstance(data, dict):
                driver_ver = "ROCm"
                sys_sec = data.get("system", {})
                if isinstance(sys_sec, dict) and sys_sec.get("Driver version"):
                    driver_ver = str(sys_sec["Driver version"])
                arches = _parse_gfx_arches_from_rocminfo()
                cards = sorted(k for k in data.keys() if k.startswith("card"))
                out = []
                for idx, card_key in enumerate(cards):
                    info = data.get(card_key, {})
                    if not isinstance(info, dict):
                        continue
                    name = (
                        info.get("Card Series")
                        or info.get("Card Model")
                        or info.get("Market Name")
                        or "AMD ROCm GPU"
                    )
                    vram_bytes = 0
                    for mk in ("VRAM Total Memory (B)", "VRAM Total Memory"):
                        if mk in info:
                            try:
                                vram_bytes = int(float(info[mk]))
                            except (TypeError, ValueError):
                                vram_bytes = 0
                            break
                    mem_mib = vram_bytes // (1024 * 1024) if vram_bytes > 1024 * 1024 else vram_bytes
                    arch = info.get("GFX Version") or (arches[idx] if idx < len(arches) else "rocm")
                    out.append(GpuInfo(name=str(name), compute_cap=str(arch), memory_mib=mem_mib, driver_version=driver_ver))
                if out:
                    return out
        except Exception:
            pass

    return []


def detect_gpus() -> list[GpuInfo]:
    """Query local GPUs (NVIDIA via nvidia-smi, AMD ROCm via amd-smi/rocm-smi, or Apple Silicon Metal)."""
    if shutil.which("nvidia-smi") is not None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,compute_cap,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            out: list[GpuInfo] = []
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 4:
                    try:
                        mem = int(float(parts[2]))
                    except ValueError:
                        mem = 0
                    out.append(GpuInfo(name=parts[0], compute_cap=parts[1], memory_mib=mem, driver_version=parts[3]))
            if out:
                return out
        except Exception:
            pass

    rocm_gpus = _detect_rocm_gpus()
    if rocm_gpus:
        return rocm_gpus
    return _detect_apple_metal_gpu()


def default_cache_dir() -> str:
    return os.environ.get("VPROT_CACHE_DIR", os.environ.get("CUDESIGN_CACHE_DIR", os.path.abspath("weights")))


def discover_nvidia_lib_dirs() -> list[str]:
    """Locate pip-installed NVIDIA shared library directories (e.g. nvidia/cublas/lib).

    Allows prebuilt native binaries (`vprot-rfab`, `vprot-boltzgen`, `vprot-mpnn`, etc.)
    to find `libcublas.so.*` / `libcublasLt.so.*` on machines without a system CUDA toolkit.
    """
    import importlib.util
    from pathlib import Path

    dirs: list[str] = []
    seen: set[str] = set()
    for pkg in (
        "nvidia.cublas",
        "nvidia.cuda_runtime",
        "nvidia.cudnn",
        "nvidia.curand",
        "nvidia.cusolver",
        "nvidia.cusparse",
        "nvidia.nvjitlink",
    ):
        try:
            spec = importlib.util.find_spec(pkg)
        except Exception:
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        for loc in spec.submodule_search_locations:
            lib_dir = Path(loc) / "lib"
            if lib_dir.is_dir():
                s = str(lib_dir)
                if s not in seen:
                    seen.add(s)
                    dirs.append(s)
    return dirs


def discover_rocm_lib_dirs() -> list[str]:
    """Locate ROCm shared library directories ($ROCM_PATH/lib, /opt/rocm/lib)."""
    dirs: list[str] = []
    seen: set[str] = set()
    for root in (os.environ.get("ROCM_PATH", ""), "/opt/rocm"):
        if not root:
            continue
        for sub in ("lib", "lib64"):
            lib_dir = Path(root) / sub
            if lib_dir.is_dir():
                s = str(lib_dir)
                if s not in seen:
                    seen.add(s)
                    dirs.append(s)
    return dirs


def native_library_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return process environment with pip-installed NVIDIA / system ROCm lib dirs in LD_LIBRARY_PATH."""
    env = dict(os.environ if base_env is None else base_env)
    extra = discover_nvidia_lib_dirs() + discover_rocm_lib_dirs()
    if not extra:
        return env
    cur = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
    merged: list[str] = list(cur)
    for d in extra:
        if d not in merged:
            merged.append(d)
    env["LD_LIBRARY_PATH"] = ":".join(merged)
    return env
