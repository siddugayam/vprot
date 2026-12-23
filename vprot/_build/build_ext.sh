#!/usr/bin/env bash
# Install or build the native bc2_cuda._core XLA FFI extension and, optionally,
# the colabfold-cuda featurisers + resident cf-af2 refolding binary.
#
# By default, attempts to fetch SHA-256-verified prebuilt manylinux_2_28 binaries
# matching this checkout's source hash (no local CUDA toolkit required) and falls
# back cleanly to local nvcc compilation if no matching release exists.
#
# Usage:
#   bash vprot/_build/build_ext.sh                          # fetch prebuilt _core or build sm_80;89;90;120
#   bash vprot/_build/build_ext.sh --all                    # fetch/build ALL vProt binaries + _core + cf-af2 + cf-af3 + cf-ef2
#   bash vprot/_build/build_ext.sh --with-cf-af2            # also fetch/build cf-af2 refolding binary
#   bash vprot/_build/build_ext.sh --with-cf-ef2            # also build cf-ef2 ESMFold2 binary
#   bash vprot/_build/build_ext.sh --with-vprot-bins        # also fetch/build standalone vProt C++/CUDA/Metal binaries
#   bash vprot/_build/build_ext.sh --from-source            # force local nvcc/hipcc compilation
#   bash vprot/_build/build_ext.sh --rocm                   # build native AMD ROCm / HIP backend
#   bash vprot/_build/build_ext.sh --archs 90               # single-arch fast local build (H100/H200)
#   bash vprot/_build/build_ext.sh --rocm --archs gfx908    # single-arch ROCm build (MI100)
#   bash vprot/_build/build_ext.sh --prebuilt-only          # fetch prebuilt only (fail if unavailable)
#   bash vprot/_build/build_ext.sh --help
#
# Environment overrides (equivalent to the flags above):
#   BC2_CUDA_ARCHS, BC2_BUILD_CF_AF2, BC2_FROM_SOURCE, BC2_PREBUILT_ONLY,
#   BC2_PREBUILT_CUDA, BC2_PREBUILT_REPO, BC2_BUILD_DIR, PYTHON_BIN, CMAKE_BIN,
#   BC2_ENABLE_UNIFIED_MEM_ADVISE (ON for DGX Spark / GH200 unified memory).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARCHS="${BC2_CUDA_ARCHS:-80;89;90;120}"
HIP_ARCHS="${VPROT_HIP_ARCHS:-gfx908;gfx90a;gfx942;gfx1100}"
ENABLE_ROCM="${VPROT_ENABLE_ROCM:-0}"
ARCHS_EXPLICIT=0
BUILD_CF_AF2="${BC2_BUILD_CF_AF2:-0}"
BUILD_CF_AF3="${VPROT_BUILD_CF_AF3:-0}"
BUILD_CF_EF2="${VPROT_BUILD_CF_EF2:-0}"
BUILD_VPROT_BINS="${VPROT_BUILD_BINS:-0}"
FROM_SOURCE="${BC2_FROM_SOURCE:-0}"
PREBUILT_ONLY="${BC2_PREBUILT_ONLY:-0}"
BUILD_DIR="${BC2_BUILD_DIR:-${ROOT}/build_csrc}"
CMAKE_BIN="${CMAKE_BIN:-$(command -v cmake || true)}"

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
fail() { echo "ERROR: $*" >&2; exit 1; }

while (($#)); do
  case "$1" in
    --archs)
      (($# >= 2)) || fail "--archs requires a value such as 90 or '80;89;90;120' or 'gfx908;gfx90a;gfx942;gfx1100'"
      ARCHS="$2"; HIP_ARCHS="$2"; ARCHS_EXPLICIT=1; FROM_SOURCE=1; shift ;;
    --rocm) ENABLE_ROCM=1; FROM_SOURCE=1 ;;
    --with-cf-af2) BUILD_CF_AF2=1 ;;
    --with-cf-af3) BUILD_CF_AF3=1 ;;
    --with-cf-ef2) BUILD_CF_EF2=1 ;;
    --with-vprot-bins) BUILD_VPROT_BINS=1 ;;
    --all) BUILD_CF_AF2=1; BUILD_CF_AF3=1; BUILD_CF_EF2=1; BUILD_VPROT_BINS=1 ;;
    --from-source) FROM_SOURCE=1 ;;
    --prebuilt-only) PREBUILT_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) fail "Unknown option: $1 (see --help)" ;;
  esac
  shift
done

if [[ "${FROM_SOURCE}" == "1" && "${PREBUILT_ONLY}" == "1" ]]; then
  fail "--from-source and --prebuilt-only are mutually exclusive."
fi

# Prefer an explicit interpreter, then this checkout's .venv, then an activated
# environment, then python3 on PATH, so conda/uv/system layouts all work.
if [[ -n "${PYTHON_BIN:-}" ]]; then
  :
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT}/.venv/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
else
  PYTHON_BIN="$(command -v python3 || true)"
fi
[[ -x "${PYTHON_BIN}" ]] || fail "No Python interpreter found. Create .venv, activate your environment, or set PYTHON_BIN=/path/to/python."

if [[ "$(uname -s)" == "Darwin" ]]; then
  [[ -n "${CMAKE_BIN}" ]] || fail "cmake not found on PATH. Install CMake >= 3.24 or set CMAKE_BIN."
  NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
  echo "=== Building Apple Silicon Metal vprot.design.bindcraft2._core (python: ${PYTHON_BIN}) ==="
  "${CMAKE_BIN}" -S "${ROOT}/csrc/metal/bindcraft2" -B "${BUILD_DIR}" \
    -DPython_EXECUTABLE="${PYTHON_BIN}"
  "${CMAKE_BIN}" --build "${BUILD_DIR}" -j"${BC2_BUILD_JOBS:-${NCPU}}"
  rm -f "${ROOT}/vprot/design/bindcraft2/_core.srchash"
  ls -lh "${ROOT}"/vprot/design/bindcraft2/_core*.so

  if [[ -f "${ROOT}/vprot/design/af2ig/csrc/CMakeLists.txt" ]]; then
    echo "=== Building Apple Silicon Metal vprot.design.af2ig._core_af2ig (python: ${PYTHON_BIN}) ==="
    "${CMAKE_BIN}" -S "${ROOT}/vprot/design/af2ig/csrc" -B "${ROOT}/build_af2ig" \
      -DPython_EXECUTABLE="${PYTHON_BIN}"
    "${CMAKE_BIN}" --build "${ROOT}/build_af2ig" -j"${BC2_BUILD_JOBS:-${NCPU}}"
    ls -lh "${ROOT}"/vprot/design/af2ig/_core_af2ig*.so
  fi

  if [[ -f "${ROOT}/csrc/metal/mosaic/CMakeLists.txt" ]]; then
    echo "=== Building Apple Silicon Metal vprot.design.mosaic._core (python: ${PYTHON_BIN}) ==="
    "${CMAKE_BIN}" -S "${ROOT}/csrc/metal/mosaic" -B "${ROOT}/build_mosaic_ffi" \
      -DVPROT_MOSAIC_BUILD_FFI=ON \
      -DPython_EXECUTABLE="${PYTHON_BIN}" \
      -DPython3_EXECUTABLE="${PYTHON_BIN}"
    "${CMAKE_BIN}" --build "${ROOT}/build_mosaic_ffi" --target _core -j"${BC2_BUILD_JOBS:-${NCPU}}"
    ls -lh "${ROOT}"/vprot/design/mosaic/_core*.so
  fi

  if [[ "${BUILD_VPROT_BINS}" == "1" ]]; then
    echo "=== Building standalone vprot Metal binaries ==="
    "${CMAKE_BIN}" -S "${ROOT}" -B "${ROOT}/build"
    "${CMAKE_BIN}" --build "${ROOT}/build" -j"${BC2_BUILD_JOBS:-${NCPU}}"
  fi

  if [[ "${BUILD_CF_AF2}" == "1" || "${BUILD_CF_AF3}" == "1" || "${BUILD_CF_EF2}" == "1" ]]; then
    if [[ -f "${ROOT}/third_party/colabfold-metal/build.sh" ]]; then
      cf_ports=(featurise)
      [[ "${BUILD_CF_AF2}" == "1" ]] && cf_ports+=(af2)
      [[ "${BUILD_CF_AF3}" == "1" ]] && cf_ports+=(af3)
      [[ "${BUILD_CF_EF2}" == "1" ]] && cf_ports+=(ef2)
      echo "=== Building colabfold-metal (${cf_ports[*]}) ==="
      bash "${ROOT}/third_party/colabfold-metal/build.sh" "${cf_ports[@]}"
    fi
  fi
  echo "=== macOS Metal build complete ==="
  exit 0
fi

# Auto-detect AMD ROCm when explicitly requested or when hipcc exists without nvcc.
_resolve_rocm_root() {
  local cand sub
  for cand in "${ROCM_PATH:-}" "/opt/rocm" /opt/rocm-*; do
    [[ -n "${cand}" && -d "${cand}" ]] || continue
    if [[ -x "${cand}/bin/amdclang++" && -x "${cand}/bin/hipcc" ]]; then
      echo "${cand}"
      return 0
    fi
    for sub in "${cand}"/core-*; do
      if [[ -d "${sub}" && -x "${sub}/bin/amdclang++" && -x "${sub}/bin/hipcc" ]]; then
        echo "${sub}"
        return 0
      fi
    done
  done
  return 1
}

ROCM_ROOT="$(_resolve_rocm_root || true)"
HIPCC_BIN="$(command -v hipcc || true)"
if [[ -n "${ROCM_ROOT}" && -x "${ROCM_ROOT}/bin/hipcc" ]]; then
  HIPCC_BIN="${ROCM_ROOT}/bin/hipcc"
elif [[ -n "${HIPCC_BIN}" && -z "${ROCM_ROOT}" ]]; then
  ROCM_ROOT="$(cd "$(dirname "${HIPCC_BIN}")/.." && pwd)"
fi
if [[ "${ENABLE_ROCM}" == "0" && -n "${HIPCC_BIN}" ]] && ! command -v nvcc >/dev/null 2>&1; then
  ENABLE_ROCM=1
fi

if [[ "${ENABLE_ROCM}" == "1" || "${ENABLE_ROCM}" == "ON" ]]; then
  [[ -n "${CMAKE_BIN}" ]] || fail "cmake not found on PATH. Install CMake >= 3.24 or set CMAKE_BIN."
  [[ -n "${HIPCC_BIN}" && -x "${HIPCC_BIN}" ]] || fail "hipcc not found. Set ROCM_PATH or install ROCm."
  ROCM_BIN_DIR="$(dirname "${HIPCC_BIN}")"
  ROCM_ROOT="$(cd "${ROCM_BIN_DIR}/.." && pwd)"
  export PATH="${ROCM_BIN_DIR}:${PATH}"
  export ROCM_PATH="${ROCM_ROOT}"
  JOBS="${BC2_BUILD_JOBS:-${CMAKE_BUILD_PARALLEL_LEVEL:-4}}"
  ROCM_CXX="${ROCM_ROOT}/bin/amdclang++"
  [[ -x "${ROCM_CXX}" ]] || ROCM_CXX="$(command -v g++ || echo "${HIPCC_BIN}")"
  ROCM_HIP="${ROCM_ROOT}/bin/amdclang++"
  [[ -x "${ROCM_HIP}" ]] || ROCM_HIP="${HIPCC_BIN}"
  ROCM_RPATH="${ROCM_ROOT}/lib"
  ROCM_PARENT_LIB="$(cd "${ROCM_ROOT}/.." && pwd)/lib"
  if [[ -d "${ROCM_PARENT_LIB}" && "${ROCM_PARENT_LIB}" != "${ROCM_RPATH}" ]]; then
    ROCM_RPATH="${ROCM_RPATH};${ROCM_PARENT_LIB}"
  fi

  echo "=== Building AMD ROCm / HIP standalone vProt binaries (archs: ${HIP_ARCHS}, jobs: ${JOBS}) ==="
  "${CMAKE_BIN}" -S "${ROOT}" -B "${ROOT}/build" \
    -DVPROT_ENABLE_ROCM=ON \
    -DCMAKE_PREFIX_PATH="${ROCM_ROOT}" \
    -DCMAKE_CXX_COMPILER="${ROCM_CXX}" \
    -DCMAKE_HIP_COMPILER="${ROCM_HIP}" \
    -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCHS}" \
    -DCMAKE_BUILD_RPATH="${ROCM_RPATH}"
  "${CMAKE_BIN}" --build "${ROOT}/build" -j"${JOBS}"

  if "${PYTHON_BIN}" -c "import importlib.util, sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in ('nanobind', 'jax')) else 1)" 2>/dev/null; then
    if [[ -f "${ROOT}/csrc/rocm/bindcraft2/CMakeLists.txt" ]]; then
      echo "=== Building AMD ROCm / HIP vprot.design.bindcraft2._core (python: ${PYTHON_BIN}, archs: ${HIP_ARCHS}) ==="
      "${CMAKE_BIN}" -S "${ROOT}/csrc/rocm/bindcraft2" -B "${BUILD_DIR}" \
        -DPython_EXECUTABLE="${PYTHON_BIN}" \
        -DCMAKE_PREFIX_PATH="${ROCM_ROOT}" \
        -DCMAKE_CXX_COMPILER="${ROCM_CXX}" \
        -DCMAKE_HIP_COMPILER="${ROCM_HIP}" \
        -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCHS}" \
        -DCMAKE_BUILD_RPATH="${ROCM_RPATH}"
      "${CMAKE_BIN}" --build "${BUILD_DIR}" -j"${JOBS}"
      rm -f "${ROOT}/vprot/design/bindcraft2/_core.srchash"
      ls -lh "${ROOT}"/vprot/design/bindcraft2/_core*.so
    fi

    if [[ -f "${ROOT}/csrc/rocm/af2ig/CMakeLists.txt" ]]; then
      echo "=== Building AMD ROCm / HIP vprot.design.af2ig._core_af2ig (python: ${PYTHON_BIN}, archs: ${HIP_ARCHS}) ==="
      "${CMAKE_BIN}" -S "${ROOT}/csrc/rocm/af2ig" -B "${ROOT}/build_af2ig" \
        -DPython_EXECUTABLE="${PYTHON_BIN}" \
        -DCMAKE_PREFIX_PATH="${ROCM_ROOT}" \
        -DCMAKE_CXX_COMPILER="${ROCM_CXX}" \
        -DCMAKE_HIP_COMPILER="${ROCM_HIP}" \
        -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCHS}" \
        -DCMAKE_BUILD_RPATH="${ROCM_RPATH}"
      "${CMAKE_BIN}" --build "${ROOT}/build_af2ig" -j"${JOBS}"
      ls -lh "${ROOT}"/vprot/design/af2ig/_core_af2ig*.so
    fi

    if [[ -f "${ROOT}/csrc/rocm/mosaic/CMakeLists.txt" ]]; then
      echo "=== Building AMD ROCm / HIP vprot.design.mosaic._core (python: ${PYTHON_BIN}, archs: ${HIP_ARCHS}) ==="
      "${CMAKE_BIN}" -S "${ROOT}/csrc/rocm/mosaic" -B "${ROOT}/build_mosaic_ffi" \
        -DVPROT_MOSAIC_BUILD_FFI=ON \
        -DPython_EXECUTABLE="${PYTHON_BIN}" \
        -DPython3_EXECUTABLE="${PYTHON_BIN}" \
        -DCMAKE_PREFIX_PATH="${ROCM_ROOT}" \
        -DCMAKE_CXX_COMPILER="${ROCM_CXX}" \
        -DCMAKE_HIP_COMPILER="${ROCM_HIP}" \
        -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCHS}" \
        -DCMAKE_BUILD_RPATH="${ROCM_RPATH}"
      "${CMAKE_BIN}" --build "${ROOT}/build_mosaic_ffi" --target _core -j"${JOBS}"
      ls -lh "${ROOT}"/vprot/design/mosaic/_core*.so
    fi
  else
    echo "NOTE: Skipping ROCm XLA FFI extensions (nanobind/jax not found in ${PYTHON_BIN})."
  fi

  echo "=== AMD ROCm / HIP build complete ==="
  exit 0
fi

[[ -f "${ROOT}/third_party/colabfold-cuda/grad/af2.cuh" ]] || \
  fail "third_party/colabfold-cuda is not checked out. Run: git submodule update --init --recursive"

# Try verified prebuilt release binaries first unless --from-source / --archs was given.
if [[ "${FROM_SOURCE}" != "1" ]]; then
  fetch_args=()
  [[ "${BUILD_CF_AF2}" == "1" ]] && fetch_args+=(--with-cf-af2)
  [[ "${BUILD_VPROT_BINS}" == "1" || "${BUILD_CF_AF3}" == "1" ]] && fetch_args+=(--with-vprot-bins)
  if "${PYTHON_BIN}" "${ROOT}/vprot/_build/fetch_prebuilt.py" "${fetch_args[@]}"; then
    if [[ "${PREBUILT_ONLY}" == "1" || "${BUILD_CF_EF2}" != "1" || -x "${ROOT}/third_party/colabfold-cuda/cf-ef2" ]]; then
      echo "=== Prebuilt installation complete ==="
      echo "Verify with: cudesign info && cudesign engines"
      exit 0
    fi
    echo "Prebuilt binaries installed; continuing local build for cf-ef2..."
  elif [[ "${PREBUILT_ONLY}" == "1" ]]; then
    fail "Could not fetch prebuilt binaries and --prebuilt-only was set."
  else
    echo "Falling back to local source compilation..."
  fi
fi

[[ -n "${CMAKE_BIN}" ]] || fail "cmake not found on PATH. Install CMake >= 3.24 or set CMAKE_BIN."
cmake_version="$("${CMAKE_BIN}" --version | head -1 | awk '{print $3}')"
printf '%s\n%s\n' "3.24" "${cmake_version}" | sort -V -C || fail "CMake >= 3.24 is required (found ${cmake_version})."
command -v nvcc >/dev/null || fail "nvcc not found on PATH. Install the CUDA 12.9+ or CUDA 13 toolkit, or wait for prebuilt binaries."
"${PYTHON_BIN}" - <<'PY' || fail "Python dependencies are missing. Run: pip install -e third_party/BindCraft2 && pip install -e \".[cuda12,dev]\"  (or .[cuda13,dev])"
import importlib.util
import sys
missing = [name for name in ("nanobind", "jax") if importlib.util.find_spec(name) is None]
if missing:
    print(f"missing modules: {', '.join(missing)}", file=sys.stderr)
    raise SystemExit(1)
PY

mkdir -p "${ROOT}/tmp"
export TMPDIR="${TMPDIR:-${ROOT}/tmp}"

echo "=== Building vprot.design.bindcraft2._core (python: ${PYTHON_BIN}, CUDA archs: ${ARCHS}) ==="
"${CMAKE_BIN}" -S "${ROOT}/csrc/cuda/bindcraft2" -B "${BUILD_DIR}" \
  -DPython_EXECUTABLE="${PYTHON_BIN}" \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCHS}" \
  -DBC2_ENABLE_UNIFIED_MEM_ADVISE="${BC2_ENABLE_UNIFIED_MEM_ADVISE:-OFF}"
"${CMAKE_BIN}" --build "${BUILD_DIR}" -j"${BC2_BUILD_JOBS:-$(nproc)}"
rm -f "${ROOT}/vprot/design/bindcraft2/_core.srchash"
ls -lh "${ROOT}"/vprot/design/bindcraft2/_core*.so

if [[ -f "${ROOT}/vprot/design/af2ig/csrc/CMakeLists.txt" ]]; then
  echo "=== Building vprot.design.af2ig._core_af2ig (python: ${PYTHON_BIN}, CUDA archs: ${ARCHS}) ==="
  "${CMAKE_BIN}" -S "${ROOT}/vprot/design/af2ig/csrc" -B "${ROOT}/build_af2ig" \
    -DPython_EXECUTABLE="${PYTHON_BIN}" \
    -DCMAKE_CUDA_ARCHITECTURES="${ARCHS}"
  "${CMAKE_BIN}" --build "${ROOT}/build_af2ig" -j"${BC2_BUILD_JOBS:-$(nproc)}"
  ls -lh "${ROOT}"/vprot/design/af2ig/_core_af2ig*.so
fi

if [[ "${BUILD_VPROT_BINS}" != "1" && -f "${ROOT}/csrc/cuda/mosaic/CMakeLists.txt" ]]; then
  echo "=== Building vprot.design.mosaic._core (python: ${PYTHON_BIN}, CUDA archs: ${ARCHS}) ==="
  "${CMAKE_BIN}" -S "${ROOT}/csrc/cuda/mosaic" -B "${ROOT}/build_mosaic_ffi" \
    -DVPROT_MOSAIC_BUILD_FFI=ON \
    -DPython_EXECUTABLE="${PYTHON_BIN}" \
    -DPython3_EXECUTABLE="${PYTHON_BIN}" \
    -DCMAKE_CUDA_ARCHITECTURES="${ARCHS}"
  "${CMAKE_BIN}" --build "${ROOT}/build_mosaic_ffi" --target _core -j"${BC2_BUILD_JOBS:-$(nproc)}"
  ls -lh "${ROOT}"/vprot/design/mosaic/_core*.so
fi

if [[ "${BUILD_CF_AF2}" == "1" || "${BUILD_CF_AF3}" == "1" || "${BUILD_CF_EF2}" == "1" ]]; then
  echo "=== Building colabfold-cuda featurisers ==="
  bash "${ROOT}/third_party/colabfold-cuda/build.sh" featurise
fi

if [[ "${BUILD_CF_AF2}" == "1" ]]; then
  cf_archs="${ARCHS//;/ }"
  echo "=== Building colabfold-cuda cf-af2 (archs: ${cf_archs}) ==="
  bash "${ROOT}/third_party/colabfold-cuda/build.sh" --archs="${cf_archs}" af2
  rm -f "${ROOT}/third_party/colabfold-cuda/cf-af2.srchash"
fi

if [[ "${BUILD_CF_AF3}" == "1" ]]; then
  cf_archs="${ARCHS//;/ }"
  echo "=== Building colabfold-cuda cf-af3 (archs: ${cf_archs}) ==="
  bash "${ROOT}/third_party/colabfold-cuda/build.sh" --archs="${cf_archs}" af3
fi

if [[ "${BUILD_CF_EF2}" == "1" ]]; then
  cf_archs="${ARCHS//;/ }"
  echo "=== Building colabfold-cuda cf-ef2 (archs: ${cf_archs}) ==="
  bash "${ROOT}/third_party/colabfold-cuda/build.sh" --archs="${cf_archs}" ef2
fi

if [[ "${BUILD_VPROT_BINS}" == "1" ]]; then
  echo "=== Building standalone cuDesign CUDA binaries + mosaic._core (archs: ${ARCHS}) ==="
  "${CMAKE_BIN}" -S "${ROOT}" -B "${ROOT}/build" \
    -DCMAKE_CUDA_ARCHITECTURES="${ARCHS}" \
    -DVPROT_STATIC_CUDART=ON \
    -DVPROT_BUILD_PYTHON=ON \
    -DPython_EXECUTABLE="${PYTHON_BIN}" \
    -DPython3_EXECUTABLE="${PYTHON_BIN}"
  "${CMAKE_BIN}" --build "${ROOT}/build" -j"${BC2_BUILD_JOBS:-$(nproc)}"
  rm -f "${ROOT}/build/.vprot-bins.srchash"
fi

echo "=== Build complete ==="
echo "Verify with: cudesign info && cudesign engines"
