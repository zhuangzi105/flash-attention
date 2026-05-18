#!/bin/bash
# Build libflashattn.so independently from PaddleBox.
# This script produces a self-contained shared library that PaddleBox
# can use via the precompiled cache (deps_mirror.list / flashattn.cmake).
#
# Prerequisites:
#   - GCC 10 (default: /opt/compiler/gcc-10/bin/g++)
#   - CUDA 12.8 (default: /home/work/cuda-12.8)
#   - Set PADDLEBOX_CUDA_VERSION=cuda12_8 for PaddleBox compatibility
#
# Usage:
#   bash build.sh                   # default build
#   bash build.sh -j16              # custom parallelism
#   bash build.sh clean             # clean build

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# ---- Toolchain configuration (must match PaddleBox compile.sh) ----
# GCC 10
export PATH=/opt/compiler/gcc-10/bin:$PATH
export CMAKE_CXX_COMPILER=/opt/compiler/gcc-10/bin/g++
export CMAKE_C_COMPILER=/opt/compiler/gcc-10/bin/gcc

# CUDA 12.8
CUDA_ROOT=${CUDA_ROOT:-/home/work/cuda-12.8}
export CUDA_HOME=$CUDA_ROOT
export PATH=$CUDA_ROOT/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# CMake (use PaddleBox's cmake to ensure version compatibility)
CMAKE_BIN=${CMAKE_BIN:-$HOME/python3-gcc10-paddle/bin/cmake}
if [ ! -x "$CMAKE_BIN" ]; then
    echo "ERROR: cmake not found at $CMAKE_BIN"
    echo "Set CMAKE_BIN to a cmake >= 3.16 binary path"
    exit 1
fi
NVCC_ARCH_BIN="70-80-90-100"

# Handle clean
if [ "${1:-}" = "clean" ]; then
    echo "Cleaning build directory..."
    rm -rf "$BUILD_DIR"
    exit 0
fi

# TMPDIR for nvcc intermediate files
export TMPDIR="${BUILD_DIR}/tmp"
mkdir -p "$TMPDIR"

# Parallelism
JOBS="${1:--j$(nproc)}"
# Strip -j prefix if just a number
if [[ "$JOBS" =~ ^[0-9]+$ ]]; then
    JOBS="-j$JOBS"
fi

echo "============================================"
echo "Building libflashattn.so"
echo "  GCC:  $(g++ --version | head -1)"
echo "  CUDA: $(nvcc --version | tail -1)"
echo "  ARCH: $NVCC_ARCH_BIN"
echo "  JOBS: $JOBS"
echo "============================================"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# ---- Clone CUTLASS v4.3.1 for SM90 kernels (if not present) ----
CUTLASS_V4_DIR="${SCRIPT_DIR}/csrc/cutlass_v4"
if [ ! -f "${CUTLASS_V4_DIR}/include/cutlass/cutlass.h" ]; then
    echo "Cloning CUTLASS v4.3.1 for SM90 kernel support..."
    rm -rf "${CUTLASS_V4_DIR}"
    git clone --depth 1 --branch v4.3.1 https://github.com/NVIDIA/cutlass.git "${CUTLASS_V4_DIR}"
    if [ $? -ne 0 ]; then
        echo "ERROR: Failed to clone cutlass v4.3.1"
        echo "Set https_proxy if needed, or manually clone to ${CUTLASS_V4_DIR}"
        exit 1
    fi
    echo "CUTLASS v4.3.1 cloned successfully."
fi

"$CMAKE_BIN" "${SCRIPT_DIR}/csrc" \
    -DCMAKE_CXX_COMPILER=/opt/compiler/gcc-10/bin/g++ \
    -DCMAKE_C_COMPILER=/opt/compiler/gcc-10/bin/gcc \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=${CUDA_ROOT}/bin/nvcc \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DNVCC_ARCH_BIN=${NVCC_ARCH_BIN}

make $JOBS

echo ""
echo "Build successful!"
echo "Output: ${BUILD_DIR}/libflashattn.so"
echo ""
echo "To deploy to PaddleBox:"
echo "  cp ${BUILD_DIR}/libflashattn.so <paddlebox>/build.cuda128/python/paddle/libs/"
echo "  cp ${BUILD_DIR}/libflashattn.so <paddlebox>/build.cuda128/third_party/install/flashattn/lib/"
