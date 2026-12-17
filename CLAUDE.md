# Flash Attention for PaddleBox

从 PaddleBox 的 Flash Attention 内核代码衍生而来，增加了 SM90 Hopper (H100) WGMMA/TMA 内核和 SM100 (B200) 兼容性修复。

torch_boxps（gr-engine）也使用本分支。谁在用哪些代码、bias 在内核里的位置、只编译用到的部分和改内核后的交付流程见 [AGENTS.md](AGENTS.md)。

## 编译

### 前置条件

- GCC 10（`/opt/compiler/gcc-10/bin/g++`）
- CUDA 12.8（`/home/work/cuda-12.8`）
- CMake >= 3.16

### 编译命令

```bash
bash build.sh           # 默认编译，自动 clone cutlass v4.3.1
bash build.sh -j16      # 指定并行度
bash build.sh clean     # 清理构建目录
```

编译产物：`build/libflashattn.so`

### 编译配置

与 PaddleBox `build-tools/cuda128/compile.sh` 保持一致：

| 配置项 | 值 |
|-------|---|
| GCC | 10.1.0 (`/opt/compiler/gcc-10/bin/g++`) |
| CUDA | 12.8 (`/home/work/cuda-12.8/bin/nvcc`) |
| C++ 标准 | C++17 |
| NVCC ARCH | 70-80-90-100 |
| SM90 gencode | compute_90a / sm_90a |
| SM100 gencode | compute_100a / sm_100a |

### 依赖说明

- `csrc/cutlass/` — CuTe/CUTLASS v3.1.0（本地 submodule），FA1 SM80 内核使用
- `csrc/cutlass_v4/` — CUTLASS v4.3.1（`build.sh` 自动从 GitHub clone），SM90 内核使用
- `csrc/cutlass_v4/` 已在 `.gitignore` 中排除，不会提交到 git

### 环境变量

| 变量 | 默认值 | 说明 |
|------|-------|------|
| `CUDA_ROOT` | `/home/work/cuda-12.8` | CUDA 安装路径 |
| `CMAKE_BIN` | `$HOME/python3-gcc10-paddle/bin/cmake` | cmake 可执行文件路径 |

如需使用 PaddleBox 内部的 cutlass v4（跳过自动 clone），可传 CMake 参数：

```bash
mkdir -p build && cd build
cmake ../csrc -DCMAKE_CXX_COMPILER=/opt/compiler/gcc-10/bin/g++ \
    -DCMAKE_CUDA_COMPILER=/home/work/cuda-12.8/bin/nvcc \
    -DNVCC_ARCH_BIN=70-80-90-100 \
    -DCUTLASS_V4_DIR=<paddlebox>/build.cuda128/third_party/cutlass/src/extern_cutlass
```

## 部署到 PaddleBox

```bash
# 方式1：直接拷贝 .so（无需编译 whl）
cp build/libflashattn.so <paddlebox>/build.cuda128/python/paddle/libs/
cp build/libflashattn.so <paddlebox>/build.cuda128/third_party/install/flashattn/lib/

# 方式2：更新预编译缓存（CI 用）
# 1. 打包
mkdir -p flashattn_cuda12.8_gcc10/lib
cp build/libflashattn.so flashattn_cuda12.8_gcc10/lib/
tar czf flashattn_cuda12.8_gcc10.tar.gz flashattn_cuda12.8_gcc10/
# 2. 上传
rm -f flashattn_cuda12.8_gcc10.tar.gz.md5
bash ~/tools/datavc/datavc.sh -u /path/to/flashattn_cuda12.8_gcc10.tar.gz
# 3. 更新 flashattn.cmake 中 FA_PRECOMPILED_CACHE_URL 版本号
```

## SM100 (B200) 兼容性

SM100 不走 SM90 WGMMA 内核路径（`CUTE_ARCH_MMA_SM90A_ENABLED` 仅在 sm_90a 定义），回退到 SM80 HMMA 内核。

关键修改：所有 `dprops->major >= 9` 改为 `dprops->major == 9`，确保 SM100 使用 A100 风格的 tile 配置（已验证可用）。

## 分支说明

- `main` — 上游 Flash Attention
- `box_gr` — PaddleBox / torch_boxps 定制分支（PaddleBox 的 `flashattn.cmake` 和 gr-engine 的 `install_flashattn.sh` 都固定此分支的提交）
