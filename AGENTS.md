# Flash Attention for GR（box_gr 分支）

本仓库 fork 自 Dao-AILab/flash-attention。`box_gr` 分支在 FA2 内核里加入了 compact bias 和 mask，提供 C 接口 `flash_attn_fwd_with_bias_and_mask` 和 `flash_attn_bwd_with_bias_and_mask`，并带有按显卡架构分发的 Hopper 专用内核和 SM100（B200）兼容处理。编译产物是 `libflashattn.so`。

使用方有两个，都只用上面两个 C 接口，不用 pip 包 `flash-attn` 的其他算子：

- PaddleBox：`flashattn.cmake` 固定本分支的提交。编译、部署到 PaddleBox 和 SM100 兼容说明见 [CLAUDE.md](CLAUDE.md)。
- torch_boxps（gr-engine，仓库 `baidu/fcr-model/gr-engine`）：`csrc/third-party/script/install_flashattn.sh` 的 `FLASHATTN_COMMIT` 固定同一个提交；调用方是 `csrc/operator/gpu/flash_attn_with_bias_and_mask_kernel.cu`，head dim 128、bf16、compact bias。

本文面向在这个分支里改内核的同学：谁在用哪些代码、bias 在内核里的位置、怎么只编译用到的部分、改完之后怎么交付。改代码时两个使用方固定的提交号都要顾及；只改文档不影响它们。

## 1. 目录结构与使用方

| `csrc/` 下的位置 | 内容 | 谁在用 |
|:---|:---|:---|
| `capi/flash_attn.h`、`capi/flash_attn.cu` | C 接口，共 6 个入口函数 | PaddleBox、torch_boxps；torch_boxps 只调用 `flash_attn_fwd_with_bias_and_mask` 和 `flash_attn_bwd_with_bias_and_mask` |
| `flash_attn/src/flash_fwd_kernel.h`、`flash_bwd_kernel.h`、`softmax.h` | FA2 内核主体（A100 风格；文件名里的 `sm80` 指内核风格，同一套代码按 `NVCC_ARCH_BIN` 编译到各个架构） | 都用 |
| `flash_attn/src/flash_{fwd,bwd}_hdim<H>_<dtype>_sm80.cu` | 按 head dim（32～256）和 dtype（fp16 / bf16）拆分的实例文件，前向 18 个、反向 16 个 | torch_boxps 只用 hdim128 bf16 的两个 |
| `flash_attn_with_bias_and_mask/flash_attn_with_bias_mask.cu` | 按显卡架构选择内核（`run_fwd_with_bias_mask`、`run_bwd_with_bias_mask`） | 都用 |
| `flash_attn_with_bias_and_mask/fmha_api.cpp`、`src/fmha_*` | FA1 风格的 cutlass 实现 | 只在 head dim 不属于 32 / 64 / 128 / 256 时才走 |
| `flash_attn_with_bias_and_mask/src/sm90/` | Hopper 专用内核（cutlass v4.3.1，WGMMA / TMA） | 只在 H100 / H800 上用 |
| `fused_dense_lib`、`layer_norm`、`rotary`、`xentropy`、`ft_attention` | 上游的其他算子 | 不链接进 `libflashattn.so` |

按显卡架构选择内核的逻辑（前向、反向相同）：

| 显卡 | 运行的内核 |
|:---|:---|
| sm80（A100） | FA2 内核 |
| sm90（H100 / H800） | compact bias 且 head dim 128 时用 Hopper 专用内核，它返回失败时退回 FA2 内核 |
| sm100 及以上（B200） | FA2 内核（A100 风格）。Hopper 内核用到的 WGMMA 指令在 sm100 上不可用，所以判断条件是 `dprops->major == 9` 而不是 `>= 9` |

## 2. bias 和 mask 在内核里的位置

- 输入的 compact bias 是一维 bf16：每个长度为 T 的序列占 `[num_heads, T, T]`，`bias_seq_offsets` 给出每个序列的起点。
- 前向 `flash_attn/src/flash_fwd_kernel.h`（`apply_compact_bias` 的两处调用，约 393 行和 524 行）：每算完一块 QK^T，按位置从全局内存读 bias 加到注意力分数上，随后由 `apply_attn_mask` 处理 mask。
- 反向 `flash_attn/src/flash_bwd_kernel.h`（约 839 行）：再读一遍 bias 来重算分数，并用 `store_compact_ds`（约 940 行）把分数的梯度写成一个同样是 T×T 布局的缓冲区，交给调用方处理。torch_boxps 在 Python 侧用 Triton scatter 把它加回到 `[token, num_heads, V]` 的紧凑形式。
- `apply_compact_bias`、`store_compact_ds` 定义在 `flash_attn/src/softmax.h`。
- 所以一次前向加反向里，T×T 的 bias 被读两遍，T×T 的分数梯度被写一遍、读一遍。

## 3. 编译

完整步骤见 [CLAUDE.md](CLAUDE.md)：`bash build.sh`（CMake），需要 gcc 10、CUDA 12.8、cmake >= 3.16；`NVCC_ARCH_BIN` 默认 `70-80-90-100`；缺少 `csrc/cutlass_v4` 时自动下载 cutlass v4.3.1；产物 `build/libflashattn.so`。补充几点：

- `csrc/CMakeLists.txt` 在 configure 阶段执行 `git submodule update --init --recursive`，需要 `.gitmodules` 里的两个 cutlass 子模块（`csrc/cutlass` 和 `csrc/flash_attn_with_bias_and_mask/cutlass`）。
- 三个编译目标：`flashattn`（动态库 = C 接口 + `FA2_SOURCES_CU` 里的 34 个实例文件）、`flashattn_with_bias_mask`（静态库，分发入口和 FA1 风格实现）、`flashattn_with_bias_mask_sm90`（静态库，用 `sm_90a` / `sm_100a` 编译）。动态库链接后两个静态库。
- `NVCC_ARCH_BIN` 是用 `-` 分隔的架构列表（例如 `70-80-90-100` 表示四个架构）；sm90 总会被加进去，供 H100 上 Hopper 内核失败时退回 FA2。
- 编译时间主要花在 34 个 FA2 实例文件上。只需要 head dim 128、bf16 时，可以把 `FA2_SOURCES_CU` 缩成 `cuda_utils.cu` 加 `flash_fwd_hdim128_bf16_sm80.cu`、`flash_bwd_hdim128_bf16_sm80.cu`，其他目标不动，`NVCC_ARCH_BIN` 按实际运行的显卡给（例如 A100 和 B200 用 `80-100`）。这种产物只能给 head dim 128、bf16 的调用方使用，不要用它替换公共的预编译包。

## 4. 改了内核之后

1. 在 `box_gr` 分支上提交并推送，记下新的提交号。
2. 编译出新的 `libflashattn.so`，上传到文件中心得到新的版本号（打包、上传、更新 `flashattn.cmake` 里预编译包版本号的做法见 CLAUDE.md）。
3. 两个使用方各自更新固定值：
   - PaddleBox：`flashattn.cmake` 里的提交号和预编译包版本号。
   - torch_boxps：gr-engine `csrc/third-party/script/install_flashattn.sh` 的 `FLASHATTN_COMMIT`（源码编译时）或预编译包地址；训练任务包 `script/cuda_conf.sh` 的 `FLASHATTN_URI`（运行时下载到 `lib/`）。
4. 只有 C 接口的参数发生变化时，才需要同步修改调用方（torch_boxps 是 `csrc/operator/gpu/flash_attn_with_bias_and_mask_kernel.cu`）并重新编译使用方；接口不变时只需要替换 `.so`。
5. 验证：用同一批输入对比新旧库的前向和反向输出，再跑一个短训练任务确认 AUC 没有变化。仓库自带的 `tests/` 是上游的 pytest，不覆盖带 bias / mask 的 C 接口，需要自己写对拍脚本。

## 5. 约束

- torch_boxps 使用的 `libflashattn.so` 由 gr-engine 的安装脚本在链接时用版本脚本限制为只导出 `flash_attn_*` 符号，并在安装后检查。新增的 C 接口要以 `flash_attn_` 开头，否则 torch_boxps 链接不到。
- Hopper 专用内核只在 sm90 上使用；B200 上跑的是 FA2 内核，没有用到 Blackwell 专用的矩阵乘指令。
- `fused_dense_lib`、`layer_norm`、`rotary`、`xentropy`、`ft_attention`、`training/`、`benchmarks/` 是上游代码，不参与本分支的产物，改动不要碰它们。
