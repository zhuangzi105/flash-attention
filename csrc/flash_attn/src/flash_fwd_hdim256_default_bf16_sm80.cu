// Copyright (c) 2023, Tri Dao.

// Default hdim256 forward selector for public FA2 entrypoints. Keep the 64x64
// bias-mask fallback in flash_fwd_hdim256_bf16_sm80.cu so that its TU only
// instantiates the known-good 64x64 kernel.

#include "flash_fwd_launch_template.h"

void run_mha_fwd_hdim256_force64_bf16(Flash_fwd_params &params, cudaStream_t stream);

void run_mha_fwd_hdim256_default_bf16(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr int Headdim = 256;
    int device;
    cudaGetDevice(&device);
    int max_smem_per_sm, max_smem_per_block;
    cudaError status_ = cudaDeviceGetAttribute(
        &max_smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
    status_ = cudaDeviceGetAttribute(
        &max_smem_per_block, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    BOOL_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            if (max_smem_per_block >= 2 * Headdim * (128 + 2 * 64)
                && max_smem_per_sm < 4 * Headdim * (64 + 2 * 64)) {
                run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 128, 64, 8, false, false, cutlass::bfloat16_t>, Is_dropout, Is_causal>(params, stream);
            } else {
                run_mha_fwd_hdim256_force64_bf16(params, stream);
            }
        });
    });
}
