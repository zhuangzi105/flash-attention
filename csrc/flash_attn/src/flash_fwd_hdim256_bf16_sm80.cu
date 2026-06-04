// Copyright (c) 2023, Tri Dao.

// Splitting the different head dimensions to different files to speed up compilation.

#include "flash_fwd_launch_template.h"

void run_mha_fwd_hdim256_force64_bf16(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr int Headdim = 256;
    BOOL_SWITCH(params.p_dropout < 1.f, Is_dropout, [&] {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 64, 64, 4, false, false, cutlass::bfloat16_t>, Is_dropout, Is_causal>(params, stream);
        });
    });
}

void run_mha_fwd_hdim256_default_bf16(Flash_fwd_params &params, cudaStream_t stream);

template<> void run_mha_fwd_<cutlass::bfloat16_t, 256>(Flash_fwd_params &params, cudaStream_t stream) {
    if (flash_fwd_force_hdim256_64x64) {
        run_mha_fwd_hdim256_force64_bf16(params, stream);
    } else {
        run_mha_fwd_hdim256_default_bf16(params, stream);
    }
}
