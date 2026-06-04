/******************************************************************************
 * Copyright (c) 2022, Tri Dao.
 * Copyright (c) 2011-2021, NVIDIA CORPORATION.  All rights reserved.
 * 
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 * 
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ******************************************************************************/

#include "flash_attn_with_bias_mask.h"
#include "fmha.h"
#include "sm90/fmha_sm90_interface.h"

// FA2 forward/backward dispatch wrappers — implemented in capi/flash_attn.cu.
// Convert FMHA params to FA2 Flash_fwd/bwd_params and call run_mha_fwd/bwd.
extern "C" {
bool fa2_fwd_with_compact_bias(const void* q_ptr, const void* k_ptr, const void* v_ptr,
                                void* o_ptr, void* softmax_lse_ptr,
                                uint32_t q_row_stride, uint32_t k_row_stride, uint32_t v_row_stride,
                                uint32_t o_row_stride, uint32_t q_head_stride, uint32_t k_head_stride,
                                uint32_t v_head_stride, uint32_t o_head_stride,
                                int32_t* cu_seqlens_q, int32_t* cu_seqlens_k,
                                int b, int seqlen_q, int seqlen_k, int d, int h,
                                float scale_softmax, bool is_bf16, bool is_causal,
                                void* attn_bias_ptr, int32_t* bias_seq_offsets,
                                void* attn_mask_ptr,
                                int mask_head_mod_size, int mask_seq_mod_size, int mask_row_stride,
                                bool return_softmax, void* softmax_ptr,
                                void* workspace_ptr,
                                cudaStream_t stream);

bool fa2_bwd_with_compact_bias(const void* q_ptr, const void* k_ptr, const void* v_ptr,
                                const void* o_ptr, const void* softmax_lse_ptr,
                                uint32_t q_row_stride, uint32_t k_row_stride, uint32_t v_row_stride,
                                uint32_t o_row_stride, uint32_t q_head_stride, uint32_t k_head_stride,
                                uint32_t v_head_stride, uint32_t o_head_stride,
                                int32_t* cu_seqlens_q, int32_t* cu_seqlens_k,
                                int b, int seqlen_q, int seqlen_k, int d, int h,
                                float scale_softmax, bool is_bf16, bool is_causal,
                                void* attn_bias_ptr, int32_t* bias_seq_offsets,
                                void* attn_mask_ptr,
                                int mask_head_mod_size, int mask_seq_mod_size, int mask_row_stride,
                                void* attn_ds_ptr,
                                const void* do_ptr, void* dq_ptr, void* dk_ptr, void* dv_ptr,
                                uint32_t do_row_stride, uint32_t dq_row_stride, uint32_t dk_row_stride,
                                uint32_t dv_row_stride, uint32_t do_head_stride, uint32_t dq_head_stride,
                                uint32_t dk_head_stride, uint32_t dv_head_stride,
                                void* dq_accum_ptr, void* dsoftmax_sum,
                                cudaStream_t stream);
}
#include "utils.h"
#include <cstdlib>
#include <cstring>
#include "cuda_utils.h"
#include <cmath>
#include <limits>

#include "cuda.h"
#include "cuda_runtime.h"
#include "dlfcn.h"
#include "math.h"
#include <memory>
#include <mutex>
#include <stdexcept>

#include <exception>
#include <string>

#define FLASH_ATTN_ASSERT_CHECK(__cond)                                         \
    do {                                                                        \
        const bool __cond_var = (__cond);                                       \
        if (!__cond_var) {                                                      \
            ::std::string __err_msg = ::std::string("`") + #__cond +            \
            "` check failed at " + __FILE__ + ":" + ::std::to_string(__LINE__); \
          throw std::runtime_error(__err_msg);                                  \
        }                                                                       \
      } while (0)

#define FLASHATTNLIB_BEGIN_FUNC try {
#define FLASHATTNLIB_END_FUNC } catch (::std::exception &__e) { \
        flash_attn_set_error(__e.what());                       \
        return false;                                           \
    } catch (...) {                                             \
        flash_attn_set_error(nullptr);                          \
        return false;                                           \
    }

static bool env_flag_enabled(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::strcmp(value, "1") == 0;
}

void set_params_fprop_with_bias_mask(FMHA_fprop_params &params,
                                     // sizes
                                     const size_t b,
                                     const size_t seqlen_q,
                                     const size_t seqlen_k,
                                     const size_t h,
                                     const size_t d,
                                     // device pointers
                                     void *q,
                                     void *k,
                                     void *v,
                                     void *out,
                                     int32_t *cu_seqlens_q_d,
                                     int32_t *cu_seqlens_k_d,
                                     void *o_tmp_d, // temprary output
                                     void *s_d,     // softmax output
                                     void *softmax_lse_d,
                                     float p_dropout,
                                     float softmax_scale,
                                     bool is_causal,
                                     bool is_bf16,
                                     int num_splits,
                                     void *attn_mask = nullptr,
                                     void *attn_bias = nullptr,
                                     int bias_mod_size = 0,
                                     int bias_row_stride = 0,
                                     int mask_head_mod_size = 0,
                                     int mask_seq_mod_size = 0,
                                     int mask_row_stride = 0) {
    Data_type data_type = is_bf16 ? DATA_TYPE_BF16 : DATA_TYPE_FP16;

    // Reset the parameters
    memset(&params, 0, sizeof(params));

    params.is_bf16 = is_bf16;

    // Set the pointers and strides.
    params.q_ptr = q;
    params.k_ptr = k;
    params.v_ptr = v;
    params.q_row_stride_in_elts = h * d;
    params.k_row_stride_in_elts = h * d;
    params.v_row_stride_in_elts = h * d;
    params.q_head_stride_in_elts = d;
    params.k_head_stride_in_elts = d;
    params.v_head_stride_in_elts = d;
    params.o_ptr = out;
    params.o_row_stride_in_elts = h * d;
    params.o_head_stride_in_elts = d;
    params.o_tmp_ptr = o_tmp_d;
    params.o_tmp_row_stride_in_elts = h * d;
    params.o_tmp_head_stride_in_elts = d;

    params.cu_seqlens_q = cu_seqlens_q_d;
    params.cu_seqlens_k = cu_seqlens_k_d;

    // S = softmax(P)
    params.s_ptr = s_d;
    params.s_stride_in_bytes = get_size_in_bytes(b * h * seqlen_k, data_type);

    // Softmax sum
    params.softmax_lse_ptr = softmax_lse_d;

    // Set the dimensions.
    params.b = b;
    params.h = h;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.d = d;

    // attn mask & bias
    params.attn_mask_ptr = attn_mask;
    params.attn_bias_ptr = attn_bias;
    params.bias_mod_size = bias_mod_size;
    params.bias_row_stride = bias_row_stride;
    params.mask_head_mod_size = mask_head_mod_size;
    params.mask_seq_mod_size = mask_seq_mod_size;
    params.mask_row_stride = mask_row_stride;

    // Set the different scale values.
    // const float scale_bmm1 = 1.f / sqrtf(d);
    const float scale_bmm1 = softmax_scale;

    params.scale_bmm1f = scale_bmm1;
    set_alpha(params.scale_bmm1, scale_bmm1, data_type);

    // Set this to probability of keeping an element to simplify things.
    params.p_dropout = 1.f - p_dropout;
    // Convert p from float to int so we don't have to convert the random uint to float to compare.
    // [Minor] We want to round down since when we do the comparison we use <= instead of <
    params.p_dropout_in_uint = uint32_t(std::floor(params.p_dropout * 4294967295.0));
    params.p_dropout_in_uint16_t = uint16_t(std::floor(params.p_dropout * 65535.0));
    params.rp_dropout = 1.f / params.p_dropout;
    params.scale_bmm1_rp_dropout = params.rp_dropout * params.scale_bmm1f;
    FLASH_ATTN_ASSERT_CHECK(p_dropout < 1.f);
    set_alpha(params.scale_dropout, params.rp_dropout, data_type);

    params.is_causal = is_causal;
    params.num_splits = num_splits;
}

void set_params_dgrad_with_bias_mask(FMHA_dgrad_params &params,
                                     const size_t b, // sizes
                                     const size_t seqlen_q,
                                     const size_t seqlen_k,
                                     const size_t h,
                                     const size_t d,
                                     void *q, // device pointers
                                     void *k,
                                     void *v,
                                     void *out,
                                     void *dq,
                                     void *dk,
                                     void *dv,
                                     int32_t *cu_seqlens_q_d,
                                     int32_t *cu_seqlens_k_d,
                                     void *dq_tmp_d,
                                     void *do_packed_d,
                                     void *softmax_lse_d,
                                     void *dsoftmax_sum_d,
                                     float p_dropout,
                                     float softmax_scale,
                                     bool is_causal,
                                     bool is_bf16,
                                     int num_splits,
                                     void *attn_mask = nullptr,
                                     void *attn_bias = nullptr,
                                     void *attn_ds = nullptr,
                                     int bias_mod_size = 0,
                                     int bias_row_stride = 0,
                                     int mask_head_mod_size = 0,
                                     int mask_seq_mod_size = 0,
                                     int mask_row_stride = 0) {
    set_params_fprop_with_bias_mask(params,
                                    b, 
                                    seqlen_q,
                                    seqlen_k,
                                    h,
                                    d,
                                    q,
                                    k,
                                    v,
                                    out,
                                    cu_seqlens_q_d,
                                    cu_seqlens_k_d,
                                    dq_tmp_d,  // Reusing the o_tmp_ptr variable to store dq_tmp
                                    nullptr,
                                    softmax_lse_d,
                                    p_dropout,
                                    softmax_scale,
                                    is_causal,
                                    is_bf16,
                                    num_splits,
                                    attn_mask,
                                    attn_bias,
                                    bias_mod_size,
                                    bias_row_stride,
                                    mask_head_mod_size,
                                    mask_seq_mod_size,
                                    mask_row_stride);

    // Set the pointers and strides.
    params.dq_ptr = dq;
    params.dk_ptr = dk;
    params.dv_ptr = dv;
    params.dq_row_stride_in_elts = h * d;
    params.dk_row_stride_in_elts = h * d;
    params.dv_row_stride_in_elts = h * d;
    params.dq_head_stride_in_elts = d;
    params.dk_head_stride_in_elts = d;
    params.dv_head_stride_in_elts = d;
    params.do_ptr = do_packed_d;

    // Softmax sum
    params.dsoftmax_sum = dsoftmax_sum_d;
    params.attn_ds_ptr = attn_ds;
}

bool run_fwd_with_bias_mask(Launch_params<FMHA_fprop_params> &launch_params,
                            const bool configure,
                            void* workspace_ptr = nullptr) {
    bool status = true;
    // SM90 dispatch: arch == 9 && bias_layout == 2 && hdim == 128 && !configure
    // Note: SM100+ (arch >= 10) falls back to SM80-style kernel because
    // CUTE_ARCH_MMA_SM90A_ENABLED is not defined for compute_100a
    // (__CUDA_ARCH_FEAT_SM90_ALL is SM90-only), causing wgmma.fence
    // runtime assertion failure. SM80 fallback works correctly on SM100+.
    if (launch_params.params.arch == 9
        && launch_params.params.bias_layout == 2
        && launch_params.params.d == 128
        && !configure) {
        auto &p = launch_params.params;
        SM90_fwd_params sm90p{};
        sm90p.q_ptr = p.q_ptr;
        sm90p.k_ptr = p.k_ptr;
        sm90p.v_ptr = p.v_ptr;
        sm90p.o_ptr = p.o_ptr;
        sm90p.softmax_lse_ptr = p.softmax_lse_ptr;
        sm90p.q_row_stride = p.q_row_stride_in_elts;
        sm90p.k_row_stride = p.k_row_stride_in_elts;
        sm90p.v_row_stride = p.v_row_stride_in_elts;
        sm90p.o_row_stride = p.o_row_stride_in_elts;
        sm90p.q_head_stride = p.q_head_stride_in_elts;
        sm90p.k_head_stride = p.k_head_stride_in_elts;
        sm90p.v_head_stride = p.v_head_stride_in_elts;
        sm90p.o_head_stride = p.o_head_stride_in_elts;
        sm90p.cu_seqlens_q = p.cu_seqlens_q;
        sm90p.cu_seqlens_k = p.cu_seqlens_k;
        sm90p.b = p.b;
        sm90p.seqlen_q = p.seqlen_q;
        sm90p.seqlen_k = p.seqlen_k;
        sm90p.d = p.d;
        sm90p.h = p.h;
        sm90p.total_q = p.total_q;
        sm90p.total_k = p.total_k;
        sm90p.scale = p.scale_bmm1f;
        sm90p.is_bf16 = p.is_bf16;
        sm90p.is_causal = p.is_causal;
        sm90p.attn_bias_ptr = p.attn_bias_ptr;
        sm90p.attn_mask_ptr = p.attn_mask_ptr;
        sm90p.bias_seq_offsets = p.bias_seq_offsets;
        sm90p.mask_head_mod_size = p.mask_head_mod_size;
        sm90p.mask_seq_mod_size = p.mask_seq_mod_size;
        sm90p.mask_row_stride = p.mask_row_stride;
        sm90p.num_sm = p.num_sm;
        status = run_fmha_fwd_with_mask_bias_sm90(sm90p, launch_params.stream, workspace_ptr);
        if (status) return true;
        // SM90 kernel returned false (stub/unsupported), fall through to SM80
    }
    const bool enable_fa2_fwd =
        launch_params.params.d == 32 || launch_params.params.d == 64 ||
        launch_params.params.d == 128 || launch_params.params.d == 256;
    const bool use_fa2_fwd =
        !configure &&
        enable_fa2_fwd &&
        (launch_params.params.bias_layout == 2 ||
         (launch_params.params.d == 256 &&
          launch_params.params.attn_bias_ptr == nullptr)) &&
        (launch_params.params.arch != 9 || launch_params.params.d == 256);
    if (use_fa2_fwd) {
        auto &p = launch_params.params;
        if (env_flag_enabled("FA2_COMPACT_DEBUG")) {
            fprintf(stderr,
                    "[FA2_COMPACT_FORWARD] b=%d h=%d d=%d seqlen_q=%d seqlen_k=%d total_q=%d total_k=%d scale=%f causal=%d bf16=%d q_stride=%u/%u k_stride=%u/%u v_stride=%u/%u o_stride=%u/%u mask_mod=%d/%d mask_row=%d bias=%p mask=%p lse=%p\n",
                    p.b, p.h, p.d, p.seqlen_q, p.seqlen_k, p.total_q, p.total_k,
                    p.scale_bmm1f, p.is_causal, p.is_bf16,
                    p.q_row_stride_in_elts, p.q_head_stride_in_elts,
                    p.k_row_stride_in_elts, p.k_head_stride_in_elts,
                    p.v_row_stride_in_elts, p.v_head_stride_in_elts,
                    p.o_row_stride_in_elts, p.o_head_stride_in_elts,
                    p.mask_head_mod_size, p.mask_seq_mod_size, p.mask_row_stride,
                    p.attn_bias_ptr, p.attn_mask_ptr, p.softmax_lse_ptr);
        }
        return fa2_fwd_with_compact_bias(
            p.q_ptr, p.k_ptr, p.v_ptr, p.o_ptr, p.softmax_lse_ptr,
            p.q_row_stride_in_elts, p.k_row_stride_in_elts, p.v_row_stride_in_elts,
            p.o_row_stride_in_elts, p.q_head_stride_in_elts, p.k_head_stride_in_elts,
            p.v_head_stride_in_elts, p.o_head_stride_in_elts,
            p.cu_seqlens_q, p.cu_seqlens_k,
            p.b, p.seqlen_q, p.seqlen_k, p.d, p.h,
            p.scale_bmm1f, p.is_bf16, p.is_causal,
            p.attn_bias_ptr, p.bias_seq_offsets,
            p.attn_mask_ptr,
            p.mask_head_mod_size, p.mask_seq_mod_size, p.mask_row_stride,
            false, nullptr,
            workspace_ptr,
            launch_params.stream);
    }
    if (launch_params.params.d == 32) {
        status = run_fmha_fwd_with_mask_bias_hdim32(launch_params, configure);
    } else if (launch_params.params.d == 64) {
        status = run_fmha_fwd_with_mask_bias_hdim64(launch_params, configure);
    } else if (launch_params.params.d == 128) {
        status = run_fmha_fwd_with_mask_bias_hdim128(launch_params, configure);
    }
    return status;
}

bool run_bwd_with_bias_mask(FMHA_dgrad_params &params,
                            cudaStream_t stream,
                            void* workspace_ptr = nullptr) {
    bool status = true;
    // SM90 dispatch: arch == 9 && bias_layout == 2 && hdim == 128
    // Note: SM100+ falls back to SM80-style kernel (see run_fwd_with_bias_mask comment)
    if (params.arch == 9
        && params.bias_layout == 2
        && params.d == 128
        && workspace_ptr != nullptr) {
        SM90_fwd_params sm90p{};
        auto &p = params;
        // Forward-shared fields
        sm90p.q_ptr = p.q_ptr;
        sm90p.k_ptr = p.k_ptr;
        sm90p.v_ptr = p.v_ptr;
        sm90p.o_ptr = p.o_ptr;
        sm90p.softmax_lse_ptr = p.softmax_lse_ptr;
        sm90p.q_row_stride = p.q_row_stride_in_elts;
        sm90p.k_row_stride = p.k_row_stride_in_elts;
        sm90p.v_row_stride = p.v_row_stride_in_elts;
        sm90p.o_row_stride = p.o_row_stride_in_elts;
        sm90p.q_head_stride = p.q_head_stride_in_elts;
        sm90p.k_head_stride = p.k_head_stride_in_elts;
        sm90p.v_head_stride = p.v_head_stride_in_elts;
        sm90p.o_head_stride = p.o_head_stride_in_elts;
        sm90p.cu_seqlens_q = p.cu_seqlens_q;
        sm90p.cu_seqlens_k = p.cu_seqlens_k;
        sm90p.b = p.b;
        sm90p.seqlen_q = p.seqlen_q;
        sm90p.seqlen_k = p.seqlen_k;
        sm90p.d = p.d;
        sm90p.h = p.h;
        sm90p.total_q = p.total_q;
        sm90p.total_k = p.total_k;
        sm90p.scale = p.scale_bmm1f;
        sm90p.is_bf16 = p.is_bf16;
        sm90p.is_causal = p.is_causal;
        sm90p.attn_bias_ptr = p.attn_bias_ptr;
        sm90p.attn_mask_ptr = p.attn_mask_ptr;
        sm90p.bias_seq_offsets = p.bias_seq_offsets;
        sm90p.mask_head_mod_size = p.mask_head_mod_size;
        sm90p.mask_seq_mod_size = p.mask_seq_mod_size;
        sm90p.mask_row_stride = p.mask_row_stride;
        sm90p.num_sm = p.num_sm;
        // Backward-specific fields
        sm90p.do_ptr = p.do_ptr;
        sm90p.dq_ptr = p.dq_ptr;
        sm90p.dk_ptr = p.dk_ptr;
        sm90p.dv_ptr = p.dv_ptr;
        sm90p.do_row_stride = p.dq_row_stride_in_elts;  // dO has same layout as dQ
        sm90p.dq_row_stride = p.dq_row_stride_in_elts;
        sm90p.dk_row_stride = p.dk_row_stride_in_elts;
        sm90p.dv_row_stride = p.dv_row_stride_in_elts;
        sm90p.do_head_stride = p.dq_head_stride_in_elts;
        sm90p.dq_head_stride = p.dq_head_stride_in_elts;
        sm90p.dk_head_stride = p.dk_head_stride_in_elts;
        sm90p.dv_head_stride = p.dv_head_stride_in_elts;
        sm90p.dsoftmax_sum = p.dsoftmax_sum;
        sm90p.attn_ds_ptr = p.attn_ds_ptr;
        sm90p.d_rounded = p.d;
        sm90p.dv_rounded = p.d;
        sm90p.seqlen_q_rounded = p.seqlen_q;
        sm90p.seqlen_k_rounded = p.seqlen_k;
        sm90p.dq_accum_ptr = nullptr;
        sm90p.dk_accum_ptr = nullptr;
        sm90p.dv_accum_ptr = nullptr;
        sm90p.dq_semaphore = nullptr;
        sm90p.dk_semaphore = nullptr;
        sm90p.dv_semaphore = nullptr;
        status = run_fmha_bwd_with_mask_bias_sm90(sm90p, stream, workspace_ptr);
        if (status) return true;
        // SM90 kernel returned false, fall through to SM80
    }
    // FA2 dispatch: use run_mha_bwd for compact bias/mask backward. SM90 keeps
    // its dedicated hdim128 kernel, but hdim256 falls back to FA2 as requested.
    const bool enable_fa2_bwd =
        params.d == 32 || params.d == 64 || params.d == 128 ||
        params.d == 256;
    const bool use_fa2_bwd =
        enable_fa2_bwd &&
        (params.bias_layout == 2 ||
         (params.d == 256 && params.attn_bias_ptr == nullptr)) &&
        (params.arch != 9 || params.d == 256) &&
        workspace_ptr != nullptr;
    if (use_fa2_bwd) {
        if (env_flag_enabled("FA2_COMPACT_DEBUG")) {
            fprintf(stderr,
                    "[FA2_COMPACT_BWD] b=%d h=%d d=%d seqlen_q=%d seqlen_k=%d total_q=%d total_k=%d scale=%f causal=%d bf16=%d q_stride=%u/%u k_stride=%u/%u v_stride=%u/%u o_stride=%u/%u do_stride=%u/%u dq_stride=%u/%u dk_stride=%u/%u dv_stride=%u/%u mask_mod=%d/%d mask_row=%d bias=%p mask=%p lse=%p ds=%p\n",
                    params.b, params.h, params.d, params.seqlen_q, params.seqlen_k,
                    params.total_q, params.total_k, params.scale_bmm1f,
                    params.is_causal, params.is_bf16,
                    params.q_row_stride_in_elts, params.q_head_stride_in_elts,
                    params.k_row_stride_in_elts, params.k_head_stride_in_elts,
                    params.v_row_stride_in_elts, params.v_head_stride_in_elts,
                    params.o_row_stride_in_elts, params.o_head_stride_in_elts,
                    params.dq_row_stride_in_elts, params.dq_head_stride_in_elts,
                    params.dq_row_stride_in_elts, params.dq_head_stride_in_elts,
                    params.dk_row_stride_in_elts, params.dk_head_stride_in_elts,
                    params.dv_row_stride_in_elts, params.dv_head_stride_in_elts,
                    params.mask_head_mod_size, params.mask_seq_mod_size, params.mask_row_stride,
                    params.attn_bias_ptr, params.attn_mask_ptr,
                    params.softmax_lse_ptr, params.attn_ds_ptr);
        }
        return fa2_bwd_with_compact_bias(
            params.q_ptr, params.k_ptr, params.v_ptr, params.o_ptr, params.softmax_lse_ptr,
            params.q_row_stride_in_elts, params.k_row_stride_in_elts, params.v_row_stride_in_elts,
            params.o_row_stride_in_elts, params.q_head_stride_in_elts, params.k_head_stride_in_elts,
            params.v_head_stride_in_elts, params.o_head_stride_in_elts,
            params.cu_seqlens_q, params.cu_seqlens_k,
            params.b, params.seqlen_q, params.seqlen_k, params.d, params.h,
            params.scale_bmm1f, params.is_bf16, params.is_causal,
            params.attn_bias_ptr, params.bias_seq_offsets,
            params.attn_mask_ptr,
            params.mask_head_mod_size, params.mask_seq_mod_size, params.mask_row_stride,
            params.attn_ds_ptr,
            params.do_ptr, params.dq_ptr, params.dk_ptr, params.dv_ptr,
            params.dq_row_stride_in_elts, params.dq_row_stride_in_elts, params.dk_row_stride_in_elts,
            params.dv_row_stride_in_elts, params.dq_head_stride_in_elts, params.dq_head_stride_in_elts,
            params.dk_head_stride_in_elts, params.dv_head_stride_in_elts,
            workspace_ptr, params.dsoftmax_sum,
            stream);
    }
    if (params.d == 256) {
        return false;
    }
    if (params.d == 32) {
        status = run_fmha_bwd_with_mask_bias_hdim32(params, stream);
    } else if (params.d == 64) {
        status = run_fmha_bwd_with_mask_bias_hdim64(params, stream);
    } else if (params.d == 128) {
        status = run_fmha_bwd_with_mask_bias_hdim128(params, stream);
    }
    return status;
}

#ifdef __cplusplus
extern "C" {
#endif


// For just alphafold2
bool flash_attn_fwd_with_bias_and_mask_(
        const void *q,              // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
        const void *k,              // total_k x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
        const void *v,              // total_k x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
        void *out,                  // total_q x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
        const int32_t *cu_seqlens_q,   // int32, batch_size+1, starting offset of each sequence
        const int32_t *cu_seqlens_k,   // int32, batch_size+1, starting offset of each sequence
        const int total_q,
        const int total_k,
        const int batch_size,
        const int num_heads,
        const int head_size,
        const int max_seqlen_q_,
        const int max_seqlen_k_,
        const float p_dropout,
        const float softmax_scale,
        const bool zero_tensors,
        const bool is_bf16,
        const int  num_splits,        // SMs per attention matrix, can be 1
        void *softmax_lse_ptr,       // softmax log_sum_exp
        void *workspace_ptr,
        uint64_t *workspace_size,
        cudaStream_t stream,
        uint64_t seed,
        uint64_t offset,
        const void *attn_mask = nullptr,
        const void *attn_bias = nullptr,
        const int64_t* mask_dims = nullptr,
        const int64_t* bias_dims = nullptr,
        const bool is_causal,
        const int32_t* bias_seq_offsets) {
    FLASHATTNLIB_BEGIN_FUNC

    auto dprops = GetDeviceProperties(-1);
    bool is_sm75 = dprops->major == 7 && dprops->minor == 5;
    bool is_sm80 = dprops->major == 8 && dprops->minor == 0;
    bool is_sm8x = dprops->major == 8 && dprops->minor >= 0;
    bool is_sm90_or_larger = dprops->major >= 9;

    FLASH_ATTN_ASSERT_CHECK(is_sm8x || is_sm75 || is_sm90_or_larger);
    FLASH_ATTN_ASSERT_CHECK(batch_size > 0);
    FLASH_ATTN_ASSERT_CHECK((head_size % 8 == 0) && (head_size <= 256));
    if (head_size > 128) {
        FLASH_ATTN_ASSERT_CHECK(is_sm8x || is_sm90_or_larger);
    }

    int blocksize_c = head_size > 64 ? 128 : 256;
    // Need to round max_seqlen_k to multiples of blocksize_c
    int max_seqlen_k = ((max_seqlen_k_ + blocksize_c - 1) / blocksize_c) * blocksize_c;
    if( max_seqlen_k_ <= 128 ) {
        max_seqlen_k = 128;
    } else if( max_seqlen_k_ <= 256 ) {
        max_seqlen_k = 256;
    }
    int max_seqlen_q = ((max_seqlen_q_ + 128 - 1) / 128) * 128;  // round-128 to match Paddle's lse buffer allocation stride
    bool loop = max_seqlen_k > blocksize_c;

    void* o_tmp_ptr = workspace_ptr;
    // nullptr out to calculate workspace size
    if (out == nullptr) {
        uint64_t ws = loop ? uint64_t(total_q) * num_heads * head_size * sizeof(float) : 0;
        if ((dprops->major != 9 &&
             (head_size == 32 || head_size == 64 || head_size == 128)) ||
            head_size == 256) {
            uint64_t fa2_lse_tmp = uint64_t(batch_size) * num_heads * max_seqlen_q * sizeof(float);
            ws = std::max(ws, fa2_lse_tmp);
        }
        // SM90 path needs workspace for temporary LSE buffer (FA3 varlen LSE layout)
        // Note: SM100+ uses SM80 kernel, so only SM90 (major == 9) needs this extra workspace
        if (dprops->major == 9 && head_size == 128) {
            uint64_t lse_tmp_size = uint64_t(num_heads) * uint64_t(total_q) * sizeof(float);
            ws = std::max(ws, lse_tmp_size);
        }
        *workspace_size = ws;
        return true;
    }

    int bias_mod_size = attn_bias ? bias_dims[0] : 0;
    int bias_row_stride = attn_bias ? (int)bias_dims[3] : 0;
    // Detect row-packed 3-D layout: bias_dims[2]==1 signals [total_S, H, msl]
    int bias_layout = (attn_bias && bias_dims[2] == 1) ? 1 : 0;
    if (attn_bias) {
        FLASH_ATTN_ASSERT_CHECK(bias_dims[1] == num_heads);
    }

    int mask_head_mod_size = attn_mask ? mask_dims[1] : 0;
    int mask_seq_mod_size  = attn_mask ? mask_dims[2] : 0;
    int mask_row_stride    = attn_mask ? (int)mask_dims[3] : 0;
    if (attn_mask) {
        FLASH_ATTN_ASSERT_CHECK(mask_dims[1] == 1 || mask_dims[1] == num_heads);
        FLASH_ATTN_ASSERT_CHECK(mask_dims[2] == 1 || mask_dims[2] == max_seqlen_q_);
    }

    if (attn_bias || attn_mask) {
        // When attn_bias or attn_mask is not nullptr, softmax_scale must be 1.
        FLASH_ATTN_ASSERT_CHECK(softmax_scale == 1.0f);
    }

    bool return_softmax = false;
    bool is_dropout = p_dropout > 0.f;
    Launch_params<FMHA_fprop_params> launch_params(dprops, stream, is_dropout, return_softmax);

    if (zero_tensors) {
        SetZero(out,  2, {total_q, num_heads, head_size}, stream);
        SetConstValue<float>(softmax_lse_ptr, -std::numeric_limits<float>::infinity(), uint64_t(batch_size) * num_heads * max_seqlen_q, stream);   
    }

    set_params_fprop_with_bias_mask(launch_params.params,
                                    batch_size,
                                    max_seqlen_q,
                                    max_seqlen_k,
                                    num_heads,
                                    head_size,
                                    const_cast<void*>(q),
                                    const_cast<void*>(k),
                                    const_cast<void*>(v),
                                    const_cast<void*>(out),
                                    const_cast<int32_t*>(cu_seqlens_q),
                                    const_cast<int32_t*>(cu_seqlens_k),
                                    loop ? o_tmp_ptr : nullptr,
                                    nullptr,
                                    softmax_lse_ptr,
                                    p_dropout,
                                    softmax_scale,
                                    is_causal,
                                    is_bf16,
                                    num_splits,
                                    const_cast<void*>(attn_mask),
                                    const_cast<void*>(attn_bias),
                                    bias_mod_size,
                                    bias_row_stride,
                                    mask_head_mod_size,
                                    mask_seq_mod_size,
                                    mask_row_stride);
    launch_params.params.bias_layout = bias_layout;
    // Compact varlen layout: override bias_layout and set seq_offsets
    launch_params.params.bias_seq_offsets = nullptr;
    if (bias_seq_offsets != nullptr) {
        launch_params.params.bias_layout = 2;
        launch_params.params.bias_seq_offsets = const_cast<int32_t*>(bias_seq_offsets);
    }
    FLASH_ATTN_ASSERT_CHECK(
        head_size <= 128 || launch_params.params.bias_layout == 2 ||
        launch_params.params.attn_bias_ptr == nullptr);
    // SM90 arch dispatch fields
    launch_params.params.arch = dprops->major;
    launch_params.params.num_sm = dprops->multiProcessorCount;
    // Total token counts for SM90 varlen kernel
    launch_params.params.total_q = total_q;
    launch_params.params.total_k = total_k;
    run_fwd_with_bias_mask(launch_params, /*configure=*/ true);

    if (is_dropout) {
        launch_params.params.philox_args = PhiloxCudaState(seed, offset);
    }
    bool status = run_fwd_with_bias_mask(launch_params, /*configure=*/false, workspace_ptr);
    return status;
    FLASHATTNLIB_END_FUNC 
}


bool flash_attn_bwd_with_bias_and_mask_(
        const void *q,              // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
        const void *k,              // total_k x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
        const void *v,              // total_k x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
        void *dq,                   // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
        void *dk,                   // total_k x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
        void *dv,                   // total_k x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
        const void *out,            // total_q x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
        const void *dout,           // total_q x num_heads, x head_size
        const int32_t *cu_seqlens_q,   // int32, batch_size+1
        const int32_t *cu_seqlens_k,   // int32, batch_size+1
        const int total_q,
        const int total_k,
        const int batch_size,
        const int num_heads,
        const int head_size,
        const int max_seqlen_q_,
        const int max_seqlen_k_,
        const float p_dropout,
        const float softmax_scale,
        const bool zero_tensors,
        const bool is_bf16,
        const int num_splits,
        const void *softmax_lse_ptr,
        void *dsoftmax_ptr,
        void *dbias_ptr,
        void *workspace_ptr,
        uint64_t *workspace_size,
        cudaStream_t stream,
        uint64_t seed,
        uint64_t offset,
        const void* attn_mask = nullptr,
        const void* attn_bias = nullptr,
        const int64_t* mask_dims = nullptr,
        const int64_t* bias_dims = nullptr,
        const bool is_causal,
        const int32_t* bias_seq_offsets) {
    // printf("backward seed %jd offset %jd\b", seed, offset);
    FLASHATTNLIB_BEGIN_FUNC
    auto dprops = GetDeviceProperties(-1);
    bool is_sm75 = dprops->major == 7 && dprops->minor == 5;
    bool is_sm80 = dprops->major == 8 && dprops->minor == 0;
    bool is_sm8x = dprops->major == 8 && dprops->minor >= 0;
    bool is_sm90_or_larger = dprops->major >= 9;
    FLASH_ATTN_ASSERT_CHECK(is_sm8x || is_sm75 || is_sm90_or_larger);

    bool is_dropout = p_dropout > 0.0;

    FLASH_ATTN_ASSERT_CHECK(batch_size > 0);
    FLASH_ATTN_ASSERT_CHECK((head_size % 8 == 0) && (head_size <= 256));
    if (head_size > 64) {  // TODO: eventually we should support SM86 and SM70 with d=128 as well
        FLASH_ATTN_ASSERT_CHECK(is_sm80 || is_sm90_or_larger);
    }

    int blocksize_c = (head_size > 64 || (is_sm75 && head_size > 32)) ? 128 : 256;
    int max_seqlen_k = ((max_seqlen_k_ + blocksize_c - 1) / blocksize_c) * blocksize_c;
    if( max_seqlen_k_ <= 128 ) {
        max_seqlen_k = 128;
    } else if( max_seqlen_k_ <= 256 ) {
        max_seqlen_k = 256;
    }
    int max_seqlen_q = ((max_seqlen_q_ + 128 - 1) / 128) * 128;  // round-128 to match Paddle's lse buffer allocation stride
    bool loop = max_seqlen_k > blocksize_c;

    void *dq_tmp_ptr = workspace_ptr;
    // nullptr out to calculate workspace size
    if (out == nullptr) {
        // There are two cases no need to allocate workspace:
        // 1) num_splits == 1
        // 2) num_splits == 0 for auto calculation, result to num_splits == 1
        // we do allocation for case 2 for simplicity
        if (num_splits == 1) {
            *workspace_size = 0;
        } else {
            *workspace_size = uint64_t(total_q) * num_heads * head_size * sizeof(float);
        }
        // SM90 backward needs workspace for dQaccum (fp32) + LSE_log2 + dPsum + raw_LSE_temp
        // Note: SM100+ uses SM80 kernel, so only SM90 (major == 9) needs this extra workspace
        if (dprops->major == 9 && head_size == 128) {
            // Padded sizes matching SeqlenInfo formula:
            // offset_q_padded = (cu_seqlens_q[bidb] + bidb * kBlockM) / kBlockM * kBlockM
            // The padded size depends on kBlockM: causal=64, non-causal=80.
            // A smaller kBlockM can produce a LARGER padded value (finer rounding
            // granularity), but a larger kBlockM can also be larger in other cases.
            // We must take the max over both possible kBlockM values.
            // E.g. total_q=2166, batch=1:
            //   kBlockM=64 => ceil((2166+64+63)/64)*64 = 2304
            //   kBlockM=80 => ceil((2166+80+79)/80)*80 = 2320  <-- LARGER
            // But also: total_q=150, batch=1:
            //   kBlockM=64 => ceil((150+64+63)/64)*64 = 256
            //   kBlockM=80 => ceil((150+80+79)/80)*80 = 240
            //   Here kBlockM=64 gives the LARGER value!
            // The old code used kBlockM_max=80 only, which underestimated the
            // causal path for sl=129-160, causing workspace buffer overflow and
            // dk corruption (bug: NH=4 causal produced large integer dk values
            // like 294, 524, 3680).
            int const kBlockM_vals[2] = {64, 80};
            uint64_t total_q_padded = 0;
            for (int kbm : kBlockM_vals) {
                uint64_t padded = uint64_t((total_q + batch_size * kbm + kbm - 1) / kbm) * kbm;
                total_q_padded = std::max(total_q_padded, padded);
            }
            int d_rounded = ((head_size + 31) / 32) * 32;
            uint64_t dqaccum_size = total_q_padded * num_heads * d_rounded * sizeof(float);
            // LSE_log2 + dPsum + raw_LSE_temp = 3 buffers of [h * total_q_padded] floats
            uint64_t stats_size = 3 * uint64_t(num_heads) * total_q_padded * sizeof(float);
            uint64_t sem_size = 4096 * sizeof(int);  // generous semaphore space
            *workspace_size = std::max(*workspace_size, dqaccum_size + stats_size + sem_size);
        }
        // FA2 seqk_parallel backward (arch != 9, compact bias, hdim32/64/128) always needs
        // dq_accum workspace, even when loop=false.  The workspace is indexed as
        // [b][h][seqlen_q_rounded][d_rounded] which can be larger than the FMHA
        // allocation of [total_q][h][d].
        if ((dprops->major != 9 &&
             (head_size == 32 || head_size == 64 || head_size == 128)) ||
            head_size == 256) {
            int seqlen_q_rounded = ((max_seqlen_q + 128 - 1) / 128) * 128;
            int d_rounded = ((head_size + 31) / 32) * 32;
            uint64_t fa2_dqaccum = uint64_t(batch_size) * num_heads * seqlen_q_rounded * d_rounded * sizeof(float);
            uint64_t fa2_dsoftmax = uint64_t(batch_size) * num_heads * seqlen_q_rounded * sizeof(float);
            uint64_t fa2_lse = uint64_t(batch_size) * num_heads * max_seqlen_q * sizeof(float);
            uint64_t fa2_workspace = ((fa2_dqaccum + 255) / 256) * 256
                                    + ((fa2_dsoftmax + 255) / 256) * 256
                                    + ((fa2_lse + 255) / 256) * 256;
            *workspace_size = std::max(*workspace_size, fa2_workspace);
        }
        return true;
    }

    int bias_mod_size = 0;
    int bias_row_stride = 0;
    int bias_layout = 0;
    if (attn_bias) {
        // check attn_bias shape
        bias_mod_size = bias_dims[0];
        bias_row_stride = (int)bias_dims[3];
        bias_layout = (bias_dims[2] == 1) ? 1 : 0;
        if (bias_seq_offsets != nullptr) {
            bias_layout = 2;  // compact varlen; dbias zeroed by Paddle layer
        } else if (bias_layout == 1) {
            // Row-packed 3-D: dbias shape = [bias_dims[0], num_heads, 1, bias_row_stride]
            SetZero(dbias_ptr, 2, {(int)bias_dims[0], num_heads, 1, bias_row_stride}, stream);
        } else {
            SetZero(dbias_ptr, 2, {batch_size, num_heads, max_seqlen_q_, max_seqlen_k_}, stream);
        }
        FLASH_ATTN_ASSERT_CHECK(bias_dims[1] == num_heads);
    }

    int mask_head_mod_size = 0;
    int mask_seq_mod_size = 0;
    int mask_row_stride = 0;
    if (attn_mask) {
        // last two dimension
        mask_head_mod_size = mask_dims[1];
        mask_seq_mod_size = mask_dims[2];
        mask_row_stride = (int)mask_dims[3];
        FLASH_ATTN_ASSERT_CHECK(mask_dims[1] == 1 || mask_dims[1] == num_heads);
        FLASH_ATTN_ASSERT_CHECK(mask_dims[2] == 1 || mask_dims[2] == max_seqlen_q_);
    }

    if (attn_bias || attn_mask) {
        // When attn_bias or attn_mask is not nullptr, softmax_scale must be 1.
        FLASH_ATTN_ASSERT_CHECK(softmax_scale == 1.0f);
    }
    
    if(zero_tensors) {
        SetZero(dq, 2, {total_q, num_heads, head_size}, stream);
        SetZero(dk, 2, {total_q, num_heads, head_size}, stream);
        SetZero(dv, 2, {total_q, num_heads, head_size}, stream);
        SetZero(dsoftmax_ptr, 4, {batch_size, num_heads, max_seqlen_q}, stream);  
    }

    FMHA_dgrad_params params;
    set_params_dgrad_with_bias_mask(params,
                                    batch_size,
                                    max_seqlen_q,
                                    max_seqlen_k,
                                    num_heads,
                                    head_size,
                                    const_cast<void*>(q),
                                    const_cast<void*>(k),
                                    const_cast<void*>(v),
                                    const_cast<void*>(out),
                                    dq,
                                    dk,
                                    dv,
                                    const_cast<int32_t*>(cu_seqlens_q),
                                    const_cast<int32_t*>(cu_seqlens_k),
                                    dq_tmp_ptr,  // Always pass workspace: FA2 backward needs it even when loop=false
                                    const_cast<void*>(dout),
                                    const_cast<void*>(softmax_lse_ptr),
                                    dsoftmax_ptr,
                                    p_dropout,
                                    softmax_scale,
                                    is_causal,
                                    is_bf16,
                                    num_splits,
                                    attn_mask ? const_cast<void*>(attn_mask) : nullptr,
                                    attn_bias ? const_cast<void*>(attn_bias) : nullptr,
                                    attn_bias ? dbias_ptr : nullptr,
                                    bias_mod_size,
                                    bias_row_stride,
                                    mask_head_mod_size,
                                    mask_seq_mod_size,
                                    mask_row_stride);
    params.bias_layout = bias_layout;
    // Compact varlen layout: set seq_offsets
    params.bias_seq_offsets = nullptr;
    if (bias_seq_offsets != nullptr) {
        params.bias_layout = 2;
        params.bias_seq_offsets = const_cast<int32_t*>(bias_seq_offsets);
    }
    FLASH_ATTN_ASSERT_CHECK(head_size <= 128 || params.bias_layout == 2 ||
                            params.attn_bias_ptr == nullptr);
    FLASH_ATTN_ASSERT_CHECK(
        head_size != 256 || workspace_ptr != nullptr);
    // SM90 arch dispatch fields
    params.arch = dprops->major;
    params.num_sm = dprops->multiProcessorCount;
    // Total token counts for SM90 varlen kernel
    params.total_q = total_q;
    params.total_k = total_k;

    if(is_dropout) {
        params.philox_args = PhiloxCudaState(seed, offset);
    }
    bool status = run_bwd_with_bias_mask(params, stream, workspace_ptr);
    return status;
    FLASHATTNLIB_END_FUNC 
}

#ifdef __cplusplus
}
#endif
