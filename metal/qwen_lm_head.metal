// Qwen3-0.6B LM Head — bf16 unembedding + fused argmax
// Launch: ceil(vocab / rows_per_tg) threadgroups x 256 threads

#include <metal_stdlib>
#include <metal_compute>
#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_math>

using namespace metal;

#include "qwen_megakernel_types.h"

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(fast)

constant constexpr uint H  = QWEN_HIDDEN;
constant constexpr uint SW = 32;

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen_lm_head(
    const device bfloat*       W       [[ buffer(0) ]],
    const device float*        g_norm  [[ buffer(1) ]],
    device float*              logits  [[ buffer(2) ]],
    device atomic_ulong*       argmax  [[ buffer(3) ]],
    constant QwenLMHeadParams& P       [[ buffer(4) ]],
    uint tg_id  [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg_tid [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint sg_cnt [[simdgroups_per_threadgroup]]
) {
    threadgroup float s_hidden[H];
    for (uint i = tid; i < H; i += 256)
        s_hidden[i] = g_norm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup float4* in4 = reinterpret_cast<const threadgroup float4*>(s_hidden);
    const device bfloat* wt_base = W + P.weight_offset;
    uint row_start = tg_id * P.rows_per_tg;
    uint row_end   = min(row_start + P.rows_per_tg, P.vocab_size);

    float  local_max = -INFINITY;
    uint   local_idx = 0;

    for (uint r = row_start + sg_idx; r < row_end; r += sg_cnt) {
        const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(wt_base + r * H);
        float4 acc = 0.0f;
        for (uint i = sg_tid; i < H/4; i += SW)
            acc = fma(static_cast<float4>(w4[i]), in4[i], acc);
        float logit = simd_sum((acc.x+acc.y) + (acc.z+acc.w));
        if (simd_is_first()) {
            logits[r] = logit;
            if (logit > local_max) { local_max = logit; local_idx = r; }
        }
    }

    local_max = simd_shuffle(local_max, 0u);
    local_idx = simd_shuffle(local_idx, 0u);

    threadgroup float tg_max[8];
    threadgroup uint  tg_idx[8];
    if (simd_is_first()) { tg_max[sg_idx] = local_max; tg_idx[sg_idx] = local_idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0) {
        float bv = (sg_tid < sg_cnt) ? tg_max[sg_tid] : -INFINITY;
        uint  bi = (sg_tid < sg_cnt) ? tg_idx[sg_tid] : 0;
        for (uint off = SW/2; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint  oi = simd_shuffle_down(bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (simd_is_first()) {
            uint vb = as_type<uint>(bv);
            if (static_cast<int>(vb) >= 0) vb ^= 0x7FFFFFFFu;
            atomic_min_explicit(argmax, (ulong(vb) << 32) | ulong(bi), memory_order_relaxed);
        }
    }
}

// Extract token from packed argmax (host inits to 0xFFFFFFFFFFFFFFFF)
kernel void qwen_extract_token(
    const device ulong* argmax_raw  [[ buffer(0) ]],
    device int*         output_token [[ buffer(1) ]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid == 0)
        *output_token = static_cast<int>(*argmax_raw & 0xFFFFFFFFul);
}
