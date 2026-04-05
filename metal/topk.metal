#include <metal_stdlib>
using namespace metal;

// Top-K via histogram filtering + bitonic sort.
// Metal port of AlpinDale's CUDA histogram-based top-k.
// Reference: https://github.com/AlpinDale/topk_tests/blob/master/topk.cu
// One threadgroup per batch row, 512 threads.

constant constexpr uint NUM_BINS = 512;
constant constexpr uint THRESH_BUF_SIZE = 4096;

inline uint next_pow2(uint v) {
    if (v <= 1) return v;
    v--; v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;
    return v + 1;
}

// FP16 binning: float → 9-bit bin preserving descending sort order.
inline uint16_t extractBinIdx(float x) {
    half h = half(x);
    uint16_t u16 = as_type<uint16_t>(h);
    u16 = (x < 0.0f) ? (~u16 & 0xffff) : (u16 | 0x8000u);
    return uint16_t(511u) - uint16_t(u16 >> 7u);
}

// SIMD inclusive prefix sum
inline int simd_inclusive_scan(int val, uint simd_lane) {
    for (ushort offset = 1; offset < 32; offset <<= 1) {
        int n = simd_shuffle_up(val, offset);
        if (simd_lane >= offset) val += n;
    }
    return val;
}

kernel void topk(
    device const float* input       [[ buffer(0) ]],
    device       float* out_values  [[ buffer(1) ]],
    device         int* out_indices [[ buffer(2) ]],
    constant     uint&  vocab_size  [[ buffer(3) ]],
    constant     uint&  k           [[ buffer(4) ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint bsize     [[ threads_per_threadgroup ]],
    uint bid       [[ threadgroup_position_in_grid ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]])
{
    device const float* row_in  = input      + bid * vocab_size;
    device       float* row_val = out_values + bid * k;
    device         int* row_idx = out_indices + bid * k;

    threadgroup atomic_uint histogram[NUM_BINS];
    threadgroup uint        group_totals[16];
    threadgroup uint        threshold_bin;
    threadgroup uint        above_count;
    threadgroup atomic_uint thresh_counter;
    threadgroup float       thresh_logits[THRESH_BUF_SIZE];
    threadgroup ushort      thresh_indices[THRESH_BUF_SIZE];

    // Phase 1: Build histogram
    atomic_store_explicit(&histogram[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll_count(8)
    for (uint i = tid; i < vocab_size; i += bsize) {
        uint16_t bin = extractBinIdx(row_in[i]);
        atomic_fetch_add_explicit(&histogram[bin], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Exclusive prefix sum (SIMD-based)
    int my_count = int(atomic_load_explicit(&histogram[tid], memory_order_relaxed));
    int inclusive = simd_inclusive_scan(my_count, simd_lane);

    if (simd_lane == 31)
        group_totals[simd_id] = uint(inclusive);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        int t = (simd_lane < 16) ? int(group_totals[simd_lane]) : 0;
        t = simd_inclusive_scan(t, simd_lane);
        int excl = (simd_lane == 0) ? 0 : simd_shuffle_up(t, 1);
        if (simd_lane < 16)
            group_totals[simd_lane] = uint(excl);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int group_offset = int(group_totals[simd_id]);
    int within_excl  = (simd_lane == 0) ? 0 : simd_shuffle_up(inclusive, 1);
    int exclusive_prefix = group_offset + within_excl;

    atomic_store_explicit(&histogram[tid], uint(exclusive_prefix), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Find threshold bin
    uint next_prefix = (tid < NUM_BINS - 1)
        ? atomic_load_explicit(&histogram[tid + 1], memory_order_relaxed)
        : vocab_size;

    if (uint(exclusive_prefix) < k && next_prefix >= k) {
        threshold_bin = tid;
        above_count   = uint(exclusive_prefix);
    }
    if (tid == 0)
        atomic_store_explicit(&thresh_counter, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thresh_bin = threshold_bin;
    uint above_cnt  = above_count;
    uint remaining  = k - above_cnt;

    // Phase 4: Collect elements
    #pragma clang loop unroll_count(8)
    for (uint i = tid; i < vocab_size; i += bsize) {
        float logit = row_in[i];
        uint16_t bin = extractBinIdx(logit);

        if (bin < uint16_t(thresh_bin)) {
            uint pos = atomic_fetch_add_explicit(&histogram[bin], 1u, memory_order_relaxed);
            row_val[pos] = logit;
            row_idx[pos] = int(i);
        } else if (bin == uint16_t(thresh_bin)) {
            uint idx = atomic_fetch_add_explicit(&thresh_counter, 1u, memory_order_relaxed);
            if (idx < THRESH_BUF_SIZE) {
                thresh_logits[idx]  = logit;
                thresh_indices[idx] = ushort(i);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 5: Bitonic sort on threshold buffer (descending)
    uint thresh_count = min(
        atomic_load_explicit(&thresh_counter, memory_order_relaxed),
        THRESH_BUF_SIZE);
    uint sort_n = next_pow2(max(thresh_count, 1u));

    for (uint i = thresh_count + tid; i < sort_n; i += bsize) {
        thresh_logits[i] = -INFINITY;
        thresh_indices[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 2; step <= sort_n; step <<= 1) {
        for (uint substep = step >> 1; substep > 0; substep >>= 1) {
            for (uint j = tid; j < (sort_n >> 1); j += bsize) {
                uint block  = j / substep;
                uint offset = j % substep;
                uint left   = block * 2 * substep + offset;
                uint right  = left + substep;

                float vl = thresh_logits[left];
                float vr = thresh_logits[right];
                bool want_descending = ((left & step) == 0);
                bool should_swap = want_descending ? (vl < vr) : (vl > vr);

                if (should_swap) {
                    thresh_logits[left]  = vr;
                    thresh_logits[right] = vl;
                    ushort ti = thresh_indices[left];
                    thresh_indices[left]  = thresh_indices[right];
                    thresh_indices[right] = ti;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < remaining; i += bsize) {
        row_val[above_cnt + i] = thresh_logits[i];
        row_idx[above_cnt + i] = int(thresh_indices[i]);
    }
}
