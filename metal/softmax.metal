#include <metal_stdlib>
using namespace metal;

inline float simd_reduce_max(float val) {
    for (ushort offset = 16; offset > 0; offset >>= 1)
        val = max(val, simd_shuffle_down(val, offset));
    return val;
}

inline float simd_reduce_add(float val) {
    for (ushort offset = 16; offset > 0; offset >>= 1)
        val += simd_shuffle_down(val, offset);
    return val;
}

// Online softmax combine: merges two partial (max, sum) accumulators.
// Reference: Milakov & Gimelshein, "Online normalizer calculation for softmax" (2018)
inline void combine(thread float& m_a, thread float& s_a,
                    float          m_b, float          s_b) {
    if (m_a >= m_b) {
        s_a = s_a + s_b * exp(m_b - m_a);
    } else {
        s_a = s_a * exp(m_a - m_b) + s_b;
        m_a = m_b;
    }
}

inline void simd_reduce_online(thread float& m, thread float& s) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float m2 = simd_shuffle_down(m, offset);
        float s2 = simd_shuffle_down(s, offset);
        combine(m, s, m2, s2);
    }
}

// 3-pass softmax: max → sum → normalize. Traffic: 3 reads + 1 write.
kernel void softmax_naive(
    device const float* input   [[ buffer(0) ]],
    device       float* output  [[ buffer(1) ]],
    constant     uint&  cols    [[ buffer(2) ]],
    threadgroup  float* sdata   [[ threadgroup(0) ]],
    uint row        [[ threadgroup_position_in_grid ]],
    uint tid        [[ thread_index_in_threadgroup ]],
    uint tpg        [[ threads_per_threadgroup ]],
    uint simd_lane  [[ thread_index_in_simdgroup ]],
    uint simd_id    [[ simdgroup_index_in_threadgroup ]])
{
    uint num_simds = tpg / 32u;
    uint base      = row * cols;

    // Pass 1: row max
    float local_max = -INFINITY;
    for (uint i = tid; i < cols; i += tpg)
        local_max = max(local_max, input[base + i]);

    local_max = simd_reduce_max(local_max);
    if (simd_lane == 0) sdata[simd_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (simd_lane < num_simds) ? sdata[simd_lane] : -INFINITY;
        v = simd_reduce_max(v);
        if (simd_lane == 0) sdata[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = sdata[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: sum exp(x - max)
    float local_sum = 0.0f;
    for (uint i = tid; i < cols; i += tpg)
        local_sum += exp(input[base + i] - row_max);

    local_sum = simd_reduce_add(local_sum);
    if (simd_lane == 0) sdata[simd_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (simd_lane < num_simds) ? sdata[simd_lane] : 0.0f;
        v = simd_reduce_add(v);
        if (simd_lane == 0) sdata[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_sum = sdata[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: normalize
    for (uint i = tid; i < cols; i += tpg)
        output[base + i] = exp(input[base + i] - row_max) / row_sum;
}

// 2-pass online softmax: fused max+sum → normalize. Traffic: 2 reads + 1 write.
kernel void softmax_online(
    device const float* input   [[ buffer(0) ]],
    device       float* output  [[ buffer(1) ]],
    constant     uint&  cols    [[ buffer(2) ]],
    threadgroup  float* sdata   [[ threadgroup(0) ]],
    uint row        [[ threadgroup_position_in_grid ]],
    uint tid        [[ thread_index_in_threadgroup ]],
    uint tpg        [[ threads_per_threadgroup ]],
    uint simd_lane  [[ thread_index_in_simdgroup ]],
    uint simd_id    [[ simdgroup_index_in_threadgroup ]])
{
    uint num_simds = tpg / 32u;
    uint base      = row * cols;

    float m = -INFINITY, s = 0.0f;
    for (uint i = tid; i < cols; i += tpg)
        combine(m, s, input[base + i], 1.0f);

    simd_reduce_online(m, s);

    if (simd_lane == 0) {
        sdata[simd_id]             = m;
        sdata[num_simds + simd_id] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float vm = (simd_lane < num_simds) ? sdata[simd_lane]             : -INFINITY;
        float vs = (simd_lane < num_simds) ? sdata[num_simds + simd_lane] : 0.0f;
        simd_reduce_online(vm, vs);
        if (simd_lane == 0) { sdata[0] = vm; sdata[1] = vs; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max = sdata[0];
    float row_sum = sdata[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < cols; i += tpg)
        output[base + i] = exp(input[base + i] - row_max) / row_sum;
}
