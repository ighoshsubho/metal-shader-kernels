#include <metal_stdlib>
using namespace metal;

// SIMD group reduce: 32 → 1 via butterfly shuffle
inline float simd_reduce_add(float val) {
    for (ushort offset = 16; offset > 0; offset >>= 1)
        val += simd_shuffle_down(val, offset);
    return val;
}

// Parallel reduction: two rounds of SIMD shuffles with a threadgroup memory hop.
// Dispatch with N / (2 * bsize) threadgroups.
kernel void reduce_sum(
    device const float* input  [[ buffer(0) ]],
    device       float* output [[ buffer(1) ]],
    threadgroup  float* sdata  [[ threadgroup(0) ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint gid       [[ thread_position_in_grid ]],
    uint bsize     [[ threads_per_threadgroup ]],
    uint bid       [[ threadgroup_position_in_grid ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]])
{
    uint i = bid * (bsize * 2) + tid;
    float val = input[i] + input[i + bsize];

    val = simd_reduce_add(val);

    if (simd_lane == 0)
        sdata[simd_id] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        uint num_simd_groups = bsize / 32;
        val = (simd_lane < num_simd_groups) ? sdata[simd_lane] : 0.0f;
        val = simd_reduce_add(val);
        if (simd_lane == 0)
            output[bid] = val;
    }
}
