#include <metal_stdlib>
using namespace metal;

kernel void vector_add(
    device const float* A [[ buffer(0) ]],
    device const float* B [[ buffer(1) ]],
    device       float* C [[ buffer(2) ]],
    uint tid [[ thread_position_in_grid ]])
{
    C[tid] = A[tid] + B[tid];
}

// float4: each thread handles 4 floats via 128-bit load/store
kernel void vector_add_f4(
    device const float4* A [[ buffer(0) ]],
    device const float4* B [[ buffer(1) ]],
    device       float4* C [[ buffer(2) ]],
    uint tid [[ thread_position_in_grid ]])
{
    C[tid] = A[tid] + B[tid];
}

// half4: 2x elements per 128-bit transaction
kernel void vector_add_h4(
    device const half4* A [[ buffer(0) ]],
    device const half4* B [[ buffer(1) ]],
    device       half4* C [[ buffer(2) ]],
    uint tid [[ thread_position_in_grid ]])
{
    C[tid] = A[tid] + B[tid];
}
