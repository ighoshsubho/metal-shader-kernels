#include <metal_stdlib>
using namespace metal;

constant uint HEAD_DIM = 64;

struct sdpa_args {
    uint  seq_len;
    uint  num_queries;
    float scale;
    uint  causal;
};


// sdpa_naive – 3-pass, scalar loads, 1 head per threadgroup
kernel void sdpa_naive(
    device const float* Q       [[ buffer(0) ]],
    device const float* K       [[ buffer(1) ]],
    device const float* V       [[ buffer(2) ]],
    device       float* O       [[ buffer(3) ]],
    constant sdpa_args& args    [[ buffer(4) ]],
    threadgroup  void*  tg_buf  [[ threadgroup(0) ]],
    uint row        [[ threadgroup_position_in_grid ]],
    uint tid_x      [[ thread_index_in_threadgroup ]],
    uint simd_lane  [[ thread_index_in_simdgroup ]],
    uint simd_id    [[ simdgroup_index_in_threadgroup ]],
    uint num_simds  [[ simdgroups_per_threadgroup ]])
{
    const uint seq_len = args.seq_len;
    const float scale  = args.scale;
    const uint causal  = args.causal;

    device const float* q_row = Q + row * HEAD_DIM;

    // lane k → dims [2k, 2k+1], 32 lanes × 2 = 64
    const uint d0 = simd_lane * 2;
    const uint d1 = simd_lane * 2 + 1;
    const float qv0 = q_row[d0];
    const float qv1 = q_row[d1];

    // pass 1: QKᵀ + row max
    float local_max = -INFINITY;
    for (uint kv = simd_id; kv < seq_len; kv += num_simds) {
        if (causal != 0 && kv > row) break;
        device const float* k_row = K + kv * HEAD_DIM;
        float partial = qv0 * k_row[d0] + qv1 * k_row[d1];
        float qk = simd_sum(partial) * scale;
        local_max = max(local_max, qk);
    }

    threadgroup float* tg_f = static_cast<threadgroup float*>(tg_buf);
    if (simd_lane == 0) tg_f[simd_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        float v = (simd_lane < num_simds) ? tg_f[simd_lane] : -INFINITY;
        v = simd_max(v);
        if (simd_lane == 0) tg_f[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = tg_f[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // pass 2: Σ exp(qk − max)
    float local_sum = 0.0f;
    for (uint kv = simd_id; kv < seq_len; kv += num_simds) {
        if (causal != 0 && kv > row) break;
        device const float* k_row = K + kv * HEAD_DIM;
        float partial = qv0 * k_row[d0] + qv1 * k_row[d1];
        float qk = simd_sum(partial) * scale;
        local_sum += exp(qk - row_max);
    }

    if (simd_lane == 0) tg_f[simd_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        float v = (simd_lane < num_simds) ? tg_f[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0) tg_f[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = 1.0f / tg_f[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // pass 3: weighted V accumulation
    float out0 = 0.0f, out1 = 0.0f;
    for (uint kv = simd_id; kv < seq_len; kv += num_simds) {
        if (causal != 0 && kv > row) break;
        device const float* k_row = K + kv * HEAD_DIM;
        float partial = qv0 * k_row[d0] + qv1 * k_row[d1];
        float qk = simd_sum(partial) * scale;
        float weight = exp(qk - row_max) * inv_sum;
        device const float* v_row = V + kv * HEAD_DIM;
        out0 += weight * v_row[d0];
        out1 += weight * v_row[d1];
    }

    // cross-simdgroup output tree reduction
    if (num_simds > 1) {
        threadgroup float2* tg_out = static_cast<threadgroup float2*>(tg_buf);
        float2 out_vec = float2(out0, out1);

        uint num_threads = num_simds * 32;
        do {
            const uint num_smem = (num_threads / 2) & ~31u;
            const uint num_half = num_threads - num_smem;

            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint smem_tid = tid_x - num_half; // uint underflow guards the branch
            if (smem_tid < num_smem)
                tg_out[smem_tid] = out_vec;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid_x < num_smem)
                out_vec += tg_out[tid_x];

            num_threads = num_half;
        } while (num_threads > 32);

        out0 = out_vec.x;
        out1 = out_vec.y;
    }

    if (simd_id == 0) {
        O[row * HEAD_DIM + d0] = out0;
        O[row * HEAD_DIM + d1] = out1;
    }
}


// sdpa_online – online softmax, float2 loads, 1 head per threadgroup
kernel void sdpa_online(
    device const float* Q       [[ buffer(0) ]],
    device const float* K       [[ buffer(1) ]],
    device const float* V       [[ buffer(2) ]],
    device       float* O       [[ buffer(3) ]],
    constant sdpa_args& args    [[ buffer(4) ]],
    threadgroup  void*  tg_buf  [[ threadgroup(0) ]],
    uint row        [[ threadgroup_position_in_grid ]],
    uint tid_x      [[ thread_index_in_threadgroup ]],
    uint simd_lane  [[ thread_index_in_simdgroup ]],
    uint simd_id    [[ simdgroup_index_in_threadgroup ]],
    uint num_simds  [[ simdgroups_per_threadgroup ]])
{
    const uint seq_len = args.seq_len;
    const float scale  = args.scale;
    const uint causal  = args.causal;

    device const float* q_row = Q + row * HEAD_DIM;

    const float2 q = reinterpret_cast<const device float2*>(q_row)[simd_lane];

    float  m   = -INFINITY;
    float  l   = 0.0f;
    float2 out = 0.0f;

    for (uint kv = simd_id; kv < seq_len; kv += num_simds) {
        if (causal != 0 && kv > row) break;

        const float2 kval = reinterpret_cast<const device float2*>(K + kv * HEAD_DIM)[simd_lane];
        float qk = dot(q, kval);
        qk = simd_sum(qk) * scale;

        const float new_m = max(m, qk);
        const float alpha = fast::exp(m - new_m);
        qk = fast::exp(qk - new_m);
        l = fma(l, alpha, qk);
        m = new_m;

        const float2 vval = reinterpret_cast<const device float2*>(V + kv * HEAD_DIM)[simd_lane];
        out = fma(vval, qk, out * alpha);
    }

    // inter-simdgroup reduction
    if (num_simds > 1) {
        threadgroup float* tg_f = static_cast<threadgroup float*>(tg_buf);
        if (simd_lane == 0) {
            tg_f[simd_id]             = m;
            tg_f[num_simds + simd_id] = l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sg_m = m;
        if (simd_lane < num_simds)
            sg_m = tg_f[simd_lane];

        const float global_m = simd_max(sg_m);
        out *= fast::exp(m - global_m);

        if (simd_id == 0) {
            l = 0.0f;
            if (simd_lane < num_simds)
                l = tg_f[num_simds + simd_lane];
            l = simd_sum(l * fast::exp(sg_m - global_m));
        }

        threadgroup float2* tg_out = static_cast<threadgroup float2*>(tg_buf);
        uint num_threads = num_simds * 32;
        do {
            const uint num_smem = (num_threads / 2) & ~31u;
            const uint num_half = num_threads - num_smem;

            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint smem_tid = tid_x - num_half;
            if (smem_tid < num_smem)
                tg_out[smem_tid] = out;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid_x < num_smem)
                out += tg_out[tid_x];

            num_threads = num_half;
        } while (num_threads > 32);
    }

    if (simd_id == 0)
        reinterpret_cast<device float2*>(O + row * HEAD_DIM)[simd_lane] = out / l;
}


// sdpa_online_optimized – gpt-oss gptoss_f32_sdpa_q8_d64 reproduction
// 8 Q heads unrolled per threadgroup, K/V load amortised across all 8
// Q/O: [num_tokens, 8, 64]   K/V: [seq_len, 64]
// grid: (num_tokens, 1, 1)
kernel void sdpa_online_optimized(
    device const float* Q       [[ buffer(0) ]],
    device const float* K       [[ buffer(1) ]],
    device const float* V       [[ buffer(2) ]],
    device       float* O       [[ buffer(3) ]],
    constant sdpa_args& args    [[ buffer(4) ]],
    threadgroup  void*  tg_buf  [[ threadgroup(0) ]],
    uint2 gid           [[ threadgroup_position_in_grid ]],
    uint2 tid           [[ thread_position_in_threadgroup ]],
    uint simdgroup_tid  [[ thread_index_in_simdgroup ]],
    uint simdgroup_idx  [[ simdgroup_index_in_threadgroup ]],
    uint num_simdgroups [[ simdgroups_per_threadgroup ]])
{
    const uint simdgroup_size = 32;
    const uint head_dim = 64;
    const uint qmul = 8;

    const uint qt      = gid.x;
    const uint seq_len = args.seq_len;
    const float scale  = args.scale;
    const uint causal  = args.causal;

    device const float* q = Q + qt * (qmul * head_dim);
    device float* output  = O + qt * (qmul * head_dim);

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float m2 = -INFINITY;
    float m3 = -INFINITY;
    float m4 = -INFINITY;
    float m5 = -INFINITY;
    float m6 = -INFINITY;
    float m7 = -INFINITY;

    float l0 = 0.0f;
    float l1 = 0.0f;
    float l2 = 0.0f;
    float l3 = 0.0f;
    float l4 = 0.0f;
    float l5 = 0.0f;
    float l6 = 0.0f;
    float l7 = 0.0f;

    float2 out0 = 0.0f;
    float2 out1 = 0.0f;
    float2 out2 = 0.0f;
    float2 out3 = 0.0f;
    float2 out4 = 0.0f;
    float2 out5 = 0.0f;
    float2 out6 = 0.0f;
    float2 out7 = 0.0f;

    float2 q0 = reinterpret_cast<const device float2*>(q + 0 * head_dim)[simdgroup_tid];
    float2 q1 = reinterpret_cast<const device float2*>(q + 1 * head_dim)[simdgroup_tid];
    float2 q2 = reinterpret_cast<const device float2*>(q + 2 * head_dim)[simdgroup_tid];
    float2 q3 = reinterpret_cast<const device float2*>(q + 3 * head_dim)[simdgroup_tid];
    float2 q4 = reinterpret_cast<const device float2*>(q + 4 * head_dim)[simdgroup_tid];
    float2 q5 = reinterpret_cast<const device float2*>(q + 5 * head_dim)[simdgroup_tid];
    float2 q6 = reinterpret_cast<const device float2*>(q + 6 * head_dim)[simdgroup_tid];
    float2 q7 = reinterpret_cast<const device float2*>(q + 7 * head_dim)[simdgroup_tid];

    for (uint kv = simdgroup_idx; kv < seq_len; kv += num_simdgroups) {
        if (causal != 0 && kv > qt) break;

        // single K load shared across all 8 Q heads
        const float2 kval = reinterpret_cast<const device float2*>(K + kv * head_dim)[simdgroup_tid];

        float qk0 = metal::dot(q0, kval);
        float qk1 = metal::dot(q1, kval);
        float qk2 = metal::dot(q2, kval);
        float qk3 = metal::dot(q3, kval);
        float qk4 = metal::dot(q4, kval);
        float qk5 = metal::dot(q5, kval);
        float qk6 = metal::dot(q6, kval);
        float qk7 = metal::dot(q7, kval);

        qk0 = metal::simd_sum(qk0) * scale;
        qk1 = metal::simd_sum(qk1) * scale;
        qk2 = metal::simd_sum(qk2) * scale;
        qk3 = metal::simd_sum(qk3) * scale;
        qk4 = metal::simd_sum(qk4) * scale;
        qk5 = metal::simd_sum(qk5) * scale;
        qk6 = metal::simd_sum(qk6) * scale;
        qk7 = metal::simd_sum(qk7) * scale;

        const float new_m0 = metal::max(m0, qk0);
        const float new_m1 = metal::max(m1, qk1);
        const float new_m2 = metal::max(m2, qk2);
        const float new_m3 = metal::max(m3, qk3);
        const float new_m4 = metal::max(m4, qk4);
        const float new_m5 = metal::max(m5, qk5);
        const float new_m6 = metal::max(m6, qk6);
        const float new_m7 = metal::max(m7, qk7);

        const float alpha0 = metal::fast::exp(m0 - new_m0);
        const float alpha1 = metal::fast::exp(m1 - new_m1);
        const float alpha2 = metal::fast::exp(m2 - new_m2);
        const float alpha3 = metal::fast::exp(m3 - new_m3);
        const float alpha4 = metal::fast::exp(m4 - new_m4);
        const float alpha5 = metal::fast::exp(m5 - new_m5);
        const float alpha6 = metal::fast::exp(m6 - new_m6);
        const float alpha7 = metal::fast::exp(m7 - new_m7);

        qk0 = metal::fast::exp(qk0 - new_m0);
        qk1 = metal::fast::exp(qk1 - new_m1);
        qk2 = metal::fast::exp(qk2 - new_m2);
        qk3 = metal::fast::exp(qk3 - new_m3);
        qk4 = metal::fast::exp(qk4 - new_m4);
        qk5 = metal::fast::exp(qk5 - new_m5);
        qk6 = metal::fast::exp(qk6 - new_m6);
        qk7 = metal::fast::exp(qk7 - new_m7);

        l0 = metal::fma(l0, alpha0, qk0);
        l1 = metal::fma(l1, alpha1, qk1);
        l2 = metal::fma(l2, alpha2, qk2);
        l3 = metal::fma(l3, alpha3, qk3);
        l4 = metal::fma(l4, alpha4, qk4);
        l5 = metal::fma(l5, alpha5, qk5);
        l6 = metal::fma(l6, alpha6, qk6);
        l7 = metal::fma(l7, alpha7, qk7);

        m0 = new_m0;
        m1 = new_m1;
        m2 = new_m2;
        m3 = new_m3;
        m4 = new_m4;
        m5 = new_m5;
        m6 = new_m6;
        m7 = new_m7;

        // single V load shared across all 8 Q heads
        const float2 vval = reinterpret_cast<const device float2*>(V + kv * head_dim)[simdgroup_tid];

        out0 = metal::fma(vval, qk0, out0 * alpha0);
        out1 = metal::fma(vval, qk1, out1 * alpha1);
        out2 = metal::fma(vval, qk2, out2 * alpha2);
        out3 = metal::fma(vval, qk3, out3 * alpha3);
        out4 = metal::fma(vval, qk4, out4 * alpha4);
        out5 = metal::fma(vval, qk5, out5 * alpha5);
        out6 = metal::fma(vval, qk6, out6 * alpha6);
        out7 = metal::fma(vval, qk7, out7 * alpha7);
    }

    // inter-simdgroup reduction
    if (num_simdgroups > 1) {
        // spill per-simdgroup m[0..7] and l[0..7] to threadgroup memory
        if (metal::simd_is_first()) {
            static_cast<threadgroup float*>(tg_buf)[ 0 * num_simdgroups + simdgroup_idx] = m0;
            static_cast<threadgroup float*>(tg_buf)[ 1 * num_simdgroups + simdgroup_idx] = m1;
            static_cast<threadgroup float*>(tg_buf)[ 2 * num_simdgroups + simdgroup_idx] = m2;
            static_cast<threadgroup float*>(tg_buf)[ 3 * num_simdgroups + simdgroup_idx] = m3;
            static_cast<threadgroup float*>(tg_buf)[ 4 * num_simdgroups + simdgroup_idx] = m4;
            static_cast<threadgroup float*>(tg_buf)[ 5 * num_simdgroups + simdgroup_idx] = m5;
            static_cast<threadgroup float*>(tg_buf)[ 6 * num_simdgroups + simdgroup_idx] = m6;
            static_cast<threadgroup float*>(tg_buf)[ 7 * num_simdgroups + simdgroup_idx] = m7;

            static_cast<threadgroup float*>(tg_buf)[ 8 * num_simdgroups + simdgroup_idx] = l0;
            static_cast<threadgroup float*>(tg_buf)[ 9 * num_simdgroups + simdgroup_idx] = l1;
            static_cast<threadgroup float*>(tg_buf)[10 * num_simdgroups + simdgroup_idx] = l2;
            static_cast<threadgroup float*>(tg_buf)[11 * num_simdgroups + simdgroup_idx] = l3;
            static_cast<threadgroup float*>(tg_buf)[12 * num_simdgroups + simdgroup_idx] = l4;
            static_cast<threadgroup float*>(tg_buf)[13 * num_simdgroups + simdgroup_idx] = l5;
            static_cast<threadgroup float*>(tg_buf)[14 * num_simdgroups + simdgroup_idx] = l6;
            static_cast<threadgroup float*>(tg_buf)[15 * num_simdgroups + simdgroup_idx] = l7;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // each lane reads simdgroup[lane]'s m, then simd_max gives global max
        float simdgroup_m0 = m0;
        float simdgroup_m1 = m1;
        float simdgroup_m2 = m2;
        float simdgroup_m3 = m3;
        float simdgroup_m4 = m4;
        float simdgroup_m5 = m5;
        float simdgroup_m6 = m6;
        float simdgroup_m7 = m7;
        if (simdgroup_tid < num_simdgroups) {
            simdgroup_m0 = static_cast<const threadgroup float*>(tg_buf)[ 0 * num_simdgroups + simdgroup_tid];
            simdgroup_m1 = static_cast<const threadgroup float*>(tg_buf)[ 1 * num_simdgroups + simdgroup_tid];
            simdgroup_m2 = static_cast<const threadgroup float*>(tg_buf)[ 2 * num_simdgroups + simdgroup_tid];
            simdgroup_m3 = static_cast<const threadgroup float*>(tg_buf)[ 3 * num_simdgroups + simdgroup_tid];
            simdgroup_m4 = static_cast<const threadgroup float*>(tg_buf)[ 4 * num_simdgroups + simdgroup_tid];
            simdgroup_m5 = static_cast<const threadgroup float*>(tg_buf)[ 5 * num_simdgroups + simdgroup_tid];
            simdgroup_m6 = static_cast<const threadgroup float*>(tg_buf)[ 6 * num_simdgroups + simdgroup_tid];
            simdgroup_m7 = static_cast<const threadgroup float*>(tg_buf)[ 7 * num_simdgroups + simdgroup_tid];
        }

        const float threadgroup_m0 = metal::simd_max(simdgroup_m0);
        const float threadgroup_m1 = metal::simd_max(simdgroup_m1);
        const float threadgroup_m2 = metal::simd_max(simdgroup_m2);
        const float threadgroup_m3 = metal::simd_max(simdgroup_m3);
        const float threadgroup_m4 = metal::simd_max(simdgroup_m4);
        const float threadgroup_m5 = metal::simd_max(simdgroup_m5);
        const float threadgroup_m6 = metal::simd_max(simdgroup_m6);
        const float threadgroup_m7 = metal::simd_max(simdgroup_m7);

        // rescale outputs into global-max frame
        out0 *= metal::fast::exp(m0 - threadgroup_m0);
        out1 *= metal::fast::exp(m1 - threadgroup_m1);
        out2 *= metal::fast::exp(m2 - threadgroup_m2);
        out3 *= metal::fast::exp(m3 - threadgroup_m3);
        out4 *= metal::fast::exp(m4 - threadgroup_m4);
        out5 *= metal::fast::exp(m5 - threadgroup_m5);
        out6 *= metal::fast::exp(m6 - threadgroup_m6);
        out7 *= metal::fast::exp(m7 - threadgroup_m7);

        // simdgroup 0 reduces l with per-simdgroup exp rescaling
        if (simdgroup_idx == 0) {
            l0 = 0.0f;
            l1 = 0.0f;
            l2 = 0.0f;
            l3 = 0.0f;
            l4 = 0.0f;
            l5 = 0.0f;
            l6 = 0.0f;
            l7 = 0.0f;
            if (simdgroup_tid < num_simdgroups) {
                l0 = static_cast<const threadgroup float*>(tg_buf)[ 8 * num_simdgroups + simdgroup_tid];
                l1 = static_cast<const threadgroup float*>(tg_buf)[ 9 * num_simdgroups + simdgroup_tid];
                l2 = static_cast<const threadgroup float*>(tg_buf)[10 * num_simdgroups + simdgroup_tid];
                l3 = static_cast<const threadgroup float*>(tg_buf)[11 * num_simdgroups + simdgroup_tid];
                l4 = static_cast<const threadgroup float*>(tg_buf)[12 * num_simdgroups + simdgroup_tid];
                l5 = static_cast<const threadgroup float*>(tg_buf)[13 * num_simdgroups + simdgroup_tid];
                l6 = static_cast<const threadgroup float*>(tg_buf)[14 * num_simdgroups + simdgroup_tid];
                l7 = static_cast<const threadgroup float*>(tg_buf)[15 * num_simdgroups + simdgroup_tid];
            }

            l0 = metal::simd_sum(l0 * metal::fast::exp(simdgroup_m0 - threadgroup_m0));
            l1 = metal::simd_sum(l1 * metal::fast::exp(simdgroup_m1 - threadgroup_m1));
            l2 = metal::simd_sum(l2 * metal::fast::exp(simdgroup_m2 - threadgroup_m2));
            l3 = metal::simd_sum(l3 * metal::fast::exp(simdgroup_m3 - threadgroup_m3));
            l4 = metal::simd_sum(l4 * metal::fast::exp(simdgroup_m4 - threadgroup_m4));
            l5 = metal::simd_sum(l5 * metal::fast::exp(simdgroup_m5 - threadgroup_m5));
            l6 = metal::simd_sum(l6 * metal::fast::exp(simdgroup_m6 - threadgroup_m6));
            l7 = metal::simd_sum(l7 * metal::fast::exp(simdgroup_m7 - threadgroup_m7));
        }

        // output tree reduction: 8 × float2 per thread, halve each round
        uint num_threads = num_simdgroups * simdgroup_size;
        do {
            const uint num_smem_threads = (num_threads / 2) & -simdgroup_size;
            const uint num_half_threads = num_threads - num_smem_threads;

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const uint smem_tid = tid.x - num_half_threads;
            if (smem_tid < num_smem_threads) {
                static_cast<threadgroup float2*>(tg_buf)[num_smem_threads * 0 + smem_tid] = out0;
                static_cast<threadgroup float2*>(tg_buf)[num_smem_threads * 1 + smem_tid] = out1;
                static_cast<threadgroup float2*>(tg_buf)[num_smem_threads * 2 + smem_tid] = out2;
                static_cast<threadgroup float2*>(tg_buf)[num_smem_threads * 3 + smem_tid] = out3;
                static_cast<threadgroup float2*>(tg_buf)[num_smem_threads * 4 + smem_tid] = out4;
                static_cast<threadgroup float2*>(tg_buf)[num_smem_threads * 5 + smem_tid] = out5;
                static_cast<threadgroup float2*>(tg_buf)[num_smem_threads * 6 + smem_tid] = out6;
                static_cast<threadgroup float2*>(tg_buf)[num_smem_threads * 7 + smem_tid] = out7;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid.x < num_smem_threads) {
                out0 += static_cast<const threadgroup float2*>(tg_buf)[num_smem_threads * 0 + tid.x];
                out1 += static_cast<const threadgroup float2*>(tg_buf)[num_smem_threads * 1 + tid.x];
                out2 += static_cast<const threadgroup float2*>(tg_buf)[num_smem_threads * 2 + tid.x];
                out3 += static_cast<const threadgroup float2*>(tg_buf)[num_smem_threads * 3 + tid.x];
                out4 += static_cast<const threadgroup float2*>(tg_buf)[num_smem_threads * 4 + tid.x];
                out5 += static_cast<const threadgroup float2*>(tg_buf)[num_smem_threads * 5 + tid.x];
                out6 += static_cast<const threadgroup float2*>(tg_buf)[num_smem_threads * 6 + tid.x];
                out7 += static_cast<const threadgroup float2*>(tg_buf)[num_smem_threads * 7 + tid.x];
            }

            num_threads = num_half_threads;
        } while (num_threads > simdgroup_size);
    }

    if (simdgroup_idx == 0) {
        reinterpret_cast<device float2*>(output + 0 * head_dim)[simdgroup_tid] = out0 / l0;
        reinterpret_cast<device float2*>(output + 1 * head_dim)[simdgroup_tid] = out1 / l1;
        reinterpret_cast<device float2*>(output + 2 * head_dim)[simdgroup_tid] = out2 / l2;
        reinterpret_cast<device float2*>(output + 3 * head_dim)[simdgroup_tid] = out3 / l3;
        reinterpret_cast<device float2*>(output + 4 * head_dim)[simdgroup_tid] = out4 / l4;
        reinterpret_cast<device float2*>(output + 5 * head_dim)[simdgroup_tid] = out5 / l5;
        reinterpret_cast<device float2*>(output + 6 * head_dim)[simdgroup_tid] = out6 / l6;
        reinterpret_cast<device float2*>(output + 7 * head_dim)[simdgroup_tid] = out7 / l7;
    }
}
