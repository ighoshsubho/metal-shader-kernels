// Qwen3-0.6B Metal Megakernel — persistent single-dispatch decode
// Port of qwen_megakernel/csrc/kernel.cu for Apple M4

#include <metal_stdlib>
#include <metal_compute>
#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_math>

using namespace metal;

#include "qwen_megakernel_types.h"

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(fast)

constant constexpr uint H     = QWEN_HIDDEN;
constant constexpr uint INTER = QWEN_INTERMEDIATE;
constant constexpr uint QH    = QWEN_NUM_Q_HEADS;
constant constexpr uint KVH   = QWEN_NUM_KV_HEADS;
constant constexpr uint HD    = QWEN_HEAD_DIM;
constant constexpr uint QSZ   = QWEN_Q_SIZE;
constant constexpr uint KVSZ  = QWEN_KV_SIZE;
constant constexpr uint QKVR  = QWEN_QKV_ROWS;
constant constexpr uint GQA   = QWEN_GQA_RATIO;
constant constexpr uint TG_SZ = QWEN_THREADS_PER_TG;
constant constexpr uint SW    = 32;

// Grid-wide barrier: seq_cst fence + relaxed atomics
// All TGs must be co-resident (launch <= GPU cores)
inline void grid_sync(
    device atomic_uint* ctr, device atomic_uint* gen,
    threadgroup uint& local_gen, uint ntg, uint tid
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint my = local_gen;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
        uint arr = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        if (arr == ntg - 1) {
            atomic_store_explicit(ctr, 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
            atomic_fetch_add_explicit(gen, 1u, memory_order_relaxed);
        } else {
            while (atomic_load_explicit(gen, memory_order_relaxed) <= my) {}
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
        }
        local_gen = my + 1;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

// bf16 matvec — one simdgroup = one output row, input from TG memory
inline float bf16_dot_tg(
    const device bfloat* wt, const threadgroup float4* in4,
    uint in_dim, uint sg_tid
) {
    const uint nv = in_dim / 4;
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(wt);
    float4 acc = 0.0f;
    for (uint i = sg_tid; i < nv; i += SW)
        acc = fma(static_cast<float4>(w4[i]), in4[i], acc);
    float s = (acc.x + acc.y) + (acc.z + acc.w);
    return simd_sum(s);
}

// RMSNorm (f32 input) — redundant across all TGs
inline void rmsnorm_f32(
    const device float* input, const device bfloat* weight,
    threadgroup float4* out4, threadgroup float* scratch,
    float eps, uint tid, uint sg_idx, uint sg_tid, uint sg_cnt
) {
    const uint nv = H / 4;
    float4 sq4 = 0.0f;
    for (uint i = tid; i < nv; i += TG_SZ) {
        float4 v = reinterpret_cast<const device float4*>(input)[i];
        out4[i] = v;
        sq4 = fma(v, v, sq4);
    }
    float sq = (sq4.x + sq4.y) + (sq4.z + sq4.w);
    sq = simd_sum(sq);
    if (simd_is_first()) scratch[sg_idx] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_idx == 0) {
        float v = (sg_tid < sg_cnt) ? scratch[sg_tid] : 0.0f;
        v = simd_sum(v);
        if (simd_is_first()) scratch[0] = precise::rsqrt(v / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = scratch[0];
    for (uint i = tid; i < nv; i += TG_SZ) {
        float4 v = out4[i] * rstd;
        float4 w = static_cast<float4>(reinterpret_cast<const device bfloat4*>(weight)[i]);
        out4[i] = v * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// RMSNorm (bf16 input) — for embedding on first layer
inline void rmsnorm_bf16(
    const device bfloat* input, const device bfloat* weight,
    threadgroup float4* out4, threadgroup float* scratch,
    float eps, uint tid, uint sg_idx, uint sg_tid, uint sg_cnt
) {
    const uint nv = H / 4;
    float4 sq4 = 0.0f;
    for (uint i = tid; i < nv; i += TG_SZ) {
        float4 v = static_cast<float4>(reinterpret_cast<const device bfloat4*>(input)[i]);
        out4[i] = v;
        sq4 = fma(v, v, sq4);
    }
    float sq = (sq4.x + sq4.y) + (sq4.z + sq4.w);
    sq = simd_sum(sq);
    if (simd_is_first()) scratch[sg_idx] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_idx == 0) {
        float v = (sg_tid < sg_cnt) ? scratch[sg_tid] : 0.0f;
        v = simd_sum(v);
        if (simd_is_first()) scratch[0] = precise::rsqrt(v / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = scratch[0];
    for (uint i = tid; i < nv; i += TG_SZ) {
        float4 v = out4[i] * rstd;
        float4 w = static_cast<float4>(reinterpret_cast<const device bfloat4*>(weight)[i]);
        out4[i] = v * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Per-head RMSNorm + RoPE (one simdgroup, 128 elements, in-place)
// Thread k owns elements k, k+32, k+64, k+96.
// RoPE partner lives in same thread's local array — no shuffle needed.
inline void head_norm_rope(
    device float* head, const device bfloat* nw,
    const device bfloat* cos_pos, const device bfloat* sin_pos,
    float eps, uint sg_tid
) {
    float el[4];
    for (uint j = 0; j < 4; j++)
        el[j] = head[sg_tid + j * SW];

    float sq = 0.0f;
    for (uint j = 0; j < 4; j++) sq += el[j] * el[j];
    sq = simd_sum(sq);
    float sc = precise::rsqrt(sq / float(HD) + eps);
    for (uint j = 0; j < 4; j++)
        el[j] *= sc * static_cast<float>(nw[sg_tid + j * SW]);

    // RoPE — partner is local, no shuffle
    float out[4];
    for (uint j = 0; j < 4; j++) {
        uint i  = sg_tid + j * SW;
        uint pi = (i < HD / 2) ? (i + HD / 2) : (i - HD / 2);
        uint pj = (pi - sg_tid) / SW;
        float pv = el[pj];
        float cv = static_cast<float>(cos_pos[i]);
        float sv = static_cast<float>(sin_pos[i]);
        out[j] = (i < HD / 2) ? fma(el[j], cv, -pv * sv)
                               : fma(pv, sv, el[j] * cv);
    }
    for (uint j = 0; j < 4; j++)
        head[sg_tid + j * SW] = out[j];
}

// ── Main kernel ──

[[max_total_threads_per_threadgroup(QWEN_THREADS_PER_TG)]]
kernel void qwen_decode_megakernel(
    const device bfloat*       W        [[ buffer(0)  ]],
    const device bfloat*       cos_tbl  [[ buffer(1)  ]],
    const device bfloat*       sin_tbl  [[ buffer(2)  ]],
    device bfloat*             k_cache  [[ buffer(3)  ]],
    device bfloat*             v_cache  [[ buffer(4)  ]],
    device bfloat*             g_hidden [[ buffer(5)  ]],
    device float*              g_act    [[ buffer(6)  ]],
    device float*              g_res    [[ buffer(7)  ]],
    device float*              g_q      [[ buffer(8)  ]],
    device float*              g_k      [[ buffer(9)  ]],
    device float*              g_v      [[ buffer(10) ]],
    device float*              g_attn   [[ buffer(11) ]],
    device float*              g_mlp    [[ buffer(12) ]],
    device float*              g_norm   [[ buffer(13) ]],
    device atomic_uint*        bar_ctr  [[ buffer(14) ]],
    device atomic_uint*        bar_gen  [[ buffer(15) ]],
    constant QwenLayerTable*   ltab     [[ buffer(16) ]],
    constant QwenParams&       P        [[ buffer(17) ]],
    uint tg_id  [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg_tid [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint sg_cnt [[simdgroups_per_threadgroup]]
) {
    // TG memory: aliased across phases (norm 4KB / attn workspace / mlp 12KB)
    threadgroup float  s_buf[INTER];
    threadgroup float  s_scratch[32];
    threadgroup float4* s_norm4 = reinterpret_cast<threadgroup float4*>(s_buf);

    threadgroup uint tg_gen;
    if (tid == 0) tg_gen = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ntg = P.num_tgs;
    const device bfloat* cos_pos = cos_tbl + P.position * HD;
    const device bfloat* sin_pos = sin_tbl + P.position * HD;

    for (uint L = 0; L < P.num_layers; L++) {
        constant QwenLayerTable& lt = ltab[L];

        // ── Phase 1: RMSNorm + QKV ──

        if (L == 0) {
            const device bfloat* emb = W + P.embed_offset + P.input_token_id * H;
            rmsnorm_bf16(emb, W + lt.input_norm, s_norm4, s_scratch,
                         P.rms_eps, tid, sg_idx, sg_tid, sg_cnt);
            if (tg_id == 0)
                for (uint i = tid; i < H; i += TG_SZ)
                    g_res[i] = static_cast<float>(emb[i]);
        } else {
            rmsnorm_f32(g_act, W + lt.input_norm, s_norm4, s_scratch,
                        P.rms_eps, tid, sg_idx, sg_tid, sg_cnt);
            if (tg_id == 0)
                for (uint i = tid; i < H; i += TG_SZ)
                    g_res[i] = g_act[i];
        }

        {
            uint rpt = (QKVR + ntg - 1) / ntg;
            uint rs  = tg_id * rpt, re = min(rs + rpt, QKVR);
            for (uint r = rs + sg_idx; r < re; r += sg_cnt) {
                const device bfloat* wt;
                device float* dst;
                if (r < QSZ)           { wt = W + lt.q_proj + r * H;             dst = g_q + r; }
                else if (r < QSZ+KVSZ) { wt = W + lt.k_proj + (r-QSZ) * H;      dst = g_k + (r-QSZ); }
                else                   { wt = W + lt.v_proj + (r-QSZ-KVSZ) * H;  dst = g_v + (r-QSZ-KVSZ); }
                float val = bf16_dot_tg(wt, s_norm4, H, sg_tid);
                if (simd_is_first()) *dst = val;
            }
        }
        grid_sync(bar_ctr, bar_gen, tg_gen, ntg, tid);

        // ── Phase 2: QK-norm + RoPE + KV cache + SDPA ──

        if (tg_id == 0) {
            for (uint h = sg_idx; h < KVH; h += sg_cnt) {
                head_norm_rope(g_k + h*HD, W + lt.k_norm, cos_pos, sin_pos, P.rms_eps, sg_tid);
                device bfloat* kc = k_cache + L*P.kv_layer_stride + h*P.kv_head_stride + P.position*HD;
                device bfloat* vc = v_cache + L*P.kv_layer_stride + h*P.kv_head_stride + P.position*HD;
                for (uint j = 0; j < 4; j++) {
                    uint idx = sg_tid + j*SW;
                    kc[idx] = static_cast<bfloat>(g_k[h*HD + idx]);
                    vc[idx] = static_cast<bfloat>(g_v[h*HD + idx]);
                }
            }
        }
        {
            uint qpt = QH/ntg, qex = QH%ntg;
            uint qs = tg_id*qpt + min(tg_id, qex);
            uint qe = qs + qpt + (tg_id < qex ? 1u : 0u);
            for (uint qh = qs + sg_idx; qh < qe; qh += sg_cnt)
                head_norm_rope(g_q + qh*HD, W + lt.q_norm, cos_pos, sin_pos, P.rms_eps, sg_tid);
        }
        grid_sync(bar_ctr, bar_gen, tg_gen, ntg, tid);

        // SDPA — online softmax
        {
            threadgroup float* s_max = s_buf;
            threadgroup float* s_lse = s_buf + sg_cnt;
            threadgroup float* s_acc = s_buf + 2*sg_cnt;

            uint qpt = QH/ntg, qex = QH%ntg;
            uint qs = tg_id*qpt + min(tg_id, qex);
            uint qe = qs + qpt + (tg_id < qex ? 1u : 0u);
            uint clen = P.cache_len;
            float ascl = P.attn_scale;

            for (uint qh = qs; qh < qe; qh++) {
                uint kvh = qh / GQA;
                float ql[4];
                for (uint j = 0; j < 4; j++)
                    ql[j] = g_q[qh*HD + sg_tid + j*SW];

                const device bfloat* kb = k_cache + L*P.kv_layer_stride + kvh*P.kv_head_stride;
                const device bfloat* vb = v_cache + L*P.kv_layer_stride + kvh*P.kv_head_stride;

                float ms = -INFINITY, ls = 0.0f, oa[4] = {0,0,0,0};

                for (uint pos = sg_idx; pos < clen; pos += sg_cnt) {
                    float qk = 0.0f;
                    for (uint j = 0; j < 4; j++)
                        qk += ql[j] * static_cast<float>(kb[pos*HD + sg_tid + j*SW]);
                    float score = simd_sum(qk) * ascl;
                    float om = ms;
                    ms = max(ms, score);
                    float ed = fast::exp(om - ms), ne = fast::exp(score - ms);
                    ls = fma(ls, ed, ne);
                    for (uint j = 0; j < 4; j++)
                        oa[j] = fma(oa[j], ed, ne * static_cast<float>(vb[pos*HD + sg_tid + j*SW]));
                }

                if (simd_is_first()) { s_max[sg_idx] = ms; s_lse[sg_idx] = ls; }
                for (uint j = 0; j < 4; j++)
                    s_acc[sg_idx*HD + sg_tid + j*SW] = oa[j];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg_idx == 0) {
                    float gm = -INFINITY;
                    for (uint w = 0; w < sg_cnt; w++) gm = max(gm, s_max[w]);
                    float tl = 0.0f;
                    float fo[4] = {0,0,0,0};
                    for (uint w = 0; w < sg_cnt; w++) {
                        float rs = fast::exp(s_max[w] - gm);
                        tl = fma(s_lse[w], rs, tl);
                        for (uint j = 0; j < 4; j++)
                            fo[j] = fma(s_acc[w*HD + sg_tid + j*SW], rs, fo[j]);
                    }
                    float inv = 1.0f / tl;
                    for (uint j = 0; j < 4; j++)
                        g_attn[qh*HD + sg_tid + j*SW] = fo[j] * inv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        grid_sync(bar_ctr, bar_gen, tg_gen, ntg, tid);

        // ── Phase 3: O-proj + residual ──

        {
            threadgroup float4* s_attn4 = reinterpret_cast<threadgroup float4*>(s_buf);
            for (uint i = tid; i < QSZ/4; i += TG_SZ)
                s_attn4[i] = reinterpret_cast<const device float4*>(g_attn)[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint rpt = (H + ntg - 1) / ntg;
            uint rs = tg_id*rpt, re = min(rs + rpt, H);
            for (uint r = rs + sg_idx; r < re; r += sg_cnt) {
                float val = bf16_dot_tg(W + lt.o_proj + r*QSZ, s_attn4, QSZ, sg_tid);
                if (simd_is_first()) g_act[r] = val + g_res[r];
            }
        }
        grid_sync(bar_ctr, bar_gen, tg_gen, ntg, tid);

        // ── Phase 4: post-norm + MLP ──

        rmsnorm_f32(g_act, W + lt.post_norm, s_norm4, s_scratch,
                    P.rms_eps, tid, sg_idx, sg_tid, sg_cnt);
        if (tg_id == 0)
            for (uint i = tid; i < H; i += TG_SZ)
                g_res[i] = g_act[i];

        // gate + up fused + SiLU
        {
            uint rpt = (INTER + ntg - 1) / ntg;
            uint rs = tg_id*rpt, re = min(rs + rpt, INTER);
            for (uint r = rs + sg_idx; r < re; r += sg_cnt) {
                float gv = bf16_dot_tg(W + lt.gate_proj + r*H, s_norm4, H, sg_tid);
                float uv = bf16_dot_tg(W + lt.up_proj   + r*H, s_norm4, H, sg_tid);
                if (simd_is_first()) {
                    float sig = 1.0f / (1.0f + fast::exp(-gv));
                    g_mlp[r] = (gv * sig) * uv;
                }
            }
        }
        grid_sync(bar_ctr, bar_gen, tg_gen, ntg, tid);

        // down-proj from TG memory + residual
        {
            threadgroup float4* s_mlp4 = reinterpret_cast<threadgroup float4*>(s_buf);
            for (uint i = tid; i < INTER/4; i += TG_SZ)
                s_mlp4[i] = reinterpret_cast<const device float4*>(g_mlp)[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint rpt = (H + ntg - 1) / ntg;
            uint rs = tg_id*rpt, re = min(rs + rpt, H);
            for (uint r = rs + sg_idx; r < re; r += sg_cnt) {
                float val = bf16_dot_tg(W + lt.down_proj + r*INTER, s_mlp4, INTER, sg_tid);
                if (simd_is_first()) g_act[r] = val + g_res[r];
            }
        }
        grid_sync(bar_ctr, bar_gen, tg_gen, ntg, tid);
    }

    // Final RMSNorm — TG 0 only
    if (tg_id == 0) {
        rmsnorm_f32(g_act, W + P.final_norm_offset, s_norm4, s_scratch,
                    P.rms_eps, tid, sg_idx, sg_tid, sg_cnt);
        for (uint i = tid; i < H/4; i += TG_SZ)
            reinterpret_cast<device float4*>(g_norm)[i] = s_norm4[i];
    }
}
