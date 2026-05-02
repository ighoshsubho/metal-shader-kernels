#pragma once

#if !defined(__METAL_VERSION__)
#include <stdint.h>
#endif

// Qwen3-0.6B architecture
#define QWEN_HIDDEN         1024
#define QWEN_INTERMEDIATE   3072
#define QWEN_NUM_Q_HEADS    16
#define QWEN_NUM_KV_HEADS   8
#define QWEN_HEAD_DIM       128
#define QWEN_Q_SIZE         (QWEN_NUM_Q_HEADS * QWEN_HEAD_DIM)
#define QWEN_KV_SIZE        (QWEN_NUM_KV_HEADS * QWEN_HEAD_DIM)
#define QWEN_QKV_ROWS       (QWEN_Q_SIZE + 2 * QWEN_KV_SIZE)
#define QWEN_GQA_RATIO      (QWEN_NUM_Q_HEADS / QWEN_NUM_KV_HEADS)
#define QWEN_NUM_LAYERS     28
#define QWEN_VOCAB          151936
#define QWEN_MAX_SEQ        2048
#define QWEN_THREADS_PER_TG 512
#define QWEN_NUM_SIMDGROUPS (QWEN_THREADS_PER_TG / 32)

// bf16 element offsets into flat weight buffer
typedef struct QwenLayerTable {
    uint32_t input_norm;
    uint32_t q_proj;
    uint32_t k_proj;
    uint32_t v_proj;
    uint32_t q_norm;
    uint32_t k_norm;
    uint32_t o_proj;
    uint32_t post_norm;
    uint32_t gate_proj;
    uint32_t up_proj;
    uint32_t down_proj;
} QwenLayerTable;

typedef struct QwenParams {
    uint32_t num_layers;
    uint32_t num_tgs;
    uint32_t position;
    uint32_t cache_len;
    uint32_t max_seq_len;
    uint32_t input_token_id;
    float    rms_eps;
    float    attn_scale;
    uint32_t embed_offset;
    uint32_t final_norm_offset;
    uint32_t lm_head_offset;
    uint32_t kv_head_stride;
    uint32_t kv_layer_stride;
} QwenParams;

typedef struct QwenLMHeadParams {
    uint32_t vocab_size;
    uint32_t rows_per_tg;
    uint32_t weight_offset;
} QwenLMHeadParams;
