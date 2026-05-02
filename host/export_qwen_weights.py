#!/usr/bin/env python3
"""Export Qwen3-0.6B weights to flat binary for the Metal megakernel.

Usage: python export_qwen_weights.py [output_path]
"""

import struct, sys, numpy as np

HIDDEN, HEAD_DIM, NUM_LAYERS, MAX_SEQ = 1024, 128, 28, 2048
MAGIC = 0x51574E33
HEADER_FMT = "<IIIIIIII"
LAYER_TABLE_FMT = "<11I"


def export(output_path="qwen3_0.6b.bin"):
    from transformers import AutoModelForCausalLM
    import torch

    print("Loading Qwen/Qwen3-0.6B (bf16) ...")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16)
    state = model.state_dict()

    chunks, cursor = [], 0

    def add(name):
        nonlocal cursor
        t = state[name].contiguous().to(torch.bfloat16).view(-1)
        f32 = t.to(torch.float32).numpy()
        arr = (f32.view(np.uint32) >> 16).astype(np.uint16)
        off = cursor
        chunks.append(arr)
        cursor += len(arr)
        print(f"  {name:55s}  {str(list(state[name].shape)):20s}  off={off}")
        return off

    print("\nPacking weights:")
    embed_off = add("model.embed_tokens.weight")
    final_norm_off = add("model.norm.weight")

    layer_tables = []
    for i in range(NUM_LAYERS):
        p = f"model.layers.{i}."
        lt = {
            "input_norm": add(p + "input_layernorm.weight"),
            "q_proj":     add(p + "self_attn.q_proj.weight"),
            "k_proj":     add(p + "self_attn.k_proj.weight"),
            "v_proj":     add(p + "self_attn.v_proj.weight"),
            "q_norm":     add(p + "self_attn.q_norm.weight"),
            "k_norm":     add(p + "self_attn.k_norm.weight"),
            "o_proj":     add(p + "self_attn.o_proj.weight"),
            "post_norm":  add(p + "post_attention_layernorm.weight"),
            "gate_proj":  add(p + "mlp.gate_proj.weight"),
            "up_proj":    add(p + "mlp.up_proj.weight"),
            "down_proj":  add(p + "mlp.down_proj.weight"),
        }
        layer_tables.append(lt)

    # RoPE cos/sin tables [MAX_SEQ, HEAD_DIM] bf16
    print("\nComputing RoPE tables ...")
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, HEAD_DIM, 2, dtype=np.float32) / HEAD_DIM))
    freqs = np.outer(np.arange(MAX_SEQ, dtype=np.float32), inv_freq)
    cos_full = np.tile(np.cos(freqs).astype(np.float32), (1, 2))
    sin_full = np.tile(np.sin(freqs).astype(np.float32), (1, 2))

    def f32_to_bf16(a):
        return (a.ravel().view(np.uint32) >> 16).astype(np.uint16)

    cos_off = cursor; chunks.append(f32_to_bf16(cos_full)); cursor += len(chunks[-1])
    sin_off = cursor; chunks.append(f32_to_bf16(sin_full)); cursor += len(chunks[-1])

    print(f"\nTotal: {cursor:,} bf16 elements ({cursor * 2 / 1e6:.1f} MB)")
    print(f"Writing {output_path} ...")

    with open(output_path, "wb") as f:
        f.write(struct.pack(HEADER_FMT, MAGIC, NUM_LAYERS, embed_off,
                            final_norm_off, embed_off, cos_off, sin_off, 0))
        for lt in layer_tables:
            f.write(struct.pack(LAYER_TABLE_FMT,
                    lt["input_norm"], lt["q_proj"], lt["k_proj"], lt["v_proj"],
                    lt["q_norm"], lt["k_norm"], lt["o_proj"], lt["post_norm"],
                    lt["gate_proj"], lt["up_proj"], lt["down_proj"]))
        for c in chunks:
            f.write(c.tobytes())

    print(f"Done. To run: ./qwen_run {output_path} 50")
    del model


if __name__ == "__main__":
    export(sys.argv[1] if len(sys.argv) > 1 else "qwen3_0.6b.bin")
