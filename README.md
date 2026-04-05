# Metal GPU Kernels

Optimized compute kernels for Apple Silicon, written in Metal Shading Language (MSL).

## System

| | |
|---|---|
| Machine | MacBook Air (M4, 2025) |
| Chip | Apple M4 (10-core GPU, 10-core CPU) |
| Memory | 16 GB unified (120 GB/s peak bandwidth) |
| Metal | Metal 4 |
| OS | macOS 26.2 |

## Kernels

### vector_add

Scalar, float4, and half4 vector addition. Demonstrates vectorized loads and fp16 throughput.

```
------------------------------------------------------------------------
float  (scalar)         threads: 1048576  time:  0.187 ms  BW:  67.3 GB/s
float4 (vec)            threads:  262144  time:  0.137 ms  BW:  92.2 GB/s
half4  (vec+fp16)       threads:  262144  time:  0.072 ms  BW:  87.3 GB/s
------------------------------------------------------------------------
```

### reduce

Parallel sum reduction using two rounds of SIMD shuffles with a threadgroup memory hop. No shared-memory tree — `simd_shuffle_down` is register-to-register.

```
N = 16777216 floats (64 MB), TPG = 1024

GPU sum:      16777216
Rel error:    0.00e+00
GPU time:     0.776 ms
Bandwidth:    86.5 GB/s
```

### softmax

Naive (3-pass) and online (2-pass, Milakov & Gimelshein 2018) softmax. Online fuses max + sum into a single pass, saving one full read of the row.

```
Matrix: 4096 x 4096 (67.1 MB), TPG = 256

naive  :   1.654 ms   BW  121.7 GB/s
online :   1.450 ms   BW   92.6 GB/s
speedup:   1.14x
```

### topk

Histogram-based top-k with bitonic sort. Avoids sorting the full vocab — two O(N) passes to bin and collect, then bitonic sort on the small threshold bin only. 4-10x faster than `torch.topk` on MPS.

```
batch=64, vocab=32000, k=2048

GPU top-k:  0.510 ms
CPU sort:   2.064 ms  (1 row)
Speedup:    ~259x     (vs full batch CPU sort)
Correctness: 2048/2048 indices match
```

Metal top-k vs `torch.topk` (MPS, PyTorch 2.8.0) across configs:

| Config | Metal | torch.topk | Speedup |
|---|---|---|---|
| b=64 v=32000 k=64 | 1.273 ms | 1.483 ms | 1.2x |
| b=64 v=32000 k=256 | 0.307 ms | 1.421 ms | 4.6x |
| b=64 v=32000 k=1024 | 0.311 ms | 1.392 ms | 4.5x |
| b=64 v=32000 k=2048 | 0.326 ms | 1.424 ms | 4.4x |
| b=64 v=8000 k=2048 | 0.064 ms | 0.467 ms | 7.2x |
| b=64 v=16000 k=2048 | 0.111 ms | 0.781 ms | 7.0x |
| b=64 v=50000 k=2048 | 0.612 ms | 6.489 ms | 10.6x |
| b=1 v=32000 k=2048 | 0.067 ms | 0.163 ms | 2.4x |
| b=16 v=32000 k=2048 | 0.114 ms | 0.408 ms | 3.6x |
| b=128 v=32000 k=2048 | 0.569 ms | 3.077 ms | 5.4x |

## Build & Run

Requires Xcode with Metal toolchain.

```bash
cd kernels

make run            # vector_add
make run-reduce     # reduce
make run-softmax    # softmax (naive + online)
make run-topk       # top-k

make clean          # remove build artifacts
```

## Structure

```
kernels/
  metal/            MSL kernel sources (.metal)
  host/             Swift host + benchmarks (.swift)
  Makefile
```
