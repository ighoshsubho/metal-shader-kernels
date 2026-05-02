// Qwen3-0.6B Metal Megakernel — Host Runner
// Build: clang -framework Metal -framework Foundation -O2 -o qwen_run qwen_megakernel_host.m

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mach/mach_time.h>

#include "../metal/qwen_megakernel_types.h"

#define H       QWEN_HIDDEN
#define INTER   QWEN_INTERMEDIATE
#define QH      QWEN_NUM_Q_HEADS
#define KVH     QWEN_NUM_KV_HEADS
#define HD      QWEN_HEAD_DIM
#define QSZ     QWEN_Q_SIZE
#define KVSZ    QWEN_KV_SIZE
#define NLAYERS QWEN_NUM_LAYERS
#define VOCAB   QWEN_VOCAB
#define MAX_SEQ QWEN_MAX_SEQ
#define NUM_TGS 10

typedef struct {
    uint32_t magic, num_layers, embed_off, final_norm_off;
    uint32_t lm_head_off, cos_off, sin_off, pad;
} FileHeader;

#define FILE_MAGIC 0x51574E33

static double now_sec(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;
}

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "Usage: %s <weights.bin> [max_tokens] [tok1 tok2 ...]\n", argv[0]);
            return 1;
        }
        int max_tokens = (argc > 2) ? atoi(argv[2]) : 50;

        FILE* f = fopen(argv[1], "rb");
        if (!f) { perror("fopen"); return 1; }
        fseek(f, 0, SEEK_END); size_t fsize = ftell(f); fseek(f, 0, SEEK_SET);
        uint8_t* blob = (uint8_t*)malloc(fsize);
        fread(blob, 1, fsize, f); fclose(f);

        FileHeader hdr; memcpy(&hdr, blob, sizeof(hdr));
        if (hdr.magic != FILE_MAGIC) { fprintf(stderr, "Bad magic\n"); return 1; }

        QwenLayerTable layer_table[NLAYERS];
        memcpy(layer_table, blob + sizeof(FileHeader), sizeof(layer_table));

        size_t data_off = sizeof(FileHeader) + sizeof(layer_table);
        uint8_t* wd = blob + data_off;
        size_t wbytes = fsize - data_off;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError* err = nil;
        NSString* paths[] = {
            @"../metal/qwen.metallib",
            [[[NSString stringWithUTF8String:argv[0]] stringByDeletingLastPathComponent]
                stringByAppendingPathComponent:@"../metal/qwen.metallib"],
        };
        id<MTLLibrary> lib = nil;
        for (int i = 0; i < 2; i++) {
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:paths[i]] error:&err];
            if (lib) break;
        }
        if (!lib) { fprintf(stderr, "Cannot load qwen.metallib\n"); return 1; }

        id<MTLComputePipelineState> megaPSO = [dev newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"qwen_decode_megakernel"] error:&err];
        id<MTLComputePipelineState> lmhPSO = [dev newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"qwen_lm_head"] error:&err];
        id<MTLComputePipelineState> extPSO = [dev newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"qwen_extract_token"] error:&err];
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        id<MTLBuffer> wBuf  = [dev newBufferWithBytes:wd length:wbytes options:MTLResourceStorageModeShared];
        size_t rope_sz = (size_t)MAX_SEQ * HD * 2;
        id<MTLBuffer> cosBuf = [dev newBufferWithBytes:wd+(size_t)hdr.cos_off*2 length:rope_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> sinBuf = [dev newBufferWithBytes:wd+(size_t)hdr.sin_off*2 length:rope_sz options:MTLResourceStorageModeShared];

        size_t kv_sz = (size_t)NLAYERS * KVH * MAX_SEQ * HD * 2;
        id<MTLBuffer> kCache = [dev newBufferWithLength:kv_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> vCache = [dev newBufferWithLength:kv_sz options:MTLResourceStorageModeShared];
        memset(kCache.contents, 0, kv_sz); memset(vCache.contents, 0, kv_sz);

        id<MTLBuffer> gHid  = [dev newBufferWithLength:H*2      options:MTLResourceStorageModeShared];
        id<MTLBuffer> gAct  = [dev newBufferWithLength:H*4      options:MTLResourceStorageModeShared];
        id<MTLBuffer> gRes  = [dev newBufferWithLength:H*4      options:MTLResourceStorageModeShared];
        id<MTLBuffer> gQ    = [dev newBufferWithLength:QSZ*4    options:MTLResourceStorageModeShared];
        id<MTLBuffer> gK    = [dev newBufferWithLength:KVSZ*4   options:MTLResourceStorageModeShared];
        id<MTLBuffer> gV    = [dev newBufferWithLength:KVSZ*4   options:MTLResourceStorageModeShared];
        id<MTLBuffer> gAttn = [dev newBufferWithLength:QSZ*4    options:MTLResourceStorageModeShared];
        id<MTLBuffer> gMlp  = [dev newBufferWithLength:INTER*4  options:MTLResourceStorageModeShared];
        id<MTLBuffer> gNorm = [dev newBufferWithLength:H*4      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCtr  = [dev newBufferWithLength:4        options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGen  = [dev newBufferWithLength:4        options:MTLResourceStorageModeShared];
        id<MTLBuffer> ltBuf = [dev newBufferWithBytes:layer_table length:sizeof(layer_table) options:MTLResourceStorageModeShared];
        id<MTLBuffer> pBuf  = [dev newBufferWithLength:sizeof(QwenParams) options:MTLResourceStorageModeShared];

        QwenParams params = {0};
        params.num_layers = NLAYERS; params.num_tgs = NUM_TGS; params.max_seq_len = MAX_SEQ;
        params.rms_eps = 1e-6f; params.attn_scale = 1.0f / sqrtf((float)HD);
        params.embed_offset = hdr.embed_off; params.final_norm_offset = hdr.final_norm_off;
        params.lm_head_offset = hdr.lm_head_off;
        params.kv_head_stride = MAX_SEQ * HD; params.kv_layer_stride = KVH * MAX_SEQ * HD;

        QwenLMHeadParams lmhp = { VOCAB, 128, hdr.lm_head_off };
        id<MTLBuffer> lmhBuf  = [dev newBufferWithBytes:&lmhp length:sizeof(lmhp) options:MTLResourceStorageModeShared];
        id<MTLBuffer> logBuf  = [dev newBufferWithLength:(size_t)VOCAB*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> amBuf   = [dev newBufferWithLength:8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> otBuf   = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        uint32_t lm_tgs = (VOCAB + 128 - 1) / 128;

        // Helper: dispatch megakernel for one token
        void (^dispatch_mega)(void) = ^{
            memset(bCtr.contents, 0, 4); memset(bGen.contents, 0, 4);
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:megaPSO];
            [e setBuffer:wBuf   offset:0 atIndex:0];  [e setBuffer:cosBuf offset:0 atIndex:1];
            [e setBuffer:sinBuf offset:0 atIndex:2];   [e setBuffer:kCache offset:0 atIndex:3];
            [e setBuffer:vCache offset:0 atIndex:4];   [e setBuffer:gHid   offset:0 atIndex:5];
            [e setBuffer:gAct   offset:0 atIndex:6];   [e setBuffer:gRes   offset:0 atIndex:7];
            [e setBuffer:gQ     offset:0 atIndex:8];   [e setBuffer:gK     offset:0 atIndex:9];
            [e setBuffer:gV     offset:0 atIndex:10];  [e setBuffer:gAttn  offset:0 atIndex:11];
            [e setBuffer:gMlp   offset:0 atIndex:12];  [e setBuffer:gNorm  offset:0 atIndex:13];
            [e setBuffer:bCtr   offset:0 atIndex:14];  [e setBuffer:bGen   offset:0 atIndex:15];
            [e setBuffer:ltBuf  offset:0 atIndex:16];  [e setBuffer:pBuf   offset:0 atIndex:17];
            [e dispatchThreadgroups:MTLSizeMake(NUM_TGS,1,1) threadsPerThreadgroup:MTLSizeMake(QWEN_THREADS_PER_TG,1,1)];
            [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        };

        // Parse prompt tokens from args
        int nprompt = 0;
        uint32_t prompt[4096];
        for (int i = 3; i < argc && nprompt < 4096; i++) prompt[nprompt++] = (uint32_t)atoi(argv[i]);
        if (nprompt == 0) { prompt[0] = 151644; nprompt = 1; }

        // Prefill
        int pos = 0;
        for (int i = 0; i < nprompt - 1; i++) {
            QwenParams* pp = (QwenParams*)pBuf.contents; *pp = params;
            pp->input_token_id = prompt[i]; pp->position = pos; pp->cache_len = pos + 1;
            dispatch_mega();
            pos++;
        }

        // Generate
        uint32_t cur = prompt[nprompt - 1];
        double t0 = now_sec();
        int gen = 0;

        for (int step = 0; step < max_tokens; step++) {
            QwenParams* pp = (QwenParams*)pBuf.contents; *pp = params;
            pp->input_token_id = cur; pp->position = pos + step; pp->cache_len = pos + step + 1;
            memset(bCtr.contents, 0, 4); memset(bGen.contents, 0, 4);
            uint64_t s = 0xFFFFFFFFFFFFFFFFULL; memcpy(amBuf.contents, &s, 8);

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];

            [e setComputePipelineState:megaPSO];
            [e setBuffer:wBuf   offset:0 atIndex:0];  [e setBuffer:cosBuf offset:0 atIndex:1];
            [e setBuffer:sinBuf offset:0 atIndex:2];   [e setBuffer:kCache offset:0 atIndex:3];
            [e setBuffer:vCache offset:0 atIndex:4];   [e setBuffer:gHid   offset:0 atIndex:5];
            [e setBuffer:gAct   offset:0 atIndex:6];   [e setBuffer:gRes   offset:0 atIndex:7];
            [e setBuffer:gQ     offset:0 atIndex:8];   [e setBuffer:gK     offset:0 atIndex:9];
            [e setBuffer:gV     offset:0 atIndex:10];  [e setBuffer:gAttn  offset:0 atIndex:11];
            [e setBuffer:gMlp   offset:0 atIndex:12];  [e setBuffer:gNorm  offset:0 atIndex:13];
            [e setBuffer:bCtr   offset:0 atIndex:14];  [e setBuffer:bGen   offset:0 atIndex:15];
            [e setBuffer:ltBuf  offset:0 atIndex:16];  [e setBuffer:pBuf   offset:0 atIndex:17];
            [e dispatchThreadgroups:MTLSizeMake(NUM_TGS,1,1) threadsPerThreadgroup:MTLSizeMake(QWEN_THREADS_PER_TG,1,1)];

            [e setComputePipelineState:lmhPSO];
            [e setBuffer:wBuf   offset:0 atIndex:0]; [e setBuffer:gNorm  offset:0 atIndex:1];
            [e setBuffer:logBuf offset:0 atIndex:2]; [e setBuffer:amBuf  offset:0 atIndex:3];
            [e setBuffer:lmhBuf offset:0 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(lm_tgs,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];

            [e setComputePipelineState:extPSO];
            [e setBuffer:amBuf offset:0 atIndex:0]; [e setBuffer:otBuf offset:0 atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];

            [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted];

            int next = *(int*)otBuf.contents;
            gen++;
            printf("TOK %d\n", next); fflush(stdout);
            if (next == 151645 || next < 0) break;
            cur = (uint32_t)next;
        }

        double elapsed = now_sec() - t0;
        printf("DONE %.1f tok/s %d tokens %.3f s\n", (double)gen/elapsed, gen, elapsed);
        free(blob);
    }
    return 0;
}
