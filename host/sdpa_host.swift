import Metal
import Foundation

// ── Config ────────────────────────────────────────────────────────────────────
let NUM_TOKENS = 1024          // number of query tokens
let SEQ_LEN    = 1024          // KV context length
let HEAD_DIM   = 64            // must match constant in .metal
let QMUL       = 8             // Q heads per KV head (matches gpt-oss q8)
let TPG        = 256           // threads per threadgroup (multiple of 32)
let ITERS      = 50            // benchmark iterations
let CAUSAL: UInt32 = 0         // 0 = full attention, 1 = causal mask
let SCALE      = 1.0 / sqrt(Float(HEAD_DIM))

let numSimds   = TPG / 32
let totalHeads = NUM_TOKENS * QMUL     // for naive/online dispatch

// ── Device setup ──────────────────────────────────────────────────────────────
guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal device") }
let queue = device.makeCommandQueue()!

print("GPU    : \(device.name)")
print("Config : \(NUM_TOKENS) tokens × \(QMUL) Q heads × \(SEQ_LEN) KV × \(HEAD_DIM) dim")
print("TPG    : \(TPG)   SIMD groups/TG : \(numSimds)")
print("Causal : \(CAUSAL != 0 ? "yes" : "no")")
print()

// ── Compile shaders ───────────────────────────────────────────────────────────
let metalSrc = try! String(contentsOfFile: "sdpa.metal", encoding: .utf8)
let library  = try! device.makeLibrary(source: metalSrc, options: nil)

let psoNaive = try! device.makeComputePipelineState(
    function: library.makeFunction(name: "sdpa_naive")!)
let psoOnline = try! device.makeComputePipelineState(
    function: library.makeFunction(name: "sdpa_online")!)
let psoOpt = try! device.makeComputePipelineState(
    function: library.makeFunction(name: "sdpa_online_optimized")!)

// ── Buffers ───────────────────────────────────────────────────────────────────
// Q, O : [NUM_TOKENS, QMUL, HEAD_DIM]   K, V : [SEQ_LEN, HEAD_DIM]
let qoElems = NUM_TOKENS * QMUL * HEAD_DIM
let kvElems = SEQ_LEN * HEAD_DIM

let qoBytes = qoElems * MemoryLayout<Float>.size
let kvBytes = kvElems * MemoryLayout<Float>.size

let bufQ      = device.makeBuffer(length: qoBytes, options: .storageModeShared)!
let bufK      = device.makeBuffer(length: kvBytes, options: .storageModeShared)!
let bufV      = device.makeBuffer(length: kvBytes, options: .storageModeShared)!
let bufONaive = device.makeBuffer(length: qoBytes, options: .storageModeShared)!
let bufOOnl   = device.makeBuffer(length: qoBytes, options: .storageModeShared)!
let bufOOpt   = device.makeBuffer(length: qoBytes, options: .storageModeShared)!

// Deterministic random fill [−1, 1]
let qPtr = bufQ.contents().bindMemory(to: Float.self, capacity: qoElems)
let kPtr = bufK.contents().bindMemory(to: Float.self, capacity: kvElems)
let vPtr = bufV.contents().bindMemory(to: Float.self, capacity: kvElems)
srand48(42)
for i in 0..<qoElems { qPtr[i] = Float(drand48() * 2 - 1) }
for i in 0..<kvElems { kPtr[i] = Float(drand48() * 2 - 1) }
for i in 0..<kvElems { vPtr[i] = Float(drand48() * 2 - 1) }

// Args struct (matches Metal layout)
struct SDPAArgs {
    var seq_len: UInt32
    var num_queries: UInt32
    var scale: Float
    var causal: UInt32
}
var args = SDPAArgs(
    seq_len: UInt32(SEQ_LEN),
    num_queries: UInt32(NUM_TOKENS),
    scale: SCALE,
    causal: CAUSAL)

// ── Threadgroup memory sizes ──────────────────────────────────────────────────
// naive/online (1 head):  max(num_simds·4, (TPG/2)·8)
let tgMem1 = max(2 * numSimds * MemoryLayout<Float>.size,
                 (TPG / 2) * MemoryLayout<Float>.size * 2)

// optimized (8 heads): max(16·num_simds·4, 8·(TPG/2)·8)
let tgMem8 = max(16 * numSimds * MemoryLayout<Float>.size,
                 8 * (TPG / 2) * MemoryLayout<Float>.size * 2)

// ── Encode helpers ────────────────────────────────────────────────────────────
func encodeFlat(pso: MTLComputePipelineState, out: MTLBuffer) -> MTLCommandBuffer {
    // naive & online: 1 head per threadgroup, grid = totalHeads
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(bufQ, offset: 0, index: 0)
    enc.setBuffer(bufK, offset: 0, index: 1)
    enc.setBuffer(bufV, offset: 0, index: 2)
    enc.setBuffer(out,  offset: 0, index: 3)
    enc.setBytes(&args, length: MemoryLayout<SDPAArgs>.size, index: 4)
    enc.setThreadgroupMemoryLength(tgMem1, index: 0)
    enc.dispatchThreadgroups(
        MTLSize(width: totalHeads, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: TPG, height: 1, depth: 1))
    enc.endEncoding()
    return cmd
}

func encodeOpt(out: MTLBuffer) -> MTLCommandBuffer {
    // optimized: 8 heads per threadgroup, grid = NUM_TOKENS
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(psoOpt)
    enc.setBuffer(bufQ, offset: 0, index: 0)
    enc.setBuffer(bufK, offset: 0, index: 1)
    enc.setBuffer(bufV, offset: 0, index: 2)
    enc.setBuffer(out,  offset: 0, index: 3)
    enc.setBytes(&args, length: MemoryLayout<SDPAArgs>.size, index: 4)
    enc.setThreadgroupMemoryLength(tgMem8, index: 0)
    enc.dispatchThreadgroups(
        MTLSize(width: NUM_TOKENS, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: TPG, height: 1, depth: 1))
    enc.endEncoding()
    return cmd
}

// ── Warm-up ───────────────────────────────────────────────────────────────────
for _ in 0..<3 {
    let c1 = encodeFlat(pso: psoNaive, out: bufONaive); c1.commit(); c1.waitUntilCompleted()
    let c2 = encodeFlat(pso: psoOnline, out: bufOOnl);  c2.commit(); c2.waitUntilCompleted()
    let c3 = encodeOpt(out: bufOOpt);                    c3.commit(); c3.waitUntilCompleted()
}

// ── Correctness ───────────────────────────────────────────────────────────────
let naiveOut = bufONaive.contents().bindMemory(to: Float.self, capacity: qoElems)
let onlOut   = bufOOnl.contents().bindMemory(to: Float.self,   capacity: qoElems)
let optOut   = bufOOpt.contents().bindMemory(to: Float.self,   capacity: qoElems)

func maxAbsDiff(_ a: UnsafeMutablePointer<Float>, _ b: UnsafeMutablePointer<Float>, _ n: Int) -> Float {
    var mx: Float = 0
    for i in 0..<n { mx = max(mx, abs(a[i] - b[i])) }
    return mx
}

let diffNO  = maxAbsDiff(naiveOut, onlOut, qoElems)
let diffNOp = maxAbsDiff(naiveOut, optOut, qoElems)

// CPU reference – check first 4 tokens, all 8 heads
var maxCPU: Float = 0
for tok in 0..<min(4, NUM_TOKENS) {
    for head in 0..<QMUL {
        let row = tok * QMUL + head
        let qBase = row * HEAD_DIM
        var maxQK: Float = -Float.infinity
        var scores = [Float](repeating: 0, count: SEQ_LEN)
        for kv in 0..<SEQ_LEN {
            var dot: Float = 0
            for d in 0..<HEAD_DIM { dot += qPtr[qBase + d] * kPtr[kv * HEAD_DIM + d] }
            scores[kv] = dot * SCALE
            maxQK = max(maxQK, scores[kv])
        }
        var sexp: Float = 0
        for kv in 0..<SEQ_LEN { scores[kv] = exp(scores[kv] - maxQK); sexp += scores[kv] }
        for d in 0..<HEAD_DIM {
            var v: Float = 0
            for kv in 0..<SEQ_LEN { v += (scores[kv] / sexp) * vPtr[kv * HEAD_DIM + d] }
            maxCPU = max(maxCPU, abs(v - naiveOut[qBase + d]))
        }
    }
}

print("── Correctness ───────────────────────────────────────────────")
print(String(format: "  naive  vs online      max |Δ| : %.2e", diffNO))
print(String(format: "  naive  vs optimized   max |Δ| : %.2e", diffNOp))
print(String(format: "  naive  vs CPU         max |Δ| : %.2e  (first 4 tokens)", maxCPU))
let ok = diffNO < 1e-2 && diffNOp < 1e-2 && maxCPU < 1e-4
print(ok ? "  ✓  results match" : "  ✗  MISMATCH – check kernels")
print()

// ── Benchmark ─────────────────────────────────────────────────────────────────
func benchFlat(pso: MTLComputePipelineState, out: MTLBuffer) -> Double {
    var total = 0.0
    for _ in 0..<ITERS {
        let cmd = encodeFlat(pso: pso, out: out)
        cmd.commit(); cmd.waitUntilCompleted()
        total += cmd.gpuEndTime - cmd.gpuStartTime
    }
    return total / Double(ITERS) * 1_000
}
func benchOpt(out: MTLBuffer) -> Double {
    var total = 0.0
    for _ in 0..<ITERS {
        let cmd = encodeOpt(out: out)
        cmd.commit(); cmd.waitUntilCompleted()
        total += cmd.gpuEndTime - cmd.gpuStartTime
    }
    return total / Double(ITERS) * 1_000
}

let msNaive = benchFlat(pso: psoNaive, out: bufONaive)
let msOnl   = benchFlat(pso: psoOnline, out: bufOOnl)
let msOpt   = benchOpt(out: bufOOpt)

// Effective KV traffic per query-head (ignoring Q/O):
//   naive  : 3 K reads + 1 V read = 4 × S × D × 4 bytes
//   online : 1 K read  + 1 V read = 2 × S × D × 4 bytes
//   opt    : same as online but 1 K/V load shared across 8 heads
//            → per-head: (S × D × 4 × 2) / 8
let perHeadKV = Double(SEQ_LEN * HEAD_DIM) * 4.0
let naiveTraffic  = Double(totalHeads) * perHeadKV * 4.0
let onlTraffic    = Double(totalHeads) * perHeadKV * 2.0
let optTraffic    = Double(NUM_TOKENS) * perHeadKV * 2.0   // K+V read once per token

print("── Benchmark  (\(ITERS) iterations) ────────────────────────────────")
print(String(format: "  naive       : %7.3f ms   eff BW %6.1f GB/s", msNaive, naiveTraffic  / msNaive / 1e6))
print(String(format: "  online      : %7.3f ms   eff BW %6.1f GB/s", msOnl,   onlTraffic    / msOnl   / 1e6))
print(String(format: "  optimized   : %7.3f ms   eff BW %6.1f GB/s", msOpt,   optTraffic    / msOpt   / 1e6))
print()
print(String(format: "  speedup (online    / naive)     :  %.2f×", msNaive / msOnl))
print(String(format: "  speedup (optimized / naive)     :  %.2f×", msNaive / msOpt))
print(String(format: "  speedup (optimized / online)    :  %.2f×", msOnl   / msOpt))
print()

let tputNaive = Double(NUM_TOKENS) / msNaive * 1000
let tputOnl   = Double(NUM_TOKENS) / msOnl   * 1000
let tputOpt   = Double(NUM_TOKENS) / msOpt   * 1000
print("── Throughput (tokens/s, all 8 heads) ────────────────────────")
print(String(format: "  naive       : %.2e", tputNaive))
print(String(format: "  online      : %.2e", tputOnl))
print(String(format: "  optimized   : %.2e", tputOpt))
