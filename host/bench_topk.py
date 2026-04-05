import subprocess, torch, time, gc, os

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

SWIFT_BENCH = """
import Metal
import Foundation

let args = CommandLine.arguments
guard args.count == 4 else { fatalError("Usage: topk_bench <batch> <vocab> <k>") }
let batchSize = Int(args[1])!
let vocabSize = Int(args[2])!
let K = Int(args[3])!
let TPG = 512
let ITERS = 100

guard let device = MTLCreateSystemDefaultDevice() else { fatalError() }
let queue = device.makeCommandQueue()!
let metalSrc = try! String(contentsOfFile: "topk.metal", encoding: .utf8)
let library = try! device.makeLibrary(source: metalSrc, options: nil)
let pso = try! device.makeComputePipelineState(function: library.makeFunction(name: "topk")!)

let inputBytes = batchSize * vocabSize * MemoryLayout<Float>.size
let bufInput = device.makeBuffer(length: inputBytes, options: .storageModeShared)!
let bufValues = device.makeBuffer(length: batchSize * K * 4, options: .storageModeShared)!
let bufIndices = device.makeBuffer(length: batchSize * K * 4, options: .storageModeShared)!

let ptr = bufInput.contents().bindMemory(to: Float.self, capacity: batchSize * vocabSize)
srand48(42)
for i in 0..<(batchSize * vocabSize) { ptr[i] = Float(drand48() * 20.0 - 10.0) }

var vocabU: UInt32 = UInt32(vocabSize)
var kU: UInt32 = UInt32(K)
let bufVocab = device.makeBuffer(bytes: &vocabU, length: 4, options: .storageModeShared)!
let bufK = device.makeBuffer(bytes: &kU, length: 4, options: .storageModeShared)!

func encode() -> MTLCommandBuffer {
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(bufInput, offset: 0, index: 0)
    enc.setBuffer(bufValues, offset: 0, index: 1)
    enc.setBuffer(bufIndices, offset: 0, index: 2)
    enc.setBuffer(bufVocab, offset: 0, index: 3)
    enc.setBuffer(bufK, offset: 0, index: 4)
    enc.dispatchThreadgroups(
        MTLSize(width: batchSize, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: TPG, height: 1, depth: 1))
    enc.endEncoding()
    return cmd
}

let w = encode(); w.commit(); w.waitUntilCompleted()
var total = 0.0
for _ in 0..<ITERS {
    let cmd = encode(); cmd.commit(); cmd.waitUntilCompleted()
    total += cmd.gpuEndTime - cmd.gpuStartTime
}
let ms = total / Double(ITERS) * 1000
print(String(format: "%.4f", ms))
"""

print("Compiling Swift benchmark helper...")
with open("/tmp/topk_bench.swift", "w") as f:
    f.write(SWIFT_BENCH)
subprocess.run(["swiftc", "-O", "/tmp/topk_bench.swift", "-o", "/tmp/topk_bench"], check=True)


def bench_metal(batch, vocab, k):
    result = subprocess.run(
        ["/tmp/topk_bench", str(batch), str(vocab), str(k)],
        capture_output=True, text=True, timeout=60,
    )
    return float(result.stdout.strip())


def bench_torch(batch, vocab, k, iters=100):
    gc.collect()
    torch.mps.empty_cache()
    x = torch.randn(batch, vocab, device="mps")
    torch.mps.synchronize()
    for _ in range(30):
        torch.topk(x, k)
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.topk(x, k)
    torch.mps.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1000
    del x
    return ms


configs = [
    (64, 32000, 64),
    (64, 32000, 256),
    (64, 32000, 1024),
    (64, 32000, 2048),
    (64, 8000, 2048),
    (64, 16000, 2048),
    (64, 32000, 2048),
    (64, 50000, 2048),
    (1, 32000, 2048),
    (16, 32000, 2048),
    (64, 32000, 2048),
    (128, 32000, 2048),
]

seen = set()
unique_configs = []
for c in configs:
    if c not in seen:
        seen.add(c)
        unique_configs.append(c)

print()
print("=" * 75)
print(f"{'config':<30s}  {'Metal':>9s}  {'torch':>9s}  {'speedup':>8s}")
print("=" * 75)

for batch, vocab, k in unique_configs:
    label = f"b={batch:<4d} v={vocab:<6d} k={k:<5d}"
    try:
        metal_ms = bench_metal(batch, vocab, k)
        torch_ms = bench_torch(batch, vocab, k)
        speedup = torch_ms / metal_ms
        print(f"{label:<30s}  {metal_ms:>8.3f}ms  {torch_ms:>8.3f}ms  {speedup:>7.2f}x")
    except Exception as e:
        print(f"{label:<30s}  ERROR: {e}")

print("=" * 75)
