import Metal
import Foundation

let ROWS  = 4096
let COLS  = 4096
let ITERS = 100
let TPG   = 256

let totalElems = ROWS * COLS
let bytes      = totalElems * MemoryLayout<Float>.size
let numSimds   = TPG / 32
let tgNaive    = numSimds * MemoryLayout<Float>.size
let tgOnline   = 2 * numSimds * MemoryLayout<Float>.size

guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal device") }
let queue = device.makeCommandQueue()!

print("GPU : \(device.name)")
print("Matrix : \(ROWS) x \(COLS)  (\(String(format: "%.1f", Double(bytes) / 1e6)) MB)")
print("TPG : \(TPG)   SIMD groups/row : \(numSimds)\n")

let metalSrc = try! String(contentsOfFile: "softmax.metal", encoding: .utf8)
let library  = try! device.makeLibrary(source: metalSrc, options: MTLCompileOptions())
let psoNaive  = try! device.makeComputePipelineState(function: library.makeFunction(name: "softmax_naive")!)
let psoOnline = try! device.makeComputePipelineState(function: library.makeFunction(name: "softmax_online")!)

let bufInput  = device.makeBuffer(length: bytes, options: .storageModeShared)!
let bufNaive  = device.makeBuffer(length: bytes, options: .storageModeShared)!
let bufOnline = device.makeBuffer(length: bytes, options: .storageModeShared)!

let inputPtr = bufInput.contents().bindMemory(to: Float.self, capacity: totalElems)
srand48(42)
for i in 0..<totalElems { inputPtr[i] = Float(drand48() * 6.0 - 3.0) }

var colsU32 = UInt32(COLS)

func encode(pso: MTLComputePipelineState, out: MTLBuffer, tgMem: Int) -> MTLCommandBuffer {
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(bufInput, offset: 0, index: 0)
    enc.setBuffer(out,      offset: 0, index: 1)
    enc.setBytes(&colsU32, length: 4,  index: 2)
    enc.setThreadgroupMemoryLength(tgMem, index: 0)
    enc.dispatchThreadgroups(MTLSize(width: ROWS, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: TPG, height: 1, depth: 1))
    enc.endEncoding()
    return cmd
}

for _ in 0..<3 {
    let c1 = encode(pso: psoNaive,  out: bufNaive,  tgMem: tgNaive);  c1.commit(); c1.waitUntilCompleted()
    let c2 = encode(pso: psoOnline, out: bufOnline, tgMem: tgOnline); c2.commit(); c2.waitUntilCompleted()
}

let naivePtr  = bufNaive.contents().bindMemory(to: Float.self,  capacity: totalElems)
let onlinePtr = bufOnline.contents().bindMemory(to: Float.self, capacity: totalElems)

var maxAbsDiff: Float = 0
var maxRowSumErr: Float = 0
for r in 0..<ROWS {
    var rowSum: Float = 0
    for c in 0..<COLS {
        let idx = r * COLS + c
        maxAbsDiff = max(maxAbsDiff, abs(naivePtr[idx] - onlinePtr[idx]))
        rowSum += onlinePtr[idx]
    }
    maxRowSumErr = max(maxRowSumErr, abs(rowSum - 1.0))
}

print("Correctness:")
print(String(format: "  naive vs online max |d| : %.2e", maxAbsDiff))
print(String(format: "  online row-sum error    : %.2e", maxRowSumErr))
print(maxAbsDiff < 1e-5 && maxRowSumErr < 1e-5 ? "  PASS" : "  FAIL")
print()

func benchmark(pso: MTLComputePipelineState, out: MTLBuffer, tgMem: Int) -> Double {
    var total = 0.0
    for _ in 0..<ITERS {
        let cmd = encode(pso: pso, out: out, tgMem: tgMem)
        cmd.commit(); cmd.waitUntilCompleted()
        total += cmd.gpuEndTime - cmd.gpuStartTime
    }
    return total / Double(ITERS) * 1_000
}

let msNaive  = benchmark(pso: psoNaive,  out: bufNaive,  tgMem: tgNaive)
let msOnline = benchmark(pso: psoOnline, out: bufOnline, tgMem: tgOnline)

let bwNaive  = Double(bytes) * 3.0 / msNaive  / 1e6
let bwOnline = Double(bytes) * 2.0 / msOnline / 1e6

print(String(format: "naive  : %7.3f ms   BW %6.1f GB/s", msNaive,  bwNaive))
print(String(format: "online : %7.3f ms   BW %6.1f GB/s", msOnline, bwOnline))
print(String(format: "speedup:  %.2fx", msNaive / msOnline))
