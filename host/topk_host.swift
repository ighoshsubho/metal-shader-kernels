import Metal
import Foundation

let batchSize = 64
let vocabSize = 32000
let K         = 2048
let TPG       = 512
let ITERS     = 100

let inputBytes   = batchSize * vocabSize * MemoryLayout<Float>.size
let outputFloats = batchSize * K
let outputInts   = batchSize * K

guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal device") }
print("GPU: \(device.name)")
print("batch=\(batchSize)  vocab=\(vocabSize)  k=\(K)\n")

let queue   = device.makeCommandQueue()!
let metalSrc = try! String(contentsOfFile: "topk.metal", encoding: .utf8)
let library  = try! device.makeLibrary(source: metalSrc, options: nil)
let pso      = try! device.makeComputePipelineState(function: library.makeFunction(name: "topk")!)

let bufInput = device.makeBuffer(length: inputBytes, options: .storageModeShared)!
let ptr = bufInput.contents().bindMemory(to: Float.self, capacity: batchSize * vocabSize)
srand48(42)
for i in 0..<(batchSize * vocabSize) { ptr[i] = Float(drand48() * 20.0 - 10.0) }

let bufValues  = device.makeBuffer(length: outputFloats * MemoryLayout<Float>.size, options: .storageModeShared)!
let bufIndices = device.makeBuffer(length: outputInts * MemoryLayout<Int32>.size, options: .storageModeShared)!

var vocabU: UInt32 = UInt32(vocabSize)
var kU: UInt32 = UInt32(K)
let bufVocab = device.makeBuffer(bytes: &vocabU, length: 4, options: .storageModeShared)!
let bufK     = device.makeBuffer(bytes: &kU,     length: 4, options: .storageModeShared)!

func encode() -> MTLCommandBuffer {
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(bufInput,   offset: 0, index: 0)
    enc.setBuffer(bufValues,  offset: 0, index: 1)
    enc.setBuffer(bufIndices, offset: 0, index: 2)
    enc.setBuffer(bufVocab,   offset: 0, index: 3)
    enc.setBuffer(bufK,       offset: 0, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: batchSize, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: TPG, height: 1, depth: 1))
    enc.endEncoding()
    return cmd
}

let w = encode(); w.commit(); w.waitUntilCompleted()

var totalGPU = 0.0
for _ in 0..<ITERS {
    let cmd = encode(); cmd.commit(); cmd.waitUntilCompleted()
    totalGPU += cmd.gpuEndTime - cmd.gpuStartTime
}
let gpuMs = totalGPU / Double(ITERS) * 1000

let cpuStart = Date()
var row0 = [(Float, Int)]()
row0.reserveCapacity(vocabSize)
for i in 0..<vocabSize { row0.append((ptr[i], i)) }
row0.sort { $0.0 > $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) }
let cpuMs = Date().timeIntervalSince(cpuStart) * 1000

let cpuTopKIndices = Set(row0.prefix(K).map { $0.1 })
let gpuIdxPtr = bufIndices.contents().bindMemory(to: Int32.self, capacity: outputInts)
var gpuIdxs = Set<Int>()
for i in 0..<K { gpuIdxs.insert(Int(gpuIdxPtr[i])) }
let indexOverlap = cpuTopKIndices.intersection(gpuIdxs).count

let gpuValPtr = bufValues.contents().bindMemory(to: Float.self, capacity: outputFloats)
var gpuVals = (0..<K).map { gpuValPtr[$0] }
gpuVals.sort(by: >)
let cpuVals = row0.prefix(K).map { $0.0 }.sorted(by: >)
var valueMatch = true
for i in 0..<K {
    if abs(gpuVals[i] - cpuVals[i]) > 1e-3 { valueMatch = false; break }
}

print(String(format: "GPU top-k:  %.3f ms  (avg over %d runs, %d rows)", gpuMs, ITERS, batchSize))
print(String(format: "CPU sort:   %.3f ms  (1 row)", cpuMs))
print(String(format: "Speedup:    ~%.0fx  (vs full batch CPU sort)", cpuMs * Double(batchSize) / gpuMs))
print()
print("Correctness (row 0):")
print("  Index overlap: \(indexOverlap)/\(K)")
print("  Values match:  \(valueMatch)")
