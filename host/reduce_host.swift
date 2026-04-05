import Metal
import Foundation

let N     = 1_024 * 1_024 * 16
let ITERS = 100
let TPG   = 1024
let bytes = N * MemoryLayout<Float>.size
let numGroups = N / (2 * TPG)

guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal device") }
print("GPU: \(device.name)")
print("N = \(N) floats (\(bytes / (1024*1024)) MB)")
print("Threadgroup size = \(TPG), num threadgroups = \(numGroups)\n")

let queue = device.makeCommandQueue()!
let metalSrc = try! String(contentsOfFile: "reduce.metal", encoding: .utf8)
let library  = try! device.makeLibrary(source: metalSrc, options: nil)
let pso      = try! device.makeComputePipelineState(function: library.makeFunction(name: "reduce_sum")!)

let bufInput  = device.makeBuffer(length: bytes, options: .storageModeShared)!
let bufOutput = device.makeBuffer(length: numGroups * MemoryLayout<Float>.size, options: .storageModeShared)!

let ptr = bufInput.contents().bindMemory(to: Float.self, capacity: N)
for i in 0..<N { ptr[i] = 1.0 }

func encode() -> MTLCommandBuffer {
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(bufInput,  offset: 0, index: 0)
    enc.setBuffer(bufOutput, offset: 0, index: 1)
    enc.setThreadgroupMemoryLength(TPG * MemoryLayout<Float>.size, index: 0)
    enc.dispatchThreadgroups(MTLSize(width: numGroups, height: 1, depth: 1),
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
let avgMs = totalGPU / Double(ITERS) * 1000

let partials = bufOutput.contents().bindMemory(to: Float.self, capacity: numGroups)
var gpuSum: Double = 0
for i in 0..<numGroups { gpuSum += Double(partials[i]) }

let expected = Double(N)
let error    = abs(gpuSum - expected) / expected
let bw = Double(bytes) / avgMs / 1e6

print(String(format: "GPU sum:      %.0f", gpuSum))
print(String(format: "Expected:     %.0f", expected))
print(String(format: "Rel error:    %.2e", error))
print(String(format: "GPU time:     %.3f ms  (avg over %d runs)", avgMs, ITERS))
print(String(format: "Bandwidth:    %.1f GB/s", bw))
