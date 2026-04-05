import Metal
import Foundation

extension String {
    func leftPad(_ len: Int) -> String {
        count >= len ? self : String(repeating: " ", count: len - count) + self
    }
}

let N        = 1_024 * 1_024
let byteSize = N * MemoryLayout<Float>.size
let halfBytes = N * MemoryLayout<UInt16>.size
let ITERS    = 100

guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal device") }
print("GPU: \(device.name)\n")

let queue   = device.makeCommandQueue()!
let library = try! device.makeLibrary(URL: URL(fileURLWithPath: "default.metallib"))

func makePSO(_ name: String) -> MTLComputePipelineState {
    try! device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}
let psoF1 = makePSO("vector_add")
let psoF4 = makePSO("vector_add_f4")
let psoH4 = makePSO("vector_add_h4")

let fBufA = device.makeBuffer(length: byteSize, options: .storageModeShared)!
let fBufB = device.makeBuffer(length: byteSize, options: .storageModeShared)!
let fBufC = device.makeBuffer(length: byteSize, options: .storageModeShared)!

let ptrA = fBufA.contents().bindMemory(to: Float.self, capacity: N)
let ptrB = fBufB.contents().bindMemory(to: Float.self, capacity: N)
for i in 0..<N { ptrA[i] = 1.0; ptrB[i] = 2.0 }

let hBufA = device.makeBuffer(length: halfBytes, options: .storageModeShared)!
let hBufB = device.makeBuffer(length: halfBytes, options: .storageModeShared)!
let hBufC = device.makeBuffer(length: halfBytes, options: .storageModeShared)!

let hptrA = hBufA.contents().bindMemory(to: UInt16.self, capacity: N)
let hptrB = hBufB.contents().bindMemory(to: UInt16.self, capacity: N)
for i in 0..<N { hptrA[i] = 0x3C00; hptrB[i] = 0x4000 }

func benchmark(label: String, pso: MTLComputePipelineState,
               buffers: [MTLBuffer], gridWidth: Int, bytesTransferred: Int) -> Double {
    func encode() -> MTLCommandBuffer {
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        for (i, buf) in buffers.enumerated() { enc.setBuffer(buf, offset: 0, index: i) }
        enc.dispatchThreads(MTLSize(width: gridWidth, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: pso.maxTotalThreadsPerThreadgroup, height: 1, depth: 1))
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
    let bw = Double(bytesTransferred) / ms / 1e6
    let row = "\(label.padding(toLength: 22, withPad: " ", startingAt: 0))  " +
              "threads: \(String(gridWidth).leftPad(7))  " +
              String(format: "time: %6.3f ms  BW: %5.1f GB/s", ms, bw)
    print(row)
    return bw
}

print(String(repeating: "-", count: 72))
let bwF1 = benchmark(label: "float  (scalar)",   pso: psoF1, buffers: [fBufA, fBufB, fBufC], gridWidth: N, bytesTransferred: 3 * byteSize)
let bwF4 = benchmark(label: "float4 (vec)",      pso: psoF4, buffers: [fBufA, fBufB, fBufC], gridWidth: N / 4, bytesTransferred: 3 * byteSize)
let bwH4 = benchmark(label: "half4  (vec+fp16)", pso: psoH4, buffers: [hBufA, hBufB, hBufC], gridWidth: N / 4, bytesTransferred: 3 * halfBytes)
print(String(repeating: "-", count: 72))
print(String(format: "float4 vs float:  %.2fx", bwF4 / bwF1))
print(String(format: "half4  vs float4: %.2fx", bwH4 / bwF4))

let hptrC = hBufC.contents().bindMemory(to: UInt16.self, capacity: N)
var ok = true
for i in 0..<N { if hptrC[i] != 0x4200 { ok = false; break } }
print(ok ? "\nhalf4 result: correct" : "\nhalf4 result: WRONG")
