import NNC
import XCTest

final class OpsTests: XCTestCase {

  func testDivision() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2], .CPU, .NC(2, 1)))
    let a1 = dynamicGraph.variable(Tensor<Float32>([3.3, 4.4], .CPU, .NC(2, 1)))
    let a2 = a0 ./ a1
    XCTAssertEqual(a2.rawValue.shape, [2, 1])
    XCTAssertEqual(a2.rawValue[0, 0], 1.1 / 3.3, accuracy: 1e-5)
    XCTAssertEqual(a2.rawValue[1, 0], 2.2 / 4.4, accuracy: 1e-5)
  }

  func testScalarDivision1() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2], .CPU, .NC(2, 1)))
    let a1 = 0.5 / a0
    XCTAssertEqual(a1.rawValue.shape, [2, 1])
    XCTAssertEqual(a1.rawValue[0, 0], 0.5 / 1.1, accuracy: 1e-5)
    XCTAssertEqual(a1.rawValue[1, 0], 0.5 / 2.2, accuracy: 1e-5)
  }

  func testScalarDivision2() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2], .CPU, .NC(2, 1)))
    let a1 = a0 / 2
    XCTAssertEqual(a1.rawValue.shape, [2, 1])
    XCTAssertEqual(a1.rawValue[0, 0], 1.1 / 2, accuracy: 1e-5)
    XCTAssertEqual(a1.rawValue[1, 0], 2.2 / 2, accuracy: 1e-5)
  }

  func testReduceSum() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2, 3.3, 4.4], .CPU, .NC(2, 2)))
    let a1 = a0.reduced(.sum, axis: [1])
    XCTAssertEqual(a1.rawValue.shape, [2, 1])
    XCTAssertEqual(a1.rawValue[0, 0], 1.1 + 2.2)
    XCTAssertEqual(a1.rawValue[1, 0], 3.3 + 4.4)
  }

  func testReduceMean() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2, 3.3, 4.4], .CPU, .NC(2, 2)))
    let a1 = a0.reduced(.mean, axis: [1])
    XCTAssertEqual(a1.rawValue.shape, [2, 1])
    XCTAssertEqual(a1.rawValue[0, 0], (1.1 + 2.2) / 2)
    XCTAssertEqual(a1.rawValue[1, 0], (3.3 + 4.4) / 2)
  }

  func testReduceMax() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2, 3.3, 4.4], .CPU, .NC(2, 2)))
    let a1 = a0.reduced(.max, axis: [0])
    XCTAssertEqual(a1.rawValue.shape, [1, 2])
    XCTAssertEqual(a1.rawValue[0, 0], 3.3)
    XCTAssertEqual(a1.rawValue[0, 1], 4.4)
  }

  func testOpAdd() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2, 3.3, 4.4], .CPU, .NC(2, 2)))
    let a1 = 2.2 + a0
    XCTAssertEqual(a1.rawValue.shape, [2, 2])
    XCTAssertEqual(a1.rawValue[0, 0], 1.1 + 2.2)
    XCTAssertEqual(a1.rawValue[0, 1], 2.2 + 2.2)
    XCTAssertEqual(a1.rawValue[1, 0], 3.3 + 2.2)
    XCTAssertEqual(a1.rawValue[1, 1], 4.4 + 2.2)
    let a2 = a0 + 1.1
    XCTAssertEqual(a2.rawValue.shape, [2, 2])
    XCTAssertEqual(a2.rawValue[0, 0], 1.1 + 1.1)
    XCTAssertEqual(a2.rawValue[0, 1], 2.2 + 1.1)
    XCTAssertEqual(a2.rawValue[1, 0], 3.3 + 1.1)
    XCTAssertEqual(a2.rawValue[1, 1], 4.4 + 1.1)
    let a3 = 1.1 - a0
    XCTAssertEqual(a3.rawValue.shape, [2, 2])
    XCTAssertEqual(a3.rawValue[0, 0], 1.1 - 1.1)
    XCTAssertEqual(a3.rawValue[0, 1], 1.1 - 2.2)
    XCTAssertEqual(a3.rawValue[1, 0], 1.1 - 3.3)
    XCTAssertEqual(a3.rawValue[1, 1], 1.1 - 4.4)
    let a4 = a0 - 5
    XCTAssertEqual(a4.rawValue.shape, [2, 2])
    XCTAssertEqual(a4.rawValue[0, 0], 1.1 - 5)
    XCTAssertEqual(a4.rawValue[0, 1], 2.2 - 5)
    XCTAssertEqual(a4.rawValue[1, 0], 3.3 - 5)
    XCTAssertEqual(a4.rawValue[1, 1], 4.4 - 5)
  }

  func testSinCosPow() throws {
    let dynamicGraph = DynamicGraph()
    let pi = Float32.pi
    let a0 = dynamicGraph.variable(Tensor<Float32>([0, pi / 2, pi], .CPU, .C(3)))
    let sinA0 = Functional.sin(a0)
    let cosA0 = Functional.cos(a0)
    let powA0 = Functional.pow(a0, exponent: 2)
    XCTAssertEqual(sinA0.rawValue.shape, [3])
    XCTAssertEqual(cosA0.rawValue.shape, [3])
    XCTAssertEqual(powA0.rawValue.shape, [3])
    XCTAssertEqual(sinA0.rawValue[0], 0, accuracy: 1e-5)
    XCTAssertEqual(sinA0.rawValue[1], 1, accuracy: 1e-5)
    XCTAssertEqual(sinA0.rawValue[2], 0, accuracy: 1e-5)
    XCTAssertEqual(cosA0.rawValue[0], 1, accuracy: 1e-5)
    XCTAssertEqual(cosA0.rawValue[1], 0, accuracy: 1e-5)
    XCTAssertEqual(cosA0.rawValue[2], -1, accuracy: 1e-5)
    XCTAssertEqual(powA0.rawValue[0], 0, accuracy: 1e-5)
    XCTAssertEqual(powA0.rawValue[1], (pi / 2) * (pi / 2), accuracy: 1e-5)
    XCTAssertEqual(powA0.rawValue[2], pi * pi, accuracy: 1e-5)
  }

  func testSinCosPowModel() throws {
    let dynamicGraph = DynamicGraph()
    let input = Input()
    let model = Model([input], [input.sin(), input.cos(), input.pow(2)])
    let pi = Float32.pi
    let a0 = dynamicGraph.variable(Tensor<Float32>([0, pi / 2, pi], .CPU, .C(3)))
    let outputs = model(inputs: a0)
    let sinA0 = DynamicGraph.Tensor<Float32>(outputs[0])
    let cosA0 = DynamicGraph.Tensor<Float32>(outputs[1])
    let powA0 = DynamicGraph.Tensor<Float32>(outputs[2])
    XCTAssertEqual(sinA0.rawValue.shape, [3])
    XCTAssertEqual(cosA0.rawValue.shape, [3])
    XCTAssertEqual(powA0.rawValue.shape, [3])
    XCTAssertEqual(sinA0.rawValue[0], 0, accuracy: 1e-5)
    XCTAssertEqual(sinA0.rawValue[1], 1, accuracy: 1e-5)
    XCTAssertEqual(sinA0.rawValue[2], 0, accuracy: 1e-5)
    XCTAssertEqual(cosA0.rawValue[0], 1, accuracy: 1e-5)
    XCTAssertEqual(cosA0.rawValue[1], 0, accuracy: 1e-5)
    XCTAssertEqual(cosA0.rawValue[2], -1, accuracy: 1e-5)
    XCTAssertEqual(powA0.rawValue[0], 0, accuracy: 1e-5)
    XCTAssertEqual(powA0.rawValue[1], (pi / 2) * (pi / 2), accuracy: 1e-5)
    XCTAssertEqual(powA0.rawValue[2], pi * pi, accuracy: 1e-5)
  }

  func testLog() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1, 2.7182817, 7.389056], .CPU, .C(3)))
    let logA0 = Functional.log(a0)
    XCTAssertEqual(logA0.rawValue.shape, [3])
    XCTAssertEqual(logA0.rawValue[0], 0, accuracy: 1e-5)
    XCTAssertEqual(logA0.rawValue[1], 1, accuracy: 1e-5)
    XCTAssertEqual(logA0.rawValue[2], 2, accuracy: 1e-5)
  }

  func testExpSoftplus() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([-1, 0, 1], .CPU, .C(3)))
    let expA0 = Functional.exp(a0)
    let softplusA0 = Functional.softplus(a0)
    XCTAssertEqual(expA0.rawValue.shape, [3])
    XCTAssertEqual(softplusA0.rawValue.shape, [3])
    XCTAssertEqual(expA0.rawValue[0], 0.36787945, accuracy: 1e-5)
    XCTAssertEqual(expA0.rawValue[1], 1, accuracy: 1e-5)
    XCTAssertEqual(expA0.rawValue[2], 2.7182817, accuracy: 1e-5)
    XCTAssertEqual(softplusA0.rawValue[0], 0.3132617, accuracy: 1e-5)
    XCTAssertEqual(softplusA0.rawValue[1], 0.6931472, accuracy: 1e-5)
    XCTAssertEqual(softplusA0.rawValue[2], 1.3132616, accuracy: 1e-5)
  }

  func testLogModel() throws {
    let dynamicGraph = DynamicGraph()
    let input = Input()
    let model = Model([input], [input.log()])
    let a0 = dynamicGraph.variable(Tensor<Float32>([1, 2.7182817, 7.389056], .CPU, .C(3)))
    let logA0 = DynamicGraph.Tensor<Float32>(model(inputs: a0)[0])
    XCTAssertEqual(logA0.rawValue.shape, [3])
    XCTAssertEqual(logA0.rawValue[0], 0, accuracy: 1e-5)
    XCTAssertEqual(logA0.rawValue[1], 1, accuracy: 1e-5)
    XCTAssertEqual(logA0.rawValue[2], 2, accuracy: 1e-5)
  }

  func testExpSoftplusModel() throws {
    let dynamicGraph = DynamicGraph()
    let input = Input()
    let model = Model([input], [input.exp(), input.softplus()])
    let a0 = dynamicGraph.variable(Tensor<Float32>([-1, 0, 1], .CPU, .C(3)))
    let outputs = model(inputs: a0)
    let expA0 = DynamicGraph.Tensor<Float32>(outputs[0])
    let softplusA0 = DynamicGraph.Tensor<Float32>(outputs[1])
    XCTAssertEqual(expA0.rawValue.shape, [3])
    XCTAssertEqual(softplusA0.rawValue.shape, [3])
    XCTAssertEqual(expA0.rawValue[0], 0.36787945, accuracy: 1e-5)
    XCTAssertEqual(expA0.rawValue[1], 1, accuracy: 1e-5)
    XCTAssertEqual(expA0.rawValue[2], 2.7182817, accuracy: 1e-5)
    XCTAssertEqual(softplusA0.rawValue[0], 0.3132617, accuracy: 1e-5)
    XCTAssertEqual(softplusA0.rawValue[1], 0.6931472, accuracy: 1e-5)
    XCTAssertEqual(softplusA0.rawValue[2], 1.3132616, accuracy: 1e-5)
  }

  func testOpChunked() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2, 3.3, 4.4], .CPU, .NC(2, 2)))
    let b = a0.chunked(2)
    XCTAssertEqual(b[0].rawValue[0, 0], 1.1)
    XCTAssertEqual(b[0].rawValue[0, 1], 2.2)
    XCTAssertEqual(b[1].rawValue[0, 0], 3.3)
    XCTAssertEqual(b[1].rawValue[0, 1], 4.4)
  }

  func testOpChunkedGroup() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2, 3.3, 4.4], .CPU, .NC(2, 2)))
    let a1 = dynamicGraph.variable(Tensor<Float32>([1.2, 2.4, 3.6, 4.8], .CPU, .NC(2, 2)))
    let a = DynamicGraph.Group(a0, a1)
    let b = a.chunked(2)
    XCTAssertEqual(b[0][0].rawValue[0, 0], 1.1)
    XCTAssertEqual(b[0][0].rawValue[0, 1], 2.2)
    XCTAssertEqual(b[1][0].rawValue[0, 0], 3.3)
    XCTAssertEqual(b[1][0].rawValue[0, 1], 4.4)
    XCTAssertEqual(b[0][1].rawValue[0, 0], 1.2)
    XCTAssertEqual(b[0][1].rawValue[0, 1], 2.4)
    XCTAssertEqual(b[1][1].rawValue[0, 0], 3.6)
    XCTAssertEqual(b[1][1].rawValue[0, 1], 4.8)
  }

  func testReduceSumModel() throws {
    let dynamicGraph = DynamicGraph()
    let input = Input()
    let model = Model([input], [input.reduced(.sum, axis: [1])])
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2, 3.3, 4.4], .CPU, .NC(2, 2)))
    let a1 = DynamicGraph.Tensor<Float32>(model(inputs: a0)[0])
    XCTAssertEqual(a1.rawValue.shape, [2, 1])
    XCTAssertEqual(a1.rawValue[0, 0], 1.1 + 2.2)
    XCTAssertEqual(a1.rawValue[1, 0], 3.3 + 4.4)
  }

  func testReduceMeanModel() throws {
    let dynamicGraph = DynamicGraph()
    let input = Input()
    let model = Model([input], [input.reduced(.mean, axis: [1])])
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2, 3.3, 4.4], .CPU, .NC(2, 2)))
    let a1 = DynamicGraph.Tensor<Float32>(model(inputs: a0)[0])
    XCTAssertEqual(a1.rawValue.shape, [2, 1])
    XCTAssertEqual(a1.rawValue[0, 0], (1.1 + 2.2) / 2)
    XCTAssertEqual(a1.rawValue[1, 0], (3.3 + 4.4) / 2)
  }

  func testReduceMaxModel() throws {
    let dynamicGraph = DynamicGraph()
    let input = Input()
    let model = Model([input], [input.reduced(.max, axis: [0])])
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 2.2, 3.3, 4.4], .CPU, .NC(2, 2)))
    let a1 = DynamicGraph.Tensor<Float32>(model(inputs: a0)[0])
    XCTAssertEqual(a1.rawValue.shape, [1, 2])
    XCTAssertEqual(a1.rawValue[0, 0], 3.3)
    XCTAssertEqual(a1.rawValue[0, 1], 4.4)
  }

  func testMinModel() throws {
    let dynamicGraph = DynamicGraph()
    let i0 = Input()
    let i1 = Input()
    let model = Model([i0, i1], [Functional.min(i0, i1)])
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 4.4], .CPU, .NC(2, 1)))
    let a1 = dynamicGraph.variable(Tensor<Float32>([2.2, 3.3], .CPU, .NC(2, 1)))
    let a2 = DynamicGraph.Tensor<Float32>(model(inputs: a0, a1)[0])
    XCTAssertEqual(a2.rawValue.shape, [2, 1])
    XCTAssertEqual(a2.rawValue[0, 0], 1.1)
    XCTAssertEqual(a2.rawValue[1, 0], 3.3)
  }

  func testMaxModel() throws {
    let dynamicGraph = DynamicGraph()
    let i0 = Input()
    let i1 = Input()
    let model = Model([i0, i1], [Functional.max(i0, i1)])
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 4.4], .CPU, .NC(2, 1)))
    let a1 = dynamicGraph.variable(Tensor<Float32>([2.2, 3.3], .CPU, .NC(2, 1)))
    let a2 = DynamicGraph.Tensor<Float32>(model(inputs: a0, a1)[0])
    XCTAssertEqual(a2.rawValue.shape, [2, 1])
    XCTAssertEqual(a2.rawValue[0, 0], 2.2)
    XCTAssertEqual(a2.rawValue[1, 0], 4.4)
  }

  func testConcatModel() throws {
    let dynamicGraph = DynamicGraph()
    let i0 = Input()
    let i1 = Input()
    let model = Model([i0, i1], [Functional.concat(axis: 1, i0, i1)])
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 4.4], .CPU, .NC(2, 1)))
    let a1 = dynamicGraph.variable(Tensor<Float32>([2.2, 3.3], .CPU, .NC(2, 1)))
    let a2 = DynamicGraph.Tensor<Float32>(model(inputs: a0, a1)[0])
    XCTAssertEqual(a2.rawValue.shape, [2, 2])
    XCTAssertEqual(a2.rawValue[0, 0], 1.1)
    XCTAssertEqual(a2.rawValue[1, 0], 4.4)
    XCTAssertEqual(a2.rawValue[0, 1], 2.2)
    XCTAssertEqual(a2.rawValue[1, 1], 3.3)
  }

  func testIndexSelectModel() throws {
    let dynamicGraph = DynamicGraph()
    let input = Input()
    let index = Input()
    let model = Model([input, index], [Functional.indexSelect(input: input, index: index)])
    let vectors = dynamicGraph.variable(
      Tensor<Float32>([1, 2, 3, 4, 5, 6, 7, 8], .CPU, .NC(4, 2)))
    let indices = dynamicGraph.variable(Tensor<Int32>([2, 0, 3], .CPU, .C(3)))
    let selected = DynamicGraph.Tensor<Float32>(model(inputs: vectors, indices)[0])
    XCTAssertEqual(selected.rawValue.shape, [3, 2])
    XCTAssertEqual(selected.rawValue[0, 0], 5)
    XCTAssertEqual(selected.rawValue[0, 1], 6)
    XCTAssertEqual(selected.rawValue[1, 0], 1)
    XCTAssertEqual(selected.rawValue[1, 1], 2)
    XCTAssertEqual(selected.rawValue[2, 0], 7)
    XCTAssertEqual(selected.rawValue[2, 1], 8)
  }

  func testSort() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Float32>([1.1, 3.2, 2.3, 4.4], .CPU, .NC(2, 2)))
    let (a1, indices) = a0.sorted(axis: 1, descending: true)
    XCTAssertEqual(a1.rawValue.shape, [2, 2])
    XCTAssertEqual(a1.rawValue[0, 0], 3.2)
    XCTAssertEqual(a1.rawValue[0, 1], 1.1)
    XCTAssertEqual(a1.rawValue[1, 0], 4.4)
    XCTAssertEqual(a1.rawValue[1, 1], 2.3)
    XCTAssertEqual(indices.rawValue[0, 0], 1)
    XCTAssertEqual(indices.rawValue[0, 1], 0)
    XCTAssertEqual(indices.rawValue[1, 0], 1)
    XCTAssertEqual(indices.rawValue[1, 1], 0)
  }

  func testPartition() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(
      Tensor<Float32>([1.1, 3.2, 2.3, 4.4, 4.5, 4.6], .CPU, .NC(2, 3)))
    let (a1, indices) = a0.partitioned(kth: 2, axis: 1, descending: true)
    XCTAssertEqual(a1.rawValue.shape, [2, 2])
    XCTAssertEqual(a1.rawValue[0, 0], 3.2)
    XCTAssertEqual(a1.rawValue[0, 1], 2.3)
    XCTAssertEqual(a1.rawValue[1, 0], 4.6)
    XCTAssertEqual(a1.rawValue[1, 1], 4.5)
    XCTAssertEqual(indices.rawValue[0, 0], 1)
    XCTAssertEqual(indices.rawValue[0, 1], 2)
    XCTAssertEqual(indices.rawValue[1, 0], 2)
    XCTAssertEqual(indices.rawValue[1, 1], 1)
  }

  func testUniqueConsecutive() throws {
    let dynamicGraph = DynamicGraph()
    let a0 = dynamicGraph.variable(Tensor<Int32>([2, 2, 1, 3, 3, 3], .CPU, .C(6)))
    let (a1, counts) = a0.uniqueConsecutive(count: 3)
    XCTAssertEqual(a1.rawValue.shape, [3])
    XCTAssertEqual(a1.rawValue[0], 2)
    XCTAssertEqual(a1.rawValue[1], 1)
    XCTAssertEqual(a1.rawValue[2], 3)
    XCTAssertEqual(counts.rawValue[0], 2)
    XCTAssertEqual(counts.rawValue[1], 1)
    XCTAssertEqual(counts.rawValue[2], 3)
  }

  func testScatterAddAddendAndGate() throws {
    let graph = DynamicGraph()
    let rows = graph.variable(Tensor<Float32>([1, 2, 3, 4, 5, 6], .CPU, .NC(3, 2)))
    let index = graph.variable(Tensor<Int32>([1, 0, 1], .CPU, .C(3)))
    let addend = graph.variable(Tensor<Float32>([10, 20, 30, 40], .CPU, .NC(2, 2)))
    let gate = graph.variable(Tensor<Float32>([0, Float32(log(3.0))], .CPU, .C(2)))
    // The scattered sum is [[3, 4], [6, 8]], and the gate weighs the addend's rows by 1/2 and 3/4.
    let expected: [[Float32]] = [[3, 4, 6, 8], [13, 24, 36, 48], [8, 14, 28.5, 38]]
    for (i, inputCount) in [2, 3, 4].enumerated() {
      let inputs = (0..<inputCount).map { _ in Input() }
      let model = Model(
        inputs,
        [
          Functional.scatterAdd(
            count: 2, inputs[0], index: inputs[1], addend: inputCount > 2 ? inputs[2] : nil,
            gate: inputCount > 3 ? inputs[3] : nil)
        ])
      let rest: [DynamicGraph_Any] = Array([index, addend, gate][0..<(inputCount - 1)])
      let modelOutput = DynamicGraph.Tensor<Float32>(model(inputs: rows, rest)[0]).rawValue
      let output = Functional.scatterAdd(
        count: 2, input: rows, index: index, addend: inputCount > 2 ? addend : nil,
        gate: inputCount > 3 ? gate : nil
      ).rawValue
      XCTAssertEqual(modelOutput.shape, [2, 2])
      XCTAssertEqual(output.shape, [2, 2])
      for j in 0..<4 {
        XCTAssertEqual(modelOutput[j / 2, j % 2], expected[i][j], accuracy: 1e-5)
        XCTAssertEqual(output[j / 2, j % 2], expected[i][j], accuracy: 1e-5)
      }
    }
  }

  static let allTests = [
    ("testDivision", testDivision),
    ("testScalarDivision1", testScalarDivision1),
    ("testScalarDivision2", testScalarDivision2),
    ("testReduceSum", testReduceSum),
    ("testReduceMean", testReduceMean),
    ("testReduceMax", testReduceMax),
    ("testOpAdd", testOpAdd),
    ("testSinCosPow", testSinCosPow),
    ("testSinCosPowModel", testSinCosPowModel),
    ("testLog", testLog),
    ("testLogModel", testLogModel),
    ("testOpChunked", testOpChunked),
    ("testOpChunkedGroup", testOpChunkedGroup),
    ("testReduceSumModel", testReduceSumModel),
    ("testReduceMeanModel", testReduceMeanModel),
    ("testReduceMaxModel", testReduceMaxModel),
    ("testMinModel", testMinModel),
    ("testMaxModel", testMaxModel),
    ("testConcatModel", testConcatModel),
    ("testSort", testSort),
    ("testPartition", testPartition),
    ("testUniqueConsecutive", testUniqueConsecutive),
    ("testScatterAddAddendAndGate", testScatterAddAddendAndGate),
  ]
}
