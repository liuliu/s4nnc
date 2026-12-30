#if canImport(C_nnc)
import C_nnc
#elseif canImport(C_swiftpm_nnc)
import C_swiftpm_nnc
#endif
import Foundation
import NNC
import XCTest

final class ModelTests: XCTestCase {

  func testScaledDotProductArgPartitionCandidatePool() {
    let graph = DynamicGraph()
    let query = graph.variable(Tensor<Float>([1], .CPU, .HWC(1, 1, 1)))
    let keys = graph.variable(Tensor<Float>([5, 9, 8, 1, 3, 100], .CPU, .NC(6, 1)))
    let headWeights = graph.variable(Tensor<Float>([1], .CPU, .NC(1, 1)))
    graph.withNoGrad {
      // Only rows 0...4 are visible; row 5 must be excluded despite its score.
      let ordinary = ScaledDotProductArgPartition(
        kth: 3, scale: 1, isCausal: true, compressionRatio: 1, queryOffset: 4)
      let ordinaryOutputs = ordinary(inputs: query, keys, headWeights)
      XCTAssertEqual(ordinaryOutputs.count, 1)
      let ranked = DynamicGraph.Tensor<Int32>(ordinaryOutputs[0]).rawValue
      XCTAssertEqual((0..<3).map { ranked[0, $0] }, [1, 2, 0])

      let sorted = ScaledDotProductArgPartition(
        kth: 3, scale: 1, isCausal: true, compressionRatio: 1, queryOffset: 4,
        sortIndices: true)
      let sortedRows = DynamicGraph.Tensor<Int32>(sorted(inputs: query, keys, headWeights)[0])
        .rawValue
      XCTAssertEqual((0..<3).map { sortedRows[0, $0] }, [0, 1, 2])

      for count in [1, 4] {
        let producer = ScaledDotProductArgPartition(
          kth: 3, scale: 1, isCausal: true, compressionRatio: 1, queryOffset: 4,
          sortIndices: true, candidatePool: .produce(size: 2, count: count))
        let produced = producer(inputs: query, keys, headWeights)
        XCTAssertEqual(produced.count, 2)
        let rows = DynamicGraph.Tensor<Int32>(produced[0]).rawValue
        let pool = DynamicGraph.Tensor<Int32>(produced[1])
        XCTAssertEqual((0..<3).map { rows[0, $0] }, [0, 1, 2])
        XCTAssertEqual(pool.shape[0], 1)
        XCTAssertEqual(pool.shape[1], count)
        // A one-block pool includes the newest visible block, even though the
        // producer's selected rows all belong to other blocks.
        let expectedPool: [Int32] = count == 1 ? [2] : [0, 1, 2, -1]
        let poolValues = pool.rawValue
        XCTAssertEqual((0..<count).map { poolValues[0, $0] }, expectedPool)

        let consumer = ScaledDotProductArgPartition(
          kth: 3, scale: 1, isCausal: true, compressionRatio: 1, queryOffset: 4,
          sortIndices: true, candidatePool: .consume(size: 2, count: count))
        let consumed = consumer(inputs: query, keys, headWeights, pool)
        XCTAssertEqual(consumed.count, 1)
        let selected = DynamicGraph.Tensor<Int32>(consumed[0]).rawValue
        let expectedRows: [Int32] = count == 1 ? [4, -1, -1] : [0, 1, 2]
        XCTAssertEqual((0..<3).map { selected[0, $0] }, expectedRows)
      }
    }
  }

  func testModel() throws {
    let dynamicGraph = DynamicGraph()

    func MulAdd() -> Model {
      let i0 = Input()
      let i1 = Input()
      let i2 = i0 .* i1
      let i3 = Input()
      let i4 = i2 - i3
      return Model([i0, i1, i3], [i4])
    }

    let muladd = MulAdd()
    let tv0 = dynamicGraph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = dynamicGraph.variable(Tensor<Float32>([2.2], .CPU, .C(1)))
    let tv2 = dynamicGraph.variable(Tensor<Float32>([0.2], .CPU, .C(1)))
    let tv3 = DynamicGraph.Tensor<Float32>(muladd(inputs: tv0, tv1, tv2)[0])
    XCTAssertEqual(tv3.rawValue[0], 1.1 * 2.2 - 0.2, accuracy: 1e-5)
  }

  func testFunctionalAddModel() throws {
    let dynamicGraph = DynamicGraph()

    func AddModel() -> Model {
      let i0 = Input()
      let i1 = Input()
      let i2 = Functional.add(left: i0, right: i1, leftScalar: 2, rightScalar: -1)
      return Model([i0, i1], [i2])
    }

    let addModel = AddModel()
    let tv0 = dynamicGraph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = dynamicGraph.variable(Tensor<Float32>([2.2], .CPU, .C(1)))
    let tv2 = DynamicGraph.Tensor<Float32>(addModel(inputs: tv0, tv1)[0])
    XCTAssertEqual(tv2.rawValue[0], 1.1 * 2 - 2.2, accuracy: 1e-5)
  }

  func testConvolutionTransposeModel() throws {
    let dynamicGraph = DynamicGraph()

    let convTranspose = ConvolutionTranspose(groups: 1, filters: 2, filterSize: [3, 3])
    let tv0 = dynamicGraph.variable(Tensor<Float32>([1.1], .CPU, .NHWC(1, 2, 2, 3)))
    let tv1 = convTranspose(tv0)
    XCTAssertEqual(tv1.shape[0], 1)
    XCTAssertEqual(tv1.shape[1], 4)
    XCTAssertEqual(tv1.shape[2], 4)
    XCTAssertEqual(tv1.shape[3], 2)
  }

  func testModelBuilder() throws {
    let dynamicGraph = DynamicGraph()

    let builder = ModelBuilder { inputs in
      let i0 = Input()
      let i1 = Input()
      let i2 = i0 .* i1
      return Model([i0, i1], [i2])
    }

    let b0 = dynamicGraph.variable(Tensor<Float32>([1.2], .CPU, .C(1)))
    let b1 = dynamicGraph.constant(Tensor<Float32>([2.2], .CPU, .C(1)))
    let b2 = DynamicGraph.Tensor<Float32>(builder(inputs: b0, b1)[0])
    XCTAssertEqual(b2.rawValue[0], 1.2 * 2.2, accuracy: 1e-5)

    let b3 = dynamicGraph.variable(Tensor<Float32>([1.2, 2.2], .CPU, .C(2)))
    let b4 = dynamicGraph.constant(Tensor<Float32>([2.2, 3.3], .CPU, .C(2)))
    let b5 = DynamicGraph.Tensor<Float32>(builder(inputs: b3, b4)[0])
    XCTAssertEqual(b5.rawValue[0], 1.2 * 2.2, accuracy: 1e-5)
    XCTAssertEqual(b5.rawValue[1], 2.2 * 3.3, accuracy: 1e-5)
  }

  func testSequential() throws {
    let dynamicGraph = DynamicGraph()

    @Sequential
    func MulAdd() -> Model {
      Dense(count: 1)
      ReLU()
    }

    let muladd = MulAdd()
    let tv0 = dynamicGraph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = dynamicGraph.variable(Tensor<Float32>([-2.2], .CPU, .C(1)))
    let _ = DynamicGraph.Tensor<Float32>(muladd(inputs: tv0)[0])
    muladd.parameters.clamp(1...1)
    let tv2 = DynamicGraph.Tensor<Float32>(muladd(inputs: tv0)[0])
    let tv3 = DynamicGraph.Tensor<Float32>(muladd(inputs: tv1)[0])
    XCTAssertEqual(tv2.rawValue[0], 2.1, accuracy: 1e-5)
    XCTAssertEqual(tv3.rawValue[0], 0, accuracy: 1e-5)
  }

  func testReplicated() throws {
    let dynamicGraph = DynamicGraph()

    let relu = ReLU().replicated(2)
    let tv0 = dynamicGraph.variable(Tensor<Float32>([-1.1], .CPU, .C(1)))
    let tv1 = dynamicGraph.variable(Tensor<Float32>([2.2], .CPU, .C(1)))
    let outputs = relu(inputs: tv0, tv1)
    XCTAssertEqual(outputs.count, 2)
    let tv2 = DynamicGraph.Tensor<Float32>(outputs[0])
    let tv3 = DynamicGraph.Tensor<Float32>(outputs[1])
    XCTAssertEqual(tv2.rawValue[0], 0, accuracy: 1e-5)
    XCTAssertEqual(tv3.rawValue[0], 2.2, accuracy: 1e-5)
  }

  func testModelWithScalar() throws {
    let dynamicGraph = DynamicGraph()

    let tv0 = dynamicGraph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = dynamicGraph.variable(Tensor<Float32>([2.2], .CPU, .C(1)))

    func MulAdd1() -> Model {
      let i0 = Input()
      let i1 = Input()
      let i2 = i0 .* i1
      let i3 = i2 + 1.2
      return Model([i0, i1], [i3])
    }
    let muladd1 = MulAdd1()
    let tv31 = DynamicGraph.Tensor<Float32>(muladd1(inputs: tv0, tv1)[0])
    XCTAssertEqual(tv31.rawValue[0], 1.1 * 2.2 + 1.2, accuracy: 1e-5)

    func MulAdd2() -> Model {
      let i0 = Input()
      let i1 = Input()
      let i2 = i0 .* i1
      let i3 = i2 - 1.2
      return Model([i0, i1], [i3])
    }
    let muladd2 = MulAdd2()
    let tv32 = DynamicGraph.Tensor<Float32>(muladd2(inputs: tv0, tv1)[0])
    XCTAssertEqual(tv32.rawValue[0], 1.1 * 2.2 - 1.2, accuracy: 1e-5)

    func MulAdd3() -> Model {
      let i0 = Input()
      let i1 = Input()
      let i2 = i0 .* i1
      let i3 = 2.2 + i2
      return Model([i0, i1], [i3])
    }
    let muladd3 = MulAdd3()
    let tv33 = DynamicGraph.Tensor<Float32>(muladd3(inputs: tv0, tv1)[0])
    XCTAssertEqual(tv33.rawValue[0], 1.1 * 2.2 + 2.2, accuracy: 1e-5)

    func MulAdd4() -> Model {
      let i0 = Input()
      let i1 = Input()
      let i2 = i0 .* i1
      let i3 = 1.2 - i2
      return Model([i0, i1], [i3])
    }
    let muladd4 = MulAdd4()
    let tv34 = DynamicGraph.Tensor<Float32>(muladd4(inputs: tv0, tv1)[0])
    XCTAssertEqual(tv34.rawValue[0], 1.2 - 1.1 * 2.2, accuracy: 1e-5)
  }

  func testModelWithParameter() throws {
    let dynamicGraph = DynamicGraph()

    let tv0 = dynamicGraph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = dynamicGraph.variable(Tensor<Float32>([2.2], .CPU, .C(1)))

    func MulAdd() -> (Model, Model) {
      let i0 = Input()
      let i1 = Input()
      let i2 = i0 .* i1
      let param = Parameter<Float32>(.CPU, .C(1))
      let i3 = i2 + param
      return (param, Model([i0, i1], [i3]))
    }
    let (param, muladd) = MulAdd()
    muladd.compile(inputs: tv0, tv1)
    param.weight.copy(from: Tensor<Float32>([3.1], .CPU, .C(1)))
    let tv3 = DynamicGraph.Tensor<Float32>(muladd(inputs: tv0, tv1)[0])
    XCTAssertEqual(tv3.rawValue[0], 1.1 * 2.2 + 3.1, accuracy: 1e-5)
  }

  func testModelDiv() throws {
    let dynamicGraph = DynamicGraph()

    func DivRec() -> Model {
      let i0 = Input()
      let i1 = Input()
      let i2 = i0 ./ i1
      let i3 = Input()
      let i4 = 0.5 / i3
      return Model([i0, i1, i3], [i2, i4])
    }

    let div = DivRec()
    let tv0 = dynamicGraph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = dynamicGraph.variable(Tensor<Float32>([2.2], .CPU, .C(1)))
    let tv2 = dynamicGraph.variable(Tensor<Float32>([0.2], .CPU, .C(1)))
    let tv3s = div(inputs: tv0, tv1, tv2).map { $0.as(of: Float32.self) }
    XCTAssertEqual(tv3s[0].rawValue[0], 1.1 / 2.2, accuracy: 1e-5)
    XCTAssertEqual(tv3s[1].rawValue[0], 0.5 / 0.2, accuracy: 1e-5)
  }

  func testSoftmaxModel() throws {
    let graph = DynamicGraph()
    let softmax = Softmax()
    let input = graph.variable(Tensor<Float32>([1.0, 2.0, 3.0], .CPU, .C(3)))
    let output = DynamicGraph.Tensor<Float32>(softmax(inputs: input)[0])
    let e0 = exp(1.0)
    let e1 = exp(2.0)
    let e2 = exp(3.0)
    let sum = e0 + e1 + e2
    XCTAssertEqual(output.rawValue[0], Float32(e0 / sum), accuracy: 1e-5)
    XCTAssertEqual(output.rawValue[1], Float32(e1 / sum), accuracy: 1e-5)
    XCTAssertEqual(output.rawValue[2], Float32(e2 / sum), accuracy: 1e-5)
  }

  func testGumbelArgmaxModel() throws {
    let graph = DynamicGraph()
    let input = graph.variable(Tensor<Float32>([1.0, 5.0, 2.0], .CPU, .NC(1, 3)))

    let direct = GumbelArgmax(axis: 1, scale: 0)(input)
    XCTAssertEqual(direct.rawValue[0, 0], 1)

    let modelInput = Input()
    let model = Model([modelInput], [modelInput.gumbelArgmax(axis: 1, scale: 0)])
    let output = DynamicGraph.Tensor<Int32>(model(inputs: input)[0])
    XCTAssertEqual(output.rawValue[0, 0], 1)
  }

  func testLeakyReLUModel() throws {
    let graph = DynamicGraph()
    let model = LeakyReLU(negativeSlope: 0.1)
    let input = graph.variable(Tensor<Float32>([1.0, -2.0], .CPU, .C(2)))
    let output = DynamicGraph.Tensor<Float32>(model(inputs: input)[0])
    XCTAssertEqual(output.rawValue[0], 1.0, accuracy: 1e-5)
    XCTAssertEqual(output.rawValue[1], -0.2, accuracy: 1e-5)
  }

  func testTanhSquaredReLU() {
    let graph = DynamicGraph()
    let values: [Float] = [-4, 0, 1, 8]
    let x = graph.variable(Tensor<Float>(values, .CPU, .NC(1, 4)))
    let input = Input()
    let model = Model([input], [input.tanhSquaredReLU(softCap: 2)])
    let outputs = [
      TanhSquaredReLU(softCap: 2)(x),
      Functional.tanhSquaredReLU(x, softCap: 2),
      DynamicGraph.Tensor<Float>(model(inputs: x)[0]),
    ]
    for output in outputs {
      for i in values.indices {
        let y = 2 * tanh(max(0, values[i]) / 2)
        XCTAssertEqual(output.rawValue[0, i], y * y, accuracy: 1e-5)
      }
    }
  }

  func testRMSNormAfterGate() {
    let graph = DynamicGraph()
    let values: [Float] = [1, -3, 2, -1]
    let gates: [Float] = [1, -2, 2, 3]
    let x = graph.variable(Tensor<Float>(values, .CPU, .NHWC(1, 1, 2, 2)))
    let gate = graph.variable(Tensor<Float>(gates, .CPU, .NHWC(1, 1, 2, 2)))
    let scale: [Float] = [0.5, 1.5, -1, 2]
    let norm = RMSNormAfterGate(epsilon: 1e-5, axis: [3], scaleAxis: [2, 3])
    norm.compile(inputs: x, gate)
    norm.parameters.copy(from: Tensor<Float>(scale, .CPU, .NHWC(1, 1, 2, 2)))
    let scaled = norm(x, gate).rawValue
    let plain = RMSNormAfterGate(epsilon: 1e-5, axis: [3], scaleAxis: [])(x, gate).rawValue
    let gated = values.indices.map { i in values[i] * gates[i] / (1 + exp(-gates[i])) }
    for head in 0..<2 {
      let a = gated[head * 2]
      let b = gated[head * 2 + 1]
      let rms = sqrt((a * a + b * b) / 2 + 1e-5)
      for j in 0..<2 {
        let i = head * 2 + j
        XCTAssertEqual(plain[0, 0, head, j], gated[i] / rms, accuracy: 1e-5)
        XCTAssertEqual(scaled[0, 0, head, j], gated[i] * scale[i] / rms, accuracy: 1e-5)
      }
    }
  }

  func testHyperConnectionReadNormed() {
    let graph = DynamicGraph()
    let x = graph.variable(Tensor<Float>([1, 3, 2, 2, 2, 1, 1, 6], .CPU, .HWC(2, 2, 2)))
    let weights = graph.variable(Tensor<Float>([2, -1], .CPU, .C(2)))
    // The same two stream weights collapse the rows to [0, 4] and [3, -4].
    for type in [DataType.Float32, .Float16] {
      let read = HyperConnectionReadNormed(epsilon: 1e-5, outputDataType: type)
      read.compile(inputs: x, weights)
      read.parameters.copy(from: Tensor<Float>([0.5, -2], .CPU, .WC(1, 2)))
      let y = read(inputs: x, weights)[0]
      let actual: Tensor<Float>
      if type == .Float16 {
        actual = Tensor<Float>(from: y.as(of: Float16.self).rawValue)
      } else {
        actual = y.as(of: Float.self).rawValue
      }
      XCTAssertEqual(Array(actual.shape), [2, 2])
      let tolerance: Float = type == .Float16 ? 2e-3 : 1e-5
      XCTAssertEqual(actual[0, 0], 0, accuracy: tolerance)
      XCTAssertEqual(actual[0, 1], -8 / sqrt(8 + 1e-5), accuracy: tolerance)
      XCTAssertEqual(actual[1, 0], 1.5 / sqrt(12.5 + 1e-5), accuracy: tolerance)
      XCTAssertEqual(actual[1, 1], 8 / sqrt(12.5 + 1e-5), accuracy: tolerance)
    }
  }

  func testGatedDeltaProduct() {
    let graph = DynamicGraph()
    let q = graph.variable(Tensor<Float>([2, 1], .CPU, .NHWC(1, 2, 1, 1)))
    let k = graph.variable(Tensor<Float>([1, 1, 1, 1, 1, 1], .CPU, .NHWC(1, 2, 3, 1)))
    let v = graph.variable(Tensor<Float>([2, 5, 8, 0.5, 3, 6], .CPU, .NHWC(1, 2, 3, 1)))
    let gates = graph.variable(Tensor<Float>([0, 0, 0, -1, 0, 0, 0, -1], .CPU, .NHWC(1, 2, 4, 1)))
    let state = graph.variable(Tensor<Float>([16], .CPU, .NHWC(1, 1, 1, 1)))
    let bias = graph.variable(Tensor<Float>([1], .CPU, .C(1)))
    let scale = graph.variable(Tensor<Float>([2], .CPU, .C(1)))
    let delta = GatedDelta(
      logDecay: true, stateCheckpointCount: 1, sigmoidBeta: true, softplusGate: true)
    let result = delta(
      queries: q, keys: k, values: v, packedGates: gates, state: state, gateBias: bias,
      gateScale: scale)
    // Decay by 1/4 once per token, then average with each of its three values.
    // The states after the updates are (3, 4, 6) and (1, 2, 4).
    XCTAssertEqual(result.output.rawValue[0, 0, 0, 0], 12, accuracy: 1e-5)
    XCTAssertEqual(result.output.rawValue[0, 1, 0, 0], 4, accuracy: 1e-5)
    XCTAssertEqual(result.state.rawValue[0, 0, 0, 0], 4, accuracy: 1e-5)
    XCTAssertEqual(result.state.rawValue[0, 1, 0, 0], 6, accuracy: 1e-5)
  }

  func testRMSNormGatedModel() throws {
    let graph = DynamicGraph()
    let input = graph.variable(Tensor<Float32>([1.0, -1.0], .CPU, .NC(1, 2)))
    let gate = graph.variable(Tensor<Float32>([0.0, 2.0], .CPU, .NC(1, 2)))
    let scale = Float32(1 / sqrt(1 + 1e-6))

    let swish = RMSNormGated(epsilon: 1e-6, axis: [1], elementwiseAffine: false)
    let swishOutput = DynamicGraph.Tensor<Float32>(swish(inputs: input, gate)[0])
    XCTAssertEqual(swishOutput.rawValue[0, 0], 0, accuracy: 1e-5)
    XCTAssertEqual(swishOutput.rawValue[0, 1], -scale * 2 / (1 + exp(-2)), accuracy: 1e-5)

    let sigmoid = RMSNormGated(
      epsilon: 1e-6, axis: [1], elementwiseAffine: false, sigmoid: true)
    let sigmoidOutput = DynamicGraph.Tensor<Float32>(sigmoid(inputs: input, gate)[0])
    XCTAssertEqual(sigmoidOutput.rawValue[0, 0], scale * 0.5, accuracy: 1e-5)
    XCTAssertEqual(sigmoidOutput.rawValue[0, 1], -scale / (1 + exp(-2)), accuracy: 1e-5)
  }

  func testModelDebug() throws {
    let dynamicGraph = DynamicGraph()

    var value: Float = 0
    func DivRec() -> Model {
      let i0 = Input()
      let i1 = Input()
      let i2 = i0 ./ i1
      let debugi2 =
        (Debug { tensors, _ in
          let tensor = Tensor<Float>(tensors[0]!)
          value = tensor[0]
        })(i2)
      let i3 = Input()
      let i4 = debugi2 ./ i3
      return Model([i0, i1, i3], [i4])
    }

    let div = DivRec()
    let tv0 = dynamicGraph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = dynamicGraph.variable(Tensor<Float32>([2.2], .CPU, .C(1)))
    let tv2 = dynamicGraph.variable(Tensor<Float32>([0.2], .CPU, .C(1)))
    let tv3s = div(inputs: tv0, tv1, tv2).map { $0.as(of: Float32.self) }
    XCTAssertEqual(tv3s[0].rawValue[0], 0.5 / 0.2, accuracy: 1e-5)
    XCTAssertEqual(value, 0.5, accuracy: 1e-5)
  }

  func testModelScaledDotProductAttention() throws {
    let dynamicGraph = DynamicGraph()
    let q = dynamicGraph.variable(Tensor<Float32>(.CPU, .NHWC(1, 10, 8, 20)))
    let k = dynamicGraph.variable(Tensor<Float32>(.CPU, .NHWC(1, 20, 8, 20)))
    let v = dynamicGraph.variable(Tensor<Float32>(.CPU, .NHWC(1, 20, 8, 30)))
    q.randn()
    k.randn()
    v.randn()
    let scaledDotProductAttention = ScaledDotProductAttention(scale: 1)
    let out = scaledDotProductAttention(queries: q, keys: k, values: v)
    var dot = Functional.matmul(
      left: q.transposed(1, 2), right: k.transposed(1, 2), rightTranspose: (2, 3))
    dot = dot.reshaped(.NC(8 * 10, 20))
    dot.softmax()
    dot = dot.reshaped(.NHWC(1, 8, 10, 20))
    let out2 = (dot * v.transposed(1, 2)).transposed(1, 2)
    for i in 0..<10 {
      for j in 0..<8 {
        for k in 0..<30 {
          XCTAssertEqual(out[0, i, j, k], out2[0, i, j, k], accuracy: 1e-5)
        }
      }
    }
  }

  func testCustomModel() throws {
    let dynamicGraph = DynamicGraph()
    var params = ccv_nnc_tensor_param_t()
    params.type = Int32(CCV_TENSOR_CPU_MEMORY)
    params.datatype = Int32(CCV_32F)
    params.format = Int32(CCV_TENSOR_FORMAT_NHWC)
    params.dim = (80, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    var cmdParams = CmdParamsFactory.factory.newParams()
    cmdParams.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    cmdParams.blas.a = (1.0 / 80, 0, 0)
    let initFirstWeightState = ccv_cnnp_cmd_exec_io_set_by(
      ccv_nnc_cmd(CCV_NNC_RANDOM_NORMAL_FORWARD, nil, cmdParams, 0), ccv_nnc_hint_t(), 0, params)
    params.dim = (80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    cmdParams.blas.a = (0, 0, 0)
    let initFirstBiasState = ccv_cnnp_cmd_exec_io_set_by(
      ccv_nnc_cmd(CCV_NNC_SET_FORWARD, nil, cmdParams, 0), ccv_nnc_hint_t(), 0, params)
    params.dim = (20, 80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    cmdParams.blas.a = (1.0 / 20, 0, 0)
    let initSecondWeightState = ccv_cnnp_cmd_exec_io_set_by(
      ccv_nnc_cmd(CCV_NNC_RANDOM_NORMAL_FORWARD, nil, cmdParams, 0), ccv_nnc_hint_t(), 0, params)
    params.dim = (20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    cmdParams.blas.a = (0, 0, 0)
    let initSecondBiasState = ccv_cnnp_cmd_exec_io_set_by(
      ccv_nnc_cmd(CCV_NNC_SET_FORWARD, nil, cmdParams, 0), ccv_nnc_hint_t(), 0, params)
    let feedForward = CustomModel(
      inputs: [
        .inputOrOutput, .sharedTensorAsTrainable(initFirstWeightState),
        .sharedTensorAsTrainable(initFirstBiasState),
        .sharedTensorAsTrainable(initFirstWeightState),
        .sharedTensorAsTrainable(initFirstBiasState),
        .sharedTensorAsTrainable(initSecondWeightState),
        .sharedTensorAsTrainable(initSecondBiasState),
      ], outputs: [.inputOrOutput], hint: Hint(),
      shapeInference: {
        (
          _: ccv_nnc_cmd_t, inputs: UnsafePointer<ccv_nnc_tensor_param_t>?, _: Int32,
          _: ccv_nnc_hint_t, outputs: UnsafeMutablePointer<ccv_nnc_tensor_param_t>?, _: Int32
        ) -> Void in
        var params = inputs![0]
        params.dim.1 = 20
        outputs![0] = params
      },
      execute: {
        (
          cmd: ccv_nnc_cmd_t, _: ccv_nnc_hint_t, _: Int32,
          inputs: UnsafePointer<UnsafeMutablePointer<ccv_nnc_tensor_t>?>?, inputSize: Int32,
          outputs: UnsafePointer<UnsafeMutablePointer<ccv_nnc_tensor_t>?>?, outputSize: Int32,
          streamContext: OpaquePointer?
        ) -> Int32 in
        if cmd.cmd == UInt32(CCV_NNC_CUSTOM_FORWARD) {
          var denseParams = CmdParamsFactory.factory.newParams()
          denseParams.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          denseParams.blas.transpose_b = (0, 1)
          let gemm = ccv_nnc_cmd(CCV_NNC_GEMM_FORWARD, nil, denseParams, 0)
          var tensorParams = inputs![0]!.pointee.info
          tensorParams.dim = (tensorParams.dim.0, 80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          var fc10 = ccv_nnc_tensor_new(nil, tensorParams, 0)
          var fc11 = ccv_nnc_tensor_new(nil, tensorParams, 0)
          ccv_nnc_cmd_exec(gemm, ccv_nnc_hint_t(), 0, inputs, 3, &fc10, 1, streamContext)
          ccv_nnc_cmd_exec(
            gemm, ccv_nnc_hint_t(), 0, [inputs![0], inputs![3], inputs![4]], 3, &fc11, 1,
            streamContext)
          var geluParams = CmdParamsFactory.factory.newParams()
          geluParams.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          geluParams.gelu.tanh = 0
          let gelu = ccv_nnc_cmd(CCV_NNC_GELU_FORWARD, nil, geluParams, 0)
          ccv_nnc_cmd_exec(gelu, ccv_nnc_hint_t(), 0, &fc11, 1, &fc11, 1, streamContext)
          var mulParams = CmdParamsFactory.factory.newParams()
          mulParams.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          mulParams.blas.a = (1, 0, 0)
          let mul = ccv_nnc_cmd(CCV_NNC_MUL_FORWARD, nil, mulParams, 0)
          ccv_nnc_cmd_exec(mul, ccv_nnc_hint_t(), 0, [fc10, fc11], 2, &fc10, 1, streamContext)
          ccv_nnc_tensor_free(fc11)
          ccv_nnc_cmd_exec(
            gemm, ccv_nnc_hint_t(), 0, [fc10, inputs![5], inputs![6]], 3, outputs, 1, streamContext)
          ccv_nnc_tensor_free(fc10)
        } else if cmd.cmd == UInt32(CCV_NNC_CUSTOM_BACKWARD) {
          var denseParams = CmdParamsFactory.factory.newParams()
          denseParams.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          denseParams.blas.transpose_b = (0, 1)
          let gemm = ccv_nnc_cmd(CCV_NNC_GEMM_FORWARD, nil, denseParams, 0)
          var tensorParams = inputs![1]!.pointee.info
          tensorParams.dim = (tensorParams.dim.0, 80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          var fc10 = ccv_nnc_tensor_new(nil, tensorParams, 0)
          var fc11 = ccv_nnc_tensor_new(nil, tensorParams, 0)
          ccv_nnc_cmd_exec(gemm, ccv_nnc_hint_t(), 0, inputs! + 1, 3, &fc10, 1, streamContext)
          ccv_nnc_cmd_exec(
            gemm, ccv_nnc_hint_t(), 0, [inputs![1], inputs![4], inputs![5]], 3, &fc11, 1,
            streamContext)
          var geluParams = CmdParamsFactory.factory.newParams()
          geluParams.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          geluParams.gelu.tanh = 0
          let gelu = ccv_nnc_cmd(CCV_NNC_GELU_FORWARD, nil, geluParams, 0)
          var fc12 = ccv_nnc_tensor_new(nil, tensorParams, 0)
          ccv_nnc_cmd_exec(gelu, ccv_nnc_hint_t(), 0, &fc11, 1, &fc12, 1, streamContext)
          var mulParams = CmdParamsFactory.factory.newParams()
          mulParams.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          mulParams.blas.a = (1, 0, 0)
          var fc2 = ccv_nnc_tensor_new(nil, tensorParams, 0)
          let gemmBack = ccv_nnc_cmd(CCV_NNC_GEMM_BACKWARD, nil, denseParams, 0)
          ccv_nnc_cmd_exec(
            gemmBack, ccv_nnc_hint_t(), 0, [inputs![0], nil, inputs![6], inputs![7]], 4, &fc2, 1,
            streamContext)
          var fc21 = ccv_nnc_tensor_new(nil, tensorParams, 0)
          let mul = ccv_nnc_cmd(CCV_NNC_MUL_FORWARD, nil, mulParams, 0)
          ccv_nnc_cmd_exec(mul, ccv_nnc_hint_t(), 0, [fc10, fc2], 2, &fc21, 1, streamContext)
          ccv_nnc_cmd_exec(mul, ccv_nnc_hint_t(), 0, [fc2, fc12], 2, &fc10, 1, streamContext)
          let geluBack = ccv_nnc_cmd(CCV_NNC_GELU_BACKWARD, nil, geluParams, 0)
          ccv_nnc_cmd_exec(geluBack, ccv_nnc_hint_t(), 0, [fc21, fc11], 2, &fc12, 1, streamContext)
          ccv_nnc_tensor_free(fc11)
          ccv_nnc_tensor_free(fc21)
          tensorParams = inputs![1]!.pointee.info
          var din0 = ccv_nnc_tensor_new(nil, tensorParams, 0)
          ccv_nnc_cmd_exec(
            gemmBack, ccv_nnc_hint_t(), 0, [fc10, nil, inputs![2], inputs![3]], 4, &din0, 1,
            streamContext)
          ccv_nnc_tensor_free(fc10)
          var din1 = ccv_nnc_tensor_new(nil, tensorParams, 0)
          ccv_nnc_cmd_exec(
            gemmBack, ccv_nnc_hint_t(), 0, [fc12, nil, inputs![4], inputs![5]], 4, &din1, 1,
            streamContext)
          ccv_nnc_tensor_free(fc12)
          var sumParams = CmdParamsFactory.factory.newParams()
          sumParams.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          let sum = ccv_nnc_cmd(CCV_NNC_EWSUM_FORWARD, nil, sumParams, 0)
          ccv_nnc_cmd_exec(sum, ccv_nnc_hint_t(), 0, [din0, din1], 2, outputs, 1, streamContext)
          ccv_nnc_tensor_free(din0)
          ccv_nnc_tensor_free(din1)
        }
        return Int32(CCV_NNC_EXEC_SUCCESS)
      })
    let input = dynamicGraph.variable(Tensor<Float32>(.CPU, .NC(4, 20)))
    input.randn()
    let output = feedForward(inputs: input)[0].as(of: Float32.self)

    let (fc10, fc11, fc2, feedForward2) =
      ({ () -> (Model, Model, Model, Model) in
        let x = Input()
        let fc10 = Dense(count: 80)
        let fc11 = Dense(count: 80)
        var out = fc10(x)
        out = out .* GELU()(fc11(x))
        let fc2 = Dense(count: 20)
        out = fc2(out)
        return (fc10, fc11, fc2, Model([x], [out]))
      })()
    feedForward2.compile(inputs: input)
    let tensor = Tensor<Float32>(.CPU, .NC(80, 20))
    feedForward.parameters(for: .index(0)).copy(to: tensor)
    fc10.weight.copy(from: tensor)
    feedForward.parameters(for: .index(2)).copy(to: tensor)
    fc11.weight.copy(from: tensor)
    let tensor2 = Tensor<Float32>(.CPU, .NC(20, 80))
    feedForward.parameters(for: .index(4)).copy(to: tensor2)
    fc2.weight.copy(from: tensor2)
    let output2 = feedForward2(inputs: input)[0].as(of: Float32.self)
    for i in 0..<4 {
      for j in 0..<20 {
        XCTAssertEqual(output[i, j], output2[i, j], accuracy: 1e-5)
      }
    }
    let grad = dynamicGraph.variable(.CPU, .NC(4, 20), of: Float32.self)
    grad.randn()
    output2.grad = grad
    input.requiresGrad = true
    output2.backward(to: input)
    let outGrad2 = input.grad!.as(of: Float32.self)
    output.grad = grad
    input.grad = nil
    output.backward(to: input)
    let outGrad = input.grad!.as(of: Float32.self)
    for i in 0..<4 {
      for j in 0..<20 {
        XCTAssertEqual(outGrad[i, j], outGrad2[i, j], accuracy: 1e-5)
      }
    }
  }

  func testModelShareWeights() {
    let input = Input()
    let linear = Dense(count: 10, noBias: true, name: "linear")
    let down = Dense(count: 2, noBias: true)
    let up = Dense(count: 10, noBias: true)
    let out = linear(input) + up(down(input))
    let final = Model([input], [out])
    let linear2 = Dense(count: 10, noBias: true, name: "linear")
    let graph = DynamicGraph()
    let x = graph.variable(.CPU, .C(4), of: Float.self)
    x[0] = 1
    x[1] = 2
    x[2] = 3
    x[3] = 4
    final.compile(inputs: x)
    let upWeights = graph.variable(.CPU, .NC(10, 2), of: Float.self)
    upWeights.full(0)
    up.parameters.copy(from: upWeights)
    let result0 = final(inputs: x)[0].as(of: Float.self)
    linear2.compile(inputs: x)
    linear2.parameters.share(from: final.parameters) { destName, srcName in
      .continue(destName)
    }
    let result1 = linear2(inputs: x)[0].as(of: Float.self)
    for i in 0..<10 {
      XCTAssertEqual(result0[i], result1[i], accuracy: 1e-5)
    }
  }

  func testPad() {
    let input0 = Input()
    let input1 = Input()
    let out = input0.padded(.zero, begin: [0, 2, 2, 1], end: [0, 1, 2, 0]) + input1
    let final = Model([input0, input1], [out])
    let graph = DynamicGraph()
    let x = graph.variable(.CPU, .NHWC(1, 2, 3, 2), of: Float.self)
    x[0, 0, 0, 0] = 1
    x[0, 0, 0, 1] = 2
    x[0, 0, 1, 0] = 3
    x[0, 0, 1, 1] = 4
    x[0, 0, 2, 0] = 5
    x[0, 0, 2, 1] = 6
    x[0, 1, 0, 0] = 7
    x[0, 1, 0, 1] = 8
    x[0, 1, 1, 0] = 9
    x[0, 1, 1, 1] = 10
    x[0, 1, 2, 0] = 11
    x[0, 1, 2, 1] = 12
    let x1 = graph.variable(.CPU, .NHWC(1, 5, 7, 3), of: Float.self)
    x1.full(-1)
    final.compile(inputs: x, x1)
    let result = final(inputs: x, x1)[0].as(of: Float.self)
    let y0 = graph.variable(.CPU, .NHWC(1, 5, 7, 3), of: Float.self)
    for i in 0..<5 {
      for j in 0..<7 {
        for k in 0..<3 {
          y0[0, i, j, k] = -1
        }
      }
    }
    for i in 0..<2 {
      for j in 0..<3 {
        for k in 0..<2 {
          y0[0, i + 2, j + 2, k + 1] = x[0, i, j, k] - 1
        }
      }
    }
    for i in 0..<5 {
      for j in 0..<7 {
        for k in 0..<3 {
          XCTAssertEqual(result[0, i, j, k], y0[0, i, j, k], accuracy: 1e-5)
        }
      }
    }
  }

  func testNGramHashAndLookupModels() throws {
    let graph = DynamicGraph()
    let multipliers: [Int64] = [
      Int64(bitPattern: 0x9E37_79B9_7F4A_7C15), 0x2545_F491_4F6C_DD1D, 0x1405_7B7E_F767_814F,
    ]
    let sizes: [Int32] = [3, 5, 7, 11]
    let offsets: [Int32] = [0, 3, 8, 15]
    // Row r decodes to (1 + (r % 8) / 8) * 2^(r / 8): each E4M3 byte has that exponent and
    // mantissa, and its scale is 2^0.
    let tableRows = 26
    var table = [UInt8](repeating: 127, count: tableRows * 33)
    for r in 0..<tableRows {
      for c in 0..<32 {
        table[r * 33 + c] = UInt8(((7 + r / 8) << 3) | (r % 8))
      }
    }
    let tokenMap: [Int32] = (0..<16).map { Int32(($0 * 7 + 3) % 16) }
    // The 2 tokens before the chunk, then its 5 tokens.
    let raw: [Int32] = [5, 1, 2, 5, 9, 4, 12]
    for useMap in [false, true] {
      let eos: Int32? = useMap ? nil : 5
      let mapped: (Int32) -> UInt64 = {
        UInt64(UInt32(bitPattern: useMap ? tokenMap[Int($0)] : $0))
      }
      let inputs = (0..<(useMap ? 7 : 6)).map { _ in Input() }
      let (rows, nextContext) = NGramHash(ngram: 3, headsPerNGram: 2, eos: eos.map { Int($0) })(
        context: inputs[0], tokens: inputs[1], multipliers: inputs[2], sizes: inputs[3],
        offsets: inputs[4], tokenMap: useMap ? inputs[6] : nil)
      let embeddings = NGramLookup(Float.self, headDimension: 32)(table: inputs[5], rows: rows)
      let model = Model(inputs, [embeddings, nextContext])
      let context = graph.variable(Tensor<Int32>(Array(raw[0..<2]), .CPU, .C(2)))
      var rest: [DynamicGraph_Any] = [
        graph.variable(Tensor<Int32>(Array(raw[2...]), .CPU, .C(5))),
        graph.variable(Tensor<Int64>(multipliers, .CPU, .C(3))),
        graph.variable(Tensor<Int32>(sizes, .CPU, .C(4))),
        graph.variable(Tensor<Int32>(offsets, .CPU, .C(4))),
        graph.variable(Tensor<UInt8>(table, .CPU, .NC(tableRows, 33))),
      ]
      if useMap {
        rest.append(graph.variable(Tensor<Int32>(tokenMap, .CPU, .C(16))))
      }
      let outputs = model(inputs: context, rest)
      let output = DynamicGraph.Tensor<Float>(outputs[0])
      XCTAssertEqual(output.shape[0], 5)
      XCTAssertEqual(output.shape[1], 4 * 32)
      for t in 0..<5 {
        let position = 2 + t
        for h in 0..<4 {
          var hash = mapped(raw[position]) &* UInt64(bitPattern: multipliers[0])
          var ended = false
          for g in 1...(h / 2 + 1) {
            let previous = ended ? eos! : raw[position - g]
            hash ^= mapped(previous) &* UInt64(bitPattern: multipliers[g])
            ended = ended || previous == eos
          }
          let row = Int(hash % UInt64(sizes[h]) + UInt64(offsets[h]))
          let value = (1 + Float(row % 8) / 8) * Float(1 << (row / 8))
          for c in 0..<32 {
            XCTAssertEqual(output.rawValue[t, h * 32 + c], value, "token \(t), head \(h)")
          }
        }
      }
      let next = DynamicGraph.Tensor<Int32>(outputs[1])
      XCTAssertEqual(next.rawValue[0], 4)
      XCTAssertEqual(next.rawValue[1], 12)
    }
  }

  func testGatedResidualModel() throws {
    let graph = DynamicGraph()
    let (count, channels, rank, rows) = (2, 4, 3, 2)
    let width = count * channels
    let (epsilon, scale): (Float, Float) = (1e-5, 0.75)
    let streams = (0..<(rows * width)).map { Float($0 % 7 - 3) * 0.5 }
    let block = (0..<(rows * channels)).map { Float($0 % 5 - 2) * 0.25 }
    let previousWriteGate = (0..<(rows * count)).map { Float($0 % 4) * 0.25 }
    let norm = (0..<width).map { 0.5 + 0.05 * Float($0 % 9) }
    let down = (0..<(rank * width)).map { Float($0 % 11 - 5) * 0.05 }
    let up = (0..<(width * rank)).map { Float($0 % 13 - 6) * 0.05 }
    let writeGateWeight = (0..<(count * width)).map { Float($0 % 9 - 4) * 0.05 }
    // The updated streams, the mixed input and the write gate.
    func expected(hasUpdate: Bool) -> ([Float], [Float], [Float]) {
      var s = streams
      if hasUpdate {
        for t in 0..<rows {
          for g in 0..<count {
            for c in 0..<channels {
              s[t * width + g * channels + c] +=
                scale * previousWriteGate[t * count + g] * block[t * channels + c]
            }
          }
        }
      }
      var input = [Float](repeating: 0, count: rows * channels)
      var writeGate = [Float](repeating: 0, count: rows * count)
      for t in 0..<rows {
        var n = [Float](repeating: 0, count: width)
        for g in 0..<count {
          let stream = (0..<channels).map { s[t * width + g * channels + $0] }
          let rms = (stream.map { $0 * $0 }.reduce(0, +) / Float(channels) + epsilon).squareRoot()
          for c in 0..<channels {
            n[g * channels + c] = stream[c] / rms * norm[g * channels + c]
          }
        }
        let hidden = (0..<rank).map { r -> Float in
          let mix = (0..<width).map { down[r * width + $0] * n[$0] }.reduce(0, +)
          return mix / (1 + exp(-mix))
        }
        for c in 0..<channels {
          var sum: Float = 0
          for g in 0..<count {
            let i = g * channels + c
            let dot = (0..<rank).map { up[i * rank + $0] * hidden[$0] }.reduce(0, +)
            sum += n[i] / (1 + exp(-dot))
          }
          input[t * channels + c] = sum / Float(count)
        }
        for g in 0..<count {
          let dot = (0..<width).map { writeGateWeight[g * width + $0] * n[$0] }.reduce(0, +)
          writeGate[t * count + g] = 1 / (1 + exp(-dot))
        }
      }
      return (s, input, writeGate)
    }
    let variants: [(hasWriteGate: Bool, hasUpdate: Bool, half: Bool)] = [
      (true, true, false), (false, true, false), (true, false, false), (false, false, false),
      (true, true, true),
    ]
    for (hasWriteGate, hasUpdate, half) in variants {
      let gatedResidual = GatedResidual(
        count: count, rank: rank, epsilon: epsilon, scale: scale, hasWriteGate: hasWriteGate,
        hasUpdate: hasUpdate, outputDataType: half ? .Float16 : nil)
      let inputs = (0..<(hasUpdate ? 3 : 1)).map { _ in Input() }
      var outputs: [Model.IO]
      if hasUpdate {
        let (input, writeGate, updatedStreams) = gatedResidual(
          streams: inputs[0], block: inputs[1], writeGate: inputs[2])
        XCTAssertEqual(writeGate != nil, hasWriteGate)
        outputs = [input] + (writeGate.map { [$0] } ?? []) + [updatedStreams]
      } else {
        let (input, writeGate) = gatedResidual(streams: inputs[0])
        XCTAssertEqual(writeGate != nil, hasWriteGate)
        outputs = [input] + (writeGate.map { [$0] } ?? [])
      }
      let model = Model(inputs, outputs)
      let first = graph.variable(Tensor<Float>(streams, .CPU, .NC(rows, width)))
      let rest: [DynamicGraph_Any] =
        hasUpdate
        ? [
          graph.variable(Tensor<Float>(block, .CPU, .NC(rows, channels))),
          graph.variable(Tensor<Float>(previousWriteGate, .CPU, .NC(rows, count))),
        ] : []
      model.compile(inputs: [first] + rest)
      gatedResidual.parameters(for: .index(0)).copy(
        from: Tensor<Float>(norm, .CPU, .HWC(1, count, channels)))
      gatedResidual.parameters(for: .index(1)).copy(
        from: Tensor<Float>(down, .CPU, .NC(rank, width)))
      gatedResidual.parameters(for: .index(2)).copy(from: Tensor<Float>(up, .CPU, .NC(width, rank)))
      if hasWriteGate {
        gatedResidual.parameters(for: .index(3)).copy(
          from: Tensor<Float>(writeGateWeight, .CPU, .NC(count, width)))
      }
      let results = model(inputs: first, rest)
      XCTAssertEqual(results.count, 1 + (hasWriteGate ? 1 : 0) + (hasUpdate ? 1 : 0))
      let (updated, input, writeGate) = expected(hasUpdate: hasUpdate)
      for t in 0..<rows {
        for c in 0..<channels {
          let value =
            half
            ? Float(DynamicGraph.Tensor<Float16>(results[0]).rawValue[t, c])
            : DynamicGraph.Tensor<Float>(results[0]).rawValue[t, c]
          XCTAssertEqual(value, input[t * channels + c], accuracy: half ? 2e-3 : 1e-5)
        }
      }
      if hasWriteGate {
        let output = DynamicGraph.Tensor<Float>(results[1]).rawValue
        for t in 0..<rows {
          for g in 0..<count {
            XCTAssertEqual(output[t, g], writeGate[t * count + g], accuracy: 1e-5)
          }
        }
      }
      if hasUpdate {
        let output = DynamicGraph.Tensor<Float>(results[hasWriteGate ? 2 : 1]).rawValue
        for t in 0..<rows {
          for i in 0..<width {
            XCTAssertEqual(output[t, i], updated[t * width + i], accuracy: 1e-5)
          }
        }
      }
    }
  }

  func testMoERoutingScores() throws {
    let graph = DynamicGraph()
    let logits: [Float] = [2, 0, 1, -1]
    let logitsVariable = graph.variable(Tensor<Float>(logits, .CPU, .NC(1, 4)))
    let bias = graph.variable(Tensor<Float>([0, 0, 0, 0], .CPU, .C(4)))
    let activation = graph.variable(Tensor<Float>([3, 5], .CPU, .NC(1, 2)))
    // Every score picks experts 0 and 2, and their weights are their scores normalized: a softmax
    // over the token's logits normalizes to exp(logit) over the picked experts.
    let scores: [(scoring: MoERouting.Scoring, score: (Float) -> Float)] = [
      (.sqrtSoftplus, { log(1 + exp($0)).squareRoot() }),
      (.sigmoid, { 1 / (1 + exp(-$0)) }),
      (.softmax, { exp($0) }),
    ]
    for (scoring, score) in scores {
      let routing = MoERouting(kth: 2, scoring: scoring)
      let weights = DynamicGraph.Tensor<Float>(
        routing(inputs: logitsVariable, bias, activation)[1]
      ).rawValue
      let sum = score(logits[0]) + score(logits[2])
      XCTAssertEqual(weights[0], score(logits[0]) / sum, accuracy: 1e-5)
      XCTAssertEqual(weights[1], score(logits[2]) / sum, accuracy: 1e-5)
    }
  }

  func testNGramLookupFromFile() throws {
    // A page of other bytes, then the table. Row r decodes to (1 + (r % 8) / 8) * 2^(r / 8): each
    // E4M3 byte has that exponent and mantissa, and its scale is 2^0.
    let pageSize = Int(getpagesize())
    let tableRows = 26
    var bytes = [UInt8](repeating: 0xFF, count: pageSize)
    for r in 0..<tableRows {
      bytes += [UInt8](repeating: UInt8(((7 + r / 8) << 3) | (r % 8)), count: 32) + [127]
    }
    let filePath = NSTemporaryDirectory() + "ngram_lookup_\(UUID().uuidString).table"
    XCTAssertTrue(FileManager.default.createFile(atPath: filePath, contents: Data(bytes)))
    defer { try? FileManager.default.removeItem(atPath: filePath) }
    XCTAssertNil(
      Tensor<UInt8>(
        .CPU, format: .NHWC, shape: [tableRows + 1, 33], filePath: filePath, offset: pageSize,
        mode: .mapped))
    XCTAssertNil(
      Tensor<UInt8>(
        .CPU, format: .NHWC, shape: [1, 33], filePath: filePath + ".missing", mode: .mapped))
    // A directory opens and has a size, but cannot be mapped.
    let directoryPath = NSTemporaryDirectory() + "ngram_lookup_\(UUID().uuidString)"
    try FileManager.default.createDirectory(
      atPath: directoryPath, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(atPath: directoryPath) }
    XCTAssertNil(
      Tensor<UInt8>(.CPU, format: .NHWC, shape: [1, 33], filePath: directoryPath, mode: .mapped))
    let graph = DynamicGraph()
    let modes: [TensorFileMapping] = [.mapped, .onDemand]
    let devices: [Bool] = DeviceKind.GPUs.count > 0 ? [false, true] : [false]
    var run = 0
    for onGPU in devices {
      for mode in modes {
        // Other rows each run, so an output left from the last run does not match.
        let rows: [Int32] = [0, 9, 25, 17].map { ($0 + Int32(5 * run)) % Int32(tableRows) }
        run += 1
        let device: DeviceKind = onGPU ? .GPU(0) : .CPU
        let table = Tensor<UInt8>(
          device, format: .NHWC, shape: [tableRows, 33], filePath: filePath, offset: pageSize,
          mode: mode)!
        if !onGPU {
          XCTAssertEqual(table[0, 0], 7 << 3)
          XCTAssertEqual(table[25, 31], (10 << 3) | 1)
          XCTAssertEqual(table[25, 32], 127)
        }
        let rowsTensor = Tensor<Int32>(rows, .CPU, .NC(2, 2))
        let output = NGramLookup(Float.self, headDimension: 32)(
          inputs: graph.variable(table), graph.variable(onGPU ? rowsTensor.toGPU(0) : rowsTensor))
        let values = DynamicGraph.Tensor<Float>(output[0]).rawValue.toCPU()
        XCTAssertEqual(values.shape, [2, 64])
        for i in 0..<4 {
          let row = Int(rows[i])
          let value = (1 + Float(row % 8) / 8) * Float(1 << (row / 8))
          for c in 0..<32 {
            XCTAssertEqual(
              values[i / 2, (i % 2) * 32 + c], value, "GPU \(onGPU), \(mode), row \(row)")
          }
        }
      }
    }
  }

  static let allTests = [
    ("testScaledDotProductArgPartitionCandidatePool", testScaledDotProductArgPartitionCandidatePool),
    ("testModel", testModel),
    ("testFunctionalAddModel", testFunctionalAddModel),
    ("testConvolutionTransposeModel", testConvolutionTransposeModel),
    ("testModelBuilder", testModelBuilder),
    ("testSequential", testSequential),
    ("testReplicated", testReplicated),
    ("testModelWithScalar", testModelWithScalar),
    ("testModelWithParameter", testModelWithParameter),
    ("testModelDiv", testModelDiv),
    ("testSoftmaxModel", testSoftmaxModel),
    ("testGumbelArgmaxModel", testGumbelArgmaxModel),
    ("testLeakyReLUModel", testLeakyReLUModel),
    ("testTanhSquaredReLU", testTanhSquaredReLU),
    ("testRMSNormAfterGate", testRMSNormAfterGate),
    ("testHyperConnectionReadNormed", testHyperConnectionReadNormed),
    ("testGatedDeltaProduct", testGatedDeltaProduct),
    ("testRMSNormGatedModel", testRMSNormGatedModel),
    ("testModelDebug", testModelDebug),
    ("testModelScaledDotProductAttention", testModelScaledDotProductAttention),
    ("testCustomModel", testCustomModel),
    ("testModelShareWeights", testModelShareWeights),
    ("testPad", testPad),
    ("testNGramHashAndLookupModels", testNGramHashAndLookupModels),
    ("testGatedResidualModel", testGatedResidualModel),
    ("testMoERoutingScores", testMoERoutingScores),
    ("testNGramLookupFromFile", testNGramLookupFromFile),
  ]
}
