#if canImport(C_nnc)
  import C_nnc
#elseif canImport(C_swiftpm_nnc)
  import C_swiftpm_nnc
#endif

/// Sum inputs.
public final class Sum: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_sum(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ inputs: T..., streamContext: StreamContext? = nil
  ) -> T {
    precondition(inputs.count >= 2)
    let outputs = self(
      inputs: inputs[0], Array(inputs.suffix(from: 1)), streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func sum(_ inputs: [ModelIOConvertible]) -> Model.IO {
    precondition(inputs.count >= 2)
    return Sum()(inputs)
  }

  public static func sum(_ inputs: ModelIOConvertible...) -> Model.IO {
    return sum(inputs)
  }
}

/// Add two inputs together. It will do broadcast if needed.
public final class Add: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(leftScalar: Float = 1, rightScalar: Float = 1, name: String = "") {
    super.init(ccv_cnnp_add(leftScalar, rightScalar, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func add(
    left: ModelIOConvertible, right: ModelIOConvertible, leftScalar: Float32 = 1,
    rightScalar: Float32 = 1
  ) -> Model.IO {
    return Add(leftScalar: leftScalar, rightScalar: rightScalar)(left, right)
  }
}

/// Multiply two inputs together. It will do broadcast if needed.
public final class Mul: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(scalar: Float = 1, name: String = "") {
    super.init(ccv_cnnp_mul(scalar, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func mul(left: ModelIOConvertible, right: ModelIOConvertible, scalar: Float = 1)
    -> Model.IO
  {
    return Mul(scalar: scalar)(left, right)
  }
}

/// Div two inputs together. It will not do broadcast.
public final class Div: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(reciprocal: Bool = false, name: String = "") {
    super.init(ccv_cnnp_div(reciprocal ? 1 : 0, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func div(left: ModelIOConvertible, right: ModelIOConvertible) -> Model.IO {
    return Div(reciprocal: false)(left, right)
  }
}

extension ModelIOConvertible {
  /**
   * Compute the reciprocal for a model IO.
   */
  public func reciprocal() -> Model.IO {
    return Div(reciprocal: true)(self)
  }
}

/// Natural log of an input.
public final class Log: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_log(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Compute natural log for a model IO.
   */
  public func log() -> Model.IO {
    return Log()(self)
  }
}

/// Natural exponent of an input.
public final class Exp: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_exp(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Compute natural exponent for a model IO.
   */
  public func exp() -> Model.IO {
    return Exp()(self)
  }
}

/// Square root of a input. It will not do broadcast.
public final class SquareRoot: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_sqrt(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Compute the reciprocal for a model IO.
   */
  public func squareRoot() -> Model.IO {
    return SquareRoot()(self)
  }
}

/// Raise every element in an input to the specified exponent.
public final class Pow: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(exponent: Float, name: String = "") {
    super.init(ccv_cnnp_pow(exponent, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Raise each element in the model IO to the specified exponent.
   */
  public func pow(_ exponent: Float) -> Model.IO {
    return Pow(exponent: exponent)(self)
  }
}

/// Walsh-Hadamard transform over the last dimension.
public final class WalshHadamardTransform: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(scale: Float = 1, name: String = "") {
    super.init(ccv_cnnp_walsh_hadamard_transform(scale, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Hyper-connection split, fused pre-weighted residual reduction, expansion, or fused mix.
/// Expansion computes `post * block + transpose(combination) * residual`.
/// With shared vectors `[count]` for post and combination, the latter is diagonal.
public final class HyperConnection: Model {
  public enum Operation {
    case split
    case splitWeightedSum
    case expand
    /// Expansion of `block + addend`. The last input matches the block’s shape and data type.
    case expandSum
    /// Inputs: residual `[..., count, hidden]`, incoming pre-mix `[..., count]`, mixing projection
    /// `[2 * count + count * count, count * hidden]`, scale `[3]`, base `[2 * count + count * count]`
    /// and RMSNorm scale `[hidden]`. The flattened residual is RMS-normalized before the projection
    /// and split.
    /// Outputs: pre, post, combination, and the residual collapsed with the incoming pre-mix,
    /// then RMS-normalized and scaled.
    case mix(normEpsilon: Float)
    /// Inputs: residual `[..., count, hidden]`, mixing projection
    /// `[2 * count + count * count, count * hidden]`, scale `[3]`, base `[2 * count + count * count]`
    /// and RMSNorm scale `[hidden]`. Like `mix`, but the residual collapses with the pre-mix it
    /// computes, as `splitWeightedSum` does.
    /// Outputs: pre, post, combination, and the collapse, RMS-normalized and scaled.
    case mixOwnPre(normEpsilon: Float)

    fileprivate var cValue: Int32 {
      switch self {
      case .split: return 0
      case .splitWeightedSum: return 1
      case .expand: return 2
      case .mix: return 3
      case .expandSum: return 4
      case .mixOwnPre: return 5
      }
    }

    fileprivate var normEpsilon: Float {
      switch self {
      case .split, .splitWeightedSum, .expand, .expandSum: return 0
      case .mix(let normEpsilon), .mixOwnPre(let normEpsilon): return normEpsilon
      }
    }
  }

  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    count: Int, sinkhornIterations: Int = 20, epsilon: Float = 1.0e-6,
    operation: Operation = .split, name: String = ""
  ) {
    precondition(count > 0 && count <= 16, "count must be between 1 and 16")
    precondition(sinkhornIterations > 0, "sinkhornIterations must be positive")
    switch operation {
    case .mix(let normEpsilon), .mixOwnPre(let normEpsilon):
      precondition(normEpsilon > 0, "mix normEpsilon must be positive")
    default:
      break
    }
    super.init(
      ccv_cnnp_hyper_connection(
        Int32(count), Int32(sinkhornIterations), epsilon, operation.normEpsilon,
        operation.cValue, name))
  }
}

/// Read FP32 residual streams `[..., count, hidden]` with shared FP32 weights `[count]`.
/// Apply RMSNorm with a learned scale over hidden and cast the result to `outputDataType`.
public final class HyperConnectionReadNormed: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(epsilon: Float, outputDataType: DataType, name: String = "") {
    precondition(epsilon > 0)
    precondition(outputDataType == .Float32 || outputDataType == .Float16)
    super.init(ccv_cnnp_hyper_connection_read_normed(epsilon, outputDataType.toC, name))
  }
}

/// Selects and groups routed MoE experts. With `singleInputToken`, the activation
/// remains one row for a broadcast-capable expert operation; larger inputs are
/// grouped by expert as usual.
/// A positive `normalizationEpsilon` normalizes weights using the selected
/// probability sum plus epsilon. Zero retains the denominator floor of 2^-14.
/// The bias only picks the experts; their unbiased scores are normalized.
public final class MoERouting: Model {
  /// How each expert is scored from its logit.
  public enum Scoring {
    /// sqrt(softplus(logit)).
    case sqrtSoftplus
    /// sigmoid(logit).
    case sigmoid
    /// The softmax of the token's logits, as Qwen4 routes.
    case softmax

    fileprivate var flags: Int32 {
      switch self {
      case .sqrtSoftplus: return 0
      case .sigmoid: return Int32(CCV_NNC_MOE_ROUTING_SIGMOID)
      case .softmax: return Int32(CCV_NNC_MOE_ROUTING_SOFTMAX)
      }
    }
  }

  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    kth: Int, weightScale: Float = 1, normalizationEpsilon: Float = 0, preselected: Bool = false,
    singleInputToken: Bool = false, scoring: Scoring = .sqrtSoftplus, name: String = ""
  ) {
    precondition(kth > 0, "kth must be positive")
    precondition(weightScale > 0, "weightScale must be positive")
    precondition(
      normalizationEpsilon.isFinite && normalizationEpsilon >= 0,
      "normalizationEpsilon must be finite and non-negative")
    var params = CmdParamsFactory.factory.newParams()
    params.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    params.moe_routing.kth = Int32(kth)
    params.moe_routing.weight_scale = weightScale
    params.moe_routing.normalization_epsilon = normalizationEpsilon
    params.moe_routing.preselected = preselected ? 1 : 0
    params.moe_routing.flags =
      (singleInputToken ? Int32(CCV_NNC_MOE_ROUTING_SINGLE_INPUT_TOKEN) : 0) | scoring.flags
    let cmd = ccv_nnc_cmd(CCV_NNC_MOE_ROUTING_FORWARD, nil, params, 0)
    var io = ccv_cnnp_cmd_exec_io_t()
    io.type = Int32(CCV_CNNP_IO)
    let inputs = [io, io, io]
    let outputs = Array(repeating: Int32(CCV_CNNP_IO), count: 5)
    super.init(
      ccv_cnnp_cmd_exec(
        cmd, ccv_nnc_no_hint, 0, inputs, Int32(inputs.count), outputs,
        Int32(outputs.count), 0, name))
  }
}

/// Stages all three MoE projection tables together. Decode keeps one resident
/// pool and rewrites routing outputs to its physical slots. Prefill compacts
/// the active experts into durable gate, up, and down staging buffers.
public final class MoEWeightStreaming: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(residentSlots: Int, routingWidth: Int, name: String = "") {
    precondition(residentSlots > 0, "residentSlots must be positive")
    precondition(routingWidth > 0, "routingWidth must be positive")
    super.init(
      ccv_cnnp_moe_weights_streaming(Int32(residentSlots), Int32(routingWidth), name))
  }
}

/// The rows of hashed n-gram tables, as Qwen4's per-layer embedding and DeepSeek 4.1's Engram read
/// them. Head `h` hashes a token with the `h / headsPerNGram + 1` tokens before it, so there are
/// `heads = (ngram - 1) * headsPerNGram` heads, bigrams first. It owns no parameters.
public final class NGramHash: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameters:
  ///   - ngram: The longest n-gram, at least 2.
  ///   - headsPerNGram: Heads per n-gram length.
  ///   - eos: The end of sequence token: older tokens before one read as it. `nil` for none.
  ///   - stateCheckpointCount: The next context also keeps the context before each of the last
  ///     this many tokens.
  public init(
    ngram: Int, headsPerNGram: Int, eos: Int? = nil, stateCheckpointCount: Int = 0,
    name: String = ""
  ) {
    precondition(ngram >= 2, "ngram must be at least 2")
    precondition(headsPerNGram >= 1, "headsPerNGram must be positive")
    precondition(eos.map { $0 >= 0 && $0 <= Int(Int32.max) } ?? true, "eos must be a token")
    precondition(stateCheckpointCount >= 0, "stateCheckpointCount must be non-negative")
    super.init(
      ccv_cnnp_ngram_hash(
        Int32(ngram), Int32(headsPerNGram), Int32(eos ?? -1), Int32(stateCheckpointCount), name))
  }

  /// The `ngram - 1` tokens before the chunk, the tokens `[T]`, the 64-bit multipliers `[ngram]`
  /// or `[L, ngram]`, each head's table size and first row `[heads]` or `[L, heads]`, and
  /// optionally a token map `[vocabulary]` the tokens are hashed through. Returns the rows
  /// `[T, heads]` or `[L, T, heads]` and the next context `[ngram - 1 + stateCheckpointCount]`.
  public func callAsFunction(
    context: ModelIOConvertible, tokens: ModelIOConvertible, multipliers: ModelIOConvertible,
    sizes: ModelIOConvertible, offsets: ModelIOConvertible, tokenMap: ModelIOConvertible? = nil
  ) -> (rows: Model.IO, nextContext: Model.IO) {
    let outputs: Model.IO
    if let tokenMap = tokenMap {
      outputs = self(context, tokens, multipliers, sizes, offsets, tokenMap)
    } else {
      outputs = self(context, tokens, multipliers, sizes, offsets)
    }
    return (outputs[0], outputs[1])
  }
}

/// Rows of an n-gram table, each `headDimension` E4M3 bytes then `headDimension / 32` E8M0
/// scales, decoded. The table is an input rather than a parameter, so it can be a tensor mapped
/// on demand from its file, which a lookup reads through a row cache.
public final class NGramLookup: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameters:
  ///   - dataType: The output type: `Float`, `Float16` or `BFloat16`.
  ///   - headDimension: Values per row, a multiple of 32.
  ///   - cacheRows: Rows a table read from its file keeps in memory, 0 for the default.
  public init<T: TensorNumeric>(
    _ dataType: T.Type, headDimension: Int, cacheRows: Int = 0, name: String = ""
  ) {
    precondition(
      T.dataType == .Float32 || T.dataType == .Float16 || T.dataType == .BFloat16,
      "the output must be Float, Float16 or BFloat16")
    precondition(
      headDimension >= 32 && headDimension % 32 == 0, "headDimension must be a multiple of 32")
    precondition(cacheRows >= 0, "cacheRows must be non-negative")
    super.init(
      ccv_cnnp_ngram_lookup(Int32(headDimension), Int32(cacheRows), T.dataType.toC, name))
  }

  /// The table `[rows, headDimension + headDimension / 32]` of bytes and the row IDs `[T, heads]`
  /// or `[N]`. Returns the rows decoded, `[T, heads * headDimension]` or `[N, headDimension]`.
  public func callAsFunction(table: ModelIOConvertible, rows: ModelIOConvertible) -> Model.IO {
    return self(table, rows)
  }
}

/// Emulates a lower-precision data format while retaining the input storage datatype.
public final class ConformDataFormat: Model {
  public enum DataFormat {
    case FP8E4M3

    fileprivate var cValue: Int32 {
      switch self {
      case .FP8E4M3: return Int32(CCV_NNC_FP8_E4M3)
      }
    }
  }

  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    _ dataFormat: DataFormat, preservedTail: Int = 0, trainable: Bool? = nil,
    name: String = ""
  ) {
    precondition(preservedTail >= 0, "preservedTail must be non-negative")
    var params = CmdParamsFactory.factory.newParams()
    params.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    params.conform_data_format.datatype = dataFormat.cValue
    params.conform_data_format.preserved_tail = Int32(preservedTail)
    let cmd = ccv_nnc_cmd(CCV_NNC_CONFORM_DATA_FORMAT_FORWARD, nil, params, 0)
    var io = ccv_cnnp_cmd_exec_io_t()
    io.type = Int32(CCV_CNNP_IO)
    let inputs = [io]
    let outputs = [Int32(CCV_CNNP_IO)]
    super.init(
      ccv_cnnp_cmd_exec(
        cmd, ccv_nnc_no_hint, 0, inputs, Int32(inputs.count), outputs, Int32(outputs.count),
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }
}

/// Computes copysign(sqrt(max(abs(x), minimumMagnitude)), x).
/// Signed zeros produce signed sqrt(minimumMagnitude).
public final class SignedSquareRoot: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(minimumMagnitude: Float = 1e-6, name: String = "") {
    precondition(
      minimumMagnitude.isFinite && minimumMagnitude > 0,
      "minimumMagnitude must be finite and positive")
    super.init(ccv_cnnp_signed_sqrt(minimumMagnitude, name))
  }
}

/// Rotate half.
public final class RotateHalf: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_rotate_half(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func rotateHalf(_ input: ModelIOConvertible) -> Model.IO {
    return RotateHalf()(input)
  }
}

/// Matrix-multiplication over two inputs.
public final class Matmul: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    transposeA: (Int, Int) = (0, 0), transposeB: (Int, Int) = (0, 0),
    flags: Functional.GEMMFlag = [], name: String = ""
  ) {
    let a = [Int32(transposeA.0), Int32(transposeA.1)]
    let b = [Int32(transposeB.0), Int32(transposeB.1)]
    super.init(ccv_cnnp_matmul(a, b, Int32(flags.rawValue), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func matmul(
    left: ModelIOConvertible, right: ModelIOConvertible, leftTranspose: (Int, Int) = (0, 0),
    rightTranspose: (Int, Int) = (0, 0), flags: Functional.GEMMFlag = []
  ) -> Model.IO {
    return Matmul(transposeA: leftTranspose, transposeB: rightTranspose, flags: flags)(left, right)
  }
}

/// Complex number multiplication over two inputs, optionally conjugating the right input.
public final class Cmul: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(conjugate: Bool = false, name: String = "") {
    super.init(ccv_cnnp_cmul(conjugate ? 1 : 0, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func cmul(left: ModelIOConvertible, right: ModelIOConvertible, conjugate: Bool = false) -> Model.IO {
    return Cmul(conjugate: conjugate)(left, right)
  }
}

/// Gated delta recurrent update.
public final class GatedDelta: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameters:
  ///   - queryKeyL2Norm: L2-normalize queries and keys per head, x / sqrt(sum(x^2) + 1e-6) as in
  ///     FLA.
  ///   - queryScale: Scale of the L2-normalized queries.
  ///   - sigmoidGateLowerBound: The decay input is a raw per key channel gate, and the call takes
  ///     its bias `[valueHeads * keyDim]` and per head scale `[valueHeads]` (FP32); the log decay is
  ///     `sigmoidGateLowerBound * sigmoid(scale * (gate + bias))`. Needs `logDecay`.
  ///   - sigmoidBeta: Beta is sigmoid of the beta input.
  ///   - softplusGate: The decay input is a raw per head gate `[B, T, valueHeads]`, and the call
  ///     takes its bias `[valueHeads]` and per head scale `[valueHeads]` (FP32); the log decay is
  ///     `-scale * softplus(gate + bias)`, as in Qwen3-Next and Qwen4. Needs `logDecay`, and
  ///     excludes `sigmoidGateLowerBound`.
  public init(
    logDecay: Bool, stateCheckpointCount: Int = 0,
    queryKeyL2Norm: Bool = false, queryScale: Float = 1,
    sigmoidGateLowerBound: Float? = nil, sigmoidBeta: Bool = false, softplusGate: Bool = false,
    name: String = ""
  ) {
    precondition(sigmoidGateLowerBound == nil || logDecay)
    precondition(!softplusGate || (logDecay && sigmoidGateLowerBound == nil))
    precondition(queryKeyL2Norm || queryScale == 1)
    super.init(
      ccv_cnnp_gated_delta(
        logDecay ? 1 : 0, Int32(stateCheckpointCount), queryKeyL2Norm ? 1 : 0, queryScale,
        sigmoidGateLowerBound != nil ? 1 : 0, sigmoidGateLowerBound ?? 0, sigmoidBeta ? 1 : 0,
        softplusGate ? 1 : 0, name))
  }

  /// With `softplusGate`, DeltaProduct packs keys and values by reflection, then head.
  /// The gates `[B, T, reflections + 1, valueHeads]` hold one beta vector per reflection
  /// followed by the raw decay gate. Decay and readout happen once per token.
  public func callAsFunction(
    queries q: ModelIOConvertible, keys k: ModelIOConvertible, values v: ModelIOConvertible,
    packedGates: ModelIOConvertible, state: ModelIOConvertible,
    gateBias: ModelIOConvertible, gateScale: ModelIOConvertible
  ) -> (output: Model.IO, state: Model.IO) {
    let outputs = self(q, k, v, packedGates, state, gateBias, gateScale)
    return (outputs[0], outputs[1])
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    queries q: T, keys k: T, values v: T, packedGates: T, state: U, gateBias: U, gateScale: U,
    streamContext: StreamContext? = nil
  ) -> (output: T, state: U) where U.ElementNumeric == Float32, T.AnyTensor == U.AnyTensor {
    let outputs = self(
      inputs: q, k, v, packedGates, state, gateBias, gateScale, streamContext: streamContext)
    return (T(outputs[0]), U(outputs[1]))
  }

  /// With a sigmoid or softplus gate: the raw gate, then its bias and per head scale.
  public func callAsFunction(
    queries q: ModelIOConvertible, keys k: ModelIOConvertible, values v: ModelIOConvertible,
    gate: ModelIOConvertible, beta: ModelIOConvertible, state: ModelIOConvertible,
    gateBias: ModelIOConvertible, gateScale: ModelIOConvertible
  ) -> (output: Model.IO, state: Model.IO) {
    let outputs = self(q, k, v, gate, beta, state, gateBias, gateScale)
    return (outputs[0], outputs[1])
  }

  public func callAsFunction(
    queries q: ModelIOConvertible, keys k: ModelIOConvertible, values v: ModelIOConvertible,
    logDecay: ModelIOConvertible, beta: ModelIOConvertible, state: ModelIOConvertible
  ) -> (output: Model.IO, state: Model.IO) {
    let outputs = self(q, k, v, logDecay, beta, state)
    return (outputs[0], outputs[1])
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    queries q: T, keys k: T, values v: T, logDecay: T, beta: T, state: T,
    streamContext: StreamContext? = nil
  ) -> (output: T, state: T) {
    let outputs = self(inputs: q, k, v, logDecay, beta, state, streamContext: streamContext)
    return (T(outputs[0]), T(outputs[1]))
  }

  public func callAsFunction(
    queries q: ModelIOConvertible, keys k: ModelIOConvertible, values v: ModelIOConvertible,
    decay: ModelIOConvertible, beta: ModelIOConvertible, state: ModelIOConvertible
  ) -> (output: Model.IO, state: Model.IO) {
    let outputs = self(q, k, v, decay, beta, state)
    return (outputs[0], outputs[1])
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    queries q: T, keys k: T, values v: T, decay: T, beta: T, state: T,
    streamContext: StreamContext? = nil
  ) -> (output: T, state: T) {
    let outputs = self(inputs: q, k, v, decay, beta, state, streamContext: streamContext)
    return (T(outputs[0]), T(outputs[1]))
  }
}

/// A depthwise causal convolution along the token axis that carries its previous rows, as the
/// short convolution before linear attention. It owns its weights `[channels, 1, kernelSize, 1]`.
public final class CausalConvolution: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameters:
  ///   - kernelSize: The number of taps, at least 2.
  ///   - silu: Apply SiLU to the output.
  ///   - stateCheckpointCount: The next rows also keep the rows before each of the last this many
  ///     tokens.
  ///   - hasDynamicWeights: Per-token dynamic weights are a third input.
  public init(
    kernelSize: Int, silu: Bool = false, stateCheckpointCount: Int = 0,
    hasDynamicWeights: Bool = false, trainable: Bool? = nil, name: String = ""
  ) {
    precondition(kernelSize >= 2)
    super.init(
      ccv_cnnp_causal_convolution(
        Int32(kernelSize), silu ? 1 : 0, Int32(stateCheckpointCount), hasDynamicWeights ? 1 : 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  /// The input `[B, T, channels]` and its previous `kernelSize - 1` rows
  /// `[B, kernelSize - 1, channels]`. Returns the output and the next rows
  /// `[B, kernelSize - 1 + stateCheckpointCount, channels]`: the last rows of the previous rows
  /// followed by the input.
  public func callAsFunction(_ x: ModelIOConvertible, previousRows: ModelIOConvertible) -> (
    output: Model.IO, nextRows: Model.IO
  ) {
    let outputs = self(x, previousRows)
    return (outputs[0], outputs[1])
  }

  /// With `hasDynamicWeights`, the per-token dynamic weights `[B, T, groups, kernelSize]`: each
  /// token adds its own to the weights of the channels in each of its `groups` groups.
  public func callAsFunction(
    _ x: ModelIOConvertible, previousRows: ModelIOConvertible, dynamicWeights: ModelIOConvertible
  ) -> (
    output: Model.IO, nextRows: Model.IO
  ) {
    let outputs = self(x, previousRows, dynamicWeights)
    return (outputs[0], outputs[1])
  }
}

/// An attention residual: each output is, for one learned query, a softmax mixture of the
/// RMS-normalized states, scored by the query's dot product with them. It owns its queries
/// `[queries, channels]`.
public final class AttentionResidual: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameters:
  ///   - queries: The number of queries, and of outputs.
  ///   - epsilon: The epsilon of the RMS normalization of each state.
  ///   - scale: The scale applied to the dot products of the queries and the normalized states.
  public init(
    queries: Int, epsilon: Float, scale: Float, trainable: Bool? = nil, name: String = ""
  ) {
    precondition(queries >= 1)
    super.init(
      ccv_cnnp_attention_residual(
        Int32(queries), epsilon, scale, trainable == true ? 1 : (trainable == false ? 0 : -1),
        name))
  }

  /// The block states `[n, ..., channels]` and the partial state `[..., channels]`, which is the
  /// last state. Returns a mixture `[..., channels]` for each query.
  public func callAsFunction(blocks: ModelIOConvertible, partial: ModelIOConvertible) -> [Model.IO]
  {
    let outputs = self(blocks, partial)
    // The C model has an output for each query, which a copy keeps.
    return (0..<Int(ccv_cnnp_model_output_size(cModel))).map { outputs[$0] }
  }
}

/// A message gated into a state: with mix = down [RMSNorm(state), RMSNorm(message)]^T (norms without
/// scales), forget = tanh(mix forget^T) and gain = tanh(mix gain^T), the output is
/// state - forget * state + gain * message. It owns the down projection `[rank, 2 * channels]` and
/// the forget and gain projections `[channels, rank]`, in that order.
public final class MessageGate: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(rank: Int, epsilon: Float, trainable: Bool? = nil, name: String = "") {
    super.init(
      ccv_cnnp_message_gate(
        Int32(rank), epsilon, trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  /// The state and message `[..., channels]`. Returns the gated state, in the state's shape.
  public func callAsFunction(state: ModelIOConvertible, message: ModelIOConvertible) -> Model.IO {
    self(state, message)
  }
}

/// A gated residual over `count` hyper-connection streams `[..., count * channels]` in FP32. Each
/// stream `g` is RMS-normalized and scaled by its norm weights into `n[g]`, and the streams mix
/// into one input for the block, the mean over `g` of sigmoid(up(swish(down(n))))[g] * n[g]. With
/// `hasWriteGate`, it also returns the write gate sigmoid(writeGate(n)) `[..., count]`, the weight
/// of the block's output in each stream. With `hasUpdate`, it first adds the previous block's
/// output times `scale` times its write gate to each stream, and returns the updated streams. It
/// owns the norm weights `[1, count, channels]` in FP32, the down projection
/// `[rank, count * channels]`, the up projection `[count * channels, rank]`, then the write-gate
/// projection `[count, count * channels]`, in that order. It has no backward pass.
public final class GatedResidual: Model {
  // Which call the model takes, nil for a copy, whose C model does not say.
  private let hasUpdate: Bool?

  required init(_ model: OpaquePointer) {
    hasUpdate = nil
    super.init(model)
  }

  /// - Parameters:
  ///   - dataType: The type of the projections, `nil` for the streams' type.
  ///   - outputDataType: The type of the mixed input, `nil` for the projections' type.
  public init(
    count: Int, rank: Int, epsilon: Float, scale: Float, hasWriteGate: Bool, hasUpdate: Bool,
    dataType: DataType? = nil, outputDataType: DataType? = nil, trainable: Bool? = nil,
    name: String = ""
  ) {
    precondition(count >= 1, "count must be positive")
    precondition(rank >= 1, "rank must be positive")
    precondition(epsilon.isFinite && epsilon > 0, "epsilon must be finite and positive")
    precondition(scale.isFinite, "scale must be finite")
    let floatingPoint: [DataType] = [.Float32, .Float16, .BFloat16]
    precondition(
      dataType.map { floatingPoint.contains($0) } ?? true,
      "dataType must be Float32, Float16 or BFloat16")
    precondition(
      outputDataType.map { floatingPoint.contains($0) } ?? true,
      "outputDataType must be Float32, Float16 or BFloat16")
    self.hasUpdate = hasUpdate
    super.init(
      ccv_cnnp_gated_residual(
        Int32(count), Int32(rank), epsilon, scale, hasWriteGate ? 1 : 0, hasUpdate ? 1 : 0,
        dataType?.toC ?? 0, outputDataType?.toC ?? 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  /// The streams `[..., count * channels]` in FP32, for a model without `hasUpdate`. Returns the
  /// mixed input `[..., channels]`, then with `hasWriteGate` the write gate `[..., count]` in FP32.
  public func callAsFunction(streams: ModelIOConvertible) -> (
    input: Model.IO, writeGate: Model.IO?
  ) {
    precondition(hasUpdate != true, "a model with hasUpdate also takes block and writeGate")
    let outputs = self(streams)
    let hasWriteGate = ccv_cnnp_model_output_size(cModel) > 1
    // A single output needs no extraction.
    return (hasWriteGate ? outputs[0] : outputs, hasWriteGate ? outputs[1] : nil)
  }

  /// The streams `[..., count * channels]` in FP32, the previous block's output `[..., channels]`
  /// and its write gate `[..., count]` in FP32, for a model with `hasUpdate`. Returns the mixed
  /// input `[..., channels]`, then with `hasWriteGate` the write gate `[..., count]`, then the
  /// updated streams `[..., count * channels]`, both in FP32.
  public func callAsFunction(
    streams: ModelIOConvertible, block: ModelIOConvertible, writeGate: ModelIOConvertible
  ) -> (input: Model.IO, writeGate: Model.IO?, updatedStreams: Model.IO) {
    precondition(hasUpdate != false, "a model without hasUpdate only takes streams")
    let outputs = self(streams, block, writeGate)
    let hasWriteGate = ccv_cnnp_model_output_size(cModel) > 2
    return (outputs[0], hasWriteGate ? outputs[1] : nil, outputs[hasWriteGate ? 2 : 1])
  }
}

/// A linear layer model.
public final class Dense: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    count: Int, noBias: Bool = false, flags: Functional.GEMMFlag = [], trainable: Bool? = nil,
    name: String = ""
  ) {
    super.init(
      ccv_cnnp_dense(
        Int32(count), noBias ? 1 : 0, Int32(flags.rawValue),
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// A reshape model.
public final class Reshape: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    dimensions: TensorShape, offset: TensorShape? = nil, strides: TensorShape? = nil,
    format: TensorFormat? = nil, name: String = ""
  ) {
    var dimensions = dimensions.dims
    var offset = offset?.dims ?? (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    var strides = strides?.dims ?? (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    let _model = withUnsafePointer(to: &dimensions) { dimensions -> OpaquePointer in
      let dimensions = UnsafeRawPointer(dimensions).assumingMemoryBound(to: Int32.self)
      return withUnsafePointer(to: &offset) { offset -> OpaquePointer in
        let offset = UnsafeRawPointer(offset).assumingMemoryBound(to: Int32.self)
        return withUnsafePointer(to: &strides) { strides -> OpaquePointer in
          let strides = UnsafeRawPointer(strides).assumingMemoryBound(to: Int32.self)
          return ccv_cnnp_reshape(format?.toC ?? 0, dimensions, offset, strides, name)!
        }
      }
    }
    super.init(_model)
  }
}

extension ModelIOConvertible {
  /**
   * Reshape an IO to a new dimension. You cannot reshape data types.
   *
   * - Parameters:
   *   - dimensions: The new dimensions for the input.
   *   - offset: Whether apply certain offset for each dimension.
   *   - strides: What's the stride for each dimension.
   *   - format: What's the new format of the tensor.
   */
  public func reshaped(
    _ dimensions: TensorShape, offset: TensorShape? = nil, strides: TensorShape? = nil,
    format: TensorFormat? = nil
  )
    -> Model.IO
  {
    return Reshape(dimensions: dimensions, offset: offset, strides: strides, format: format)(self)
  }
  /**
   * Reshape an IO to a new dimension. You cannot reshape data types.
   *
   * - Parameters:
   *   - shape: The new dimensions and format for the input.
   *   - offset: Whether apply certain offset for each dimension.
   *   - strides: What's the stride for each dimension.
   *   - format: What's the new format of the tensor.
   */
  public func reshaped(
    _ shape: TensorShapeFormat, offset: TensorShape? = nil, strides: TensorShape? = nil
  )
    -> Model.IO
  {
    return Reshape(dimensions: shape.shape, offset: offset, strides: strides, format: shape.format)(
      self)
  }
}

/// A pad model.
public final class Pad: Model {
  public enum Mode {
    case zero
    case replicate
    case reflect
    public static let clampToEdge: Mode = .replicate
  }
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    _ mode: Mode, begin: TensorShape = [], end: TensorShape = [], name: String = ""
  ) {
    var begin = begin.dims
    var end = end.dims
    let _model = withUnsafePointer(to: &begin) { begin -> OpaquePointer in
      let begin = UnsafeRawPointer(begin).assumingMemoryBound(to: Int32.self)
      return withUnsafePointer(to: &end) { end -> OpaquePointer in
        let end = UnsafeRawPointer(end).assumingMemoryBound(to: Int32.self)
        let type: Int32
        switch mode {
        case .zero:
          type = Int32(CCV_NNC_PAD_ZERO)
        case .replicate:
          type = Int32(CCV_NNC_PAD_REPLICATE)
        case .reflect:
          type = Int32(CCV_NNC_PAD_REFLECT)
        }
        return ccv_cnnp_pad(type, begin, end, name)!
      }
    }
    super.init(_model)
  }
}

extension ModelIOConvertible {
  /**
   * Pad an IO to a new dimension.
   *
   * - Parameters:
   *   - begin: The beginning pad for each dimension.
   *   - end: The end pad for each dimension.
   */
  public func padded(_ mode: Pad.Mode, begin: TensorShape = [], end: TensorShape = []) -> Model.IO {
    return Pad(mode, begin: begin, end: end)(self)
  }
}

/// A identity model.
public final class Identity: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_identity(name))
  }
}

extension ModelIOConvertible {
  /**
   * Identity op for a model IO. This doesn't do anything but to change the order of execution.
   */
  public func identity() -> Model.IO {
    return Identity()(self)
  }
}

/// A permute model.
public final class Permute: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(indices: [Int], name: String = "") {
    var indices = toCDimensions(indices)
    let _model = withUnsafePointer(to: &indices) { indices -> OpaquePointer in
      let indices = UnsafeRawPointer(indices).assumingMemoryBound(to: Int32.self)
      return ccv_cnnp_permute(indices, name)!
    }
    super.init(_model)
  }
}

extension ModelIOConvertible {
  /**
   * Permute an IO according to the indices.
   *
   * - Parameters:
   *   - indices: The dimensions to pick from the input.
   */
  public func permuted(_ indices: Int...)
    -> Model.IO
  {
    return Permute(indices: indices)(self)
  }
}

/// A ReLU activation model.
public final class ReLU: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_relu(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

private typealias _ReLU = ReLU

extension ModelIOConvertible {
  /**
   * Apply ReLU activation to the said IO.
   */
  public func ReLU() -> Model.IO {
    return _ReLU()(self)
  }
}

/// A leaky ReLU activation model.
public final class LeakyReLU: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(negativeSlope: Float, name: String = "") {
    super.init(ccv_cnnp_leaky_relu(negativeSlope, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Apply leaky ReLU activation to the said IO.
   */
  public func leakyReLU(negativeSlope: Float) -> Model.IO {
    return LeakyReLU(negativeSlope: negativeSlope)(self)
  }
}

/// A softmax activation model.
public final class Softmax: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_softmax(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Apply softmax activation to the said IO.
   */
  public func softmax() -> Model.IO {
    return Softmax()(self)
  }
}

/// A sigmoid activation model.
public final class Sigmoid: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_sigmoid(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Apply sigmoid activation to the said IO.
   */
  public func sigmoid() -> Model.IO {
    return Sigmoid()(self)
  }
}

/// Square the positive part of `softCap * tanh(x / softCap)`.
public final class TanhSquaredReLU: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(softCap: Float = 1, name: String = "") {
    super.init(ccv_cnnp_tanh_squared_relu(softCap, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  public func tanhSquaredReLU(softCap: Float = 1) -> Model.IO {
    return TanhSquaredReLU(softCap: softCap)(self)
  }
}

/// A tanh activation model.
public final class Tanh: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameter softCap: The soft cap in softCap * tanh(x / softCap), 1 is the plain tanh.
  public init(softCap: Float = 1, name: String = "") {
    super.init(ccv_cnnp_tanh(softCap, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Apply tanh activation to the said IO, softCap * tanh(x / softCap) with a soft cap.
   */
  public func tanh(softCap: Float = 1) -> Model.IO {
    return Tanh(softCap: softCap)(self)
  }
}

/// A softplus activation model.
public final class Softplus: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_softplus(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Apply softplus activation to the said IO.
   */
  public func softplus() -> Model.IO {
    return Softplus()(self)
  }
}

/// A sin activation model.
public final class Sin: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_sin(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Apply sin to the said IO.
   */
  public func sin() -> Model.IO {
    return Sin()(self)
  }
}

/// A cos activation model.
public final class Cos: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_cos(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Apply cos to the said IO.
   */
  public func cos() -> Model.IO {
    return Cos()(self)
  }
}

/// A swish activation model.
public final class Swish: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(beta: Float = 1, name: String = "") {
    super.init(ccv_cnnp_swish(beta, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// A swish-gated multiply activation model.
public final class SwishMul: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(beta: Float = 1, scale: Float = 1, clamp: Float = 0, name: String = "") {
    var params = CmdParamsFactory.factory.newParams()
    params.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    params.swish_mul.beta = beta
    params.swish_mul.scale = scale
    params.swish_mul.clamp = clamp
    let cmd = ccv_nnc_cmd(CCV_NNC_SWISH_MUL_FORWARD, nil, params, 0)
    var io = ccv_cnnp_cmd_exec_io_t()
    io.type = Int32(CCV_CNNP_IO)
    let inputs = [io, io]
    let outputs = [Int32(CCV_CNNP_IO)]
    super.init(
      ccv_cnnp_cmd_exec(
        cmd, ccv_nnc_no_hint, 0, inputs, Int32(inputs.count), outputs,
        Int32(outputs.count), 0, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ value: T, _ gate: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: value, gate, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func swishMul(
    value: ModelIOConvertible, gate: ModelIOConvertible, beta: Float = 1, scale: Float = 1,
    clamp: Float = 0
  ) -> Model.IO {
    return SwishMul(beta: beta, scale: scale, clamp: clamp)(value, gate)
  }
}

extension ModelIOConvertible {
  /**
   * Apply swish activation to the said IO.
   */
  public func swish(beta: Float = 1) -> Model.IO {
    return Swish(beta: beta)(self)
  }
}

/// A GELU activation model.
public final class GELU: Model {
  public enum Approximate {
    case none
    case tanh
  }

  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(approximate: Approximate = .none, name: String = "") {
    super.init(ccv_cnnp_gelu(approximate == .tanh ? 1 : 0, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

private typealias _GELU = GELU

extension ModelIOConvertible {
  /**
   * Apply GELU activation to the said IO.
   */
  public func GELU(approximate: GELU.Approximate = .none) -> Model.IO {
    return _GELU(approximate: approximate)(self)
  }
}

public final class Transpose: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(_ axisA: Int, _ axisB: Int, name: String = "") {
    super.init(ccv_cnnp_transpose(Int32(axisA), Int32(axisB), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  public func transposed(_ axisA: Int, _ axisB: Int) -> Model.IO {
    return Transpose(axisA, axisB)(self)
  }
}

/// The masked fill model. If the value equal to a given constant, fill with another constant.
public final class MaskedFill: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(equalTo: Float, fillWith: Float, name: String = "") {
    super.init(ccv_cnnp_masked_fill(equalTo, fillWith, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ left: T, _ right: U, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func maskedFill(
    input: ModelIOConvertible, mask: ModelIOConvertible, equalTo: Float, fillWith: Float
  ) -> Model.IO {
    return MaskedFill(equalTo: equalTo, fillWith: fillWith)(input, mask)
  }
}

/// The dropout model.
public final class Dropout: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(probability: Float, entirety: Bool = false, name: String = "") {
    super.init(ccv_cnnp_dropout(probability, entirety ? 1 : 0, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Multiply all values with a constant.
public final class Scalmul: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(_ a: Float, name: String = "") {
    super.init(ccv_cnnp_scalar_mul(a, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func scalmul(left: Float, right: ModelIOConvertible) -> Model.IO {
    return Scalmul(left)(right)
  }
}

/// Batch normalization model.
public final class BatchNorm: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(momentum: Float, epsilon: Float, trainable: Bool? = nil, name: String = "") {
    super.init(
      ccv_cnnp_batch_norm(
        momentum, epsilon, trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Layer normalization model.
public final class LayerNorm: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    epsilon: Float, axis: [Int], elementwiseAffine: Bool = true, scale: Float = 1,
    trainable: Bool? = nil, name: String = ""
  ) {
    let axis32: [Int32] = axis.map { Int32($0) }
    super.init(
      ccv_cnnp_layer_norm(
        epsilon, axis32, Int32(axis.count), elementwiseAffine ? 1 : 0, scale,
        trainable == true ? 1 : (trainable == false ? 0 : -1),
        name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Group normalization model.
public final class GroupNorm: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    axis: Int, groups: Int, epsilon: Float, reduce: [Int], elementwiseAffine: Bool = true,
    trainable: Bool? = nil, name: String = ""
  ) {
    let axis32: [Int32] = reduce.map { Int32($0) }
    super.init(
      ccv_cnnp_group_norm(
        Int32(axis), Int32(groups), epsilon, axis32, Int32(axis32.count), elementwiseAffine ? 1 : 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// RMSNorm model.
public final class RMSNorm: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameters:
  ///   - scale: The scale applied to the output.
  ///   - clip: The factor `scale / rms` never exceeds 1, so the output is the input whenever its
  ///     RMS is within `scale`: an L2 clip at `scale * sqrt(n)`.
  public init(
    epsilon: Float, axis: [Int], elementwiseAffine: Bool = true, scale: Float = 1,
    clip: Bool = false, trainable: Bool? = nil, name: String = ""
  ) {
    let axis32: [Int32] = axis.map { Int32($0) }
    super.init(
      ccv_cnnp_rmsnorm(
        epsilon, axis32, Int32(axis.count), elementwiseAffine ? 1 : 0, scale, clip ? 1 : 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1),
        name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// RMSNorm followed by a complex multiply.
public final class RMSNormCmul: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    epsilon: Float, axis: [Int], elementwiseAffine: Bool = true, trainable: Bool? = nil,
    name: String = ""
  ) {
    let axis32: [Int32] = axis.map { Int32($0) }
    super.init(
      ccv_cnnp_rmsnorm_cmul(
        epsilon, axis32, Int32(axis.count), elementwiseAffine ? 1 : 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1),
        name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, _ multiplier: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, multiplier, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Apply RMSNorm to `x * SiLU(gate)`. For `[B, T, H, D]`, use `axis: [3]` and
/// `scaleAxis: [2, 3]` for a different FP32 scale per head and channel.
/// An empty `scaleAxis` omits the scale.
public final class RMSNormAfterGate: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    epsilon: Float, axis: [Int], scaleAxis: [Int], trainable: Bool? = nil, name: String = ""
  ) {
    precondition(!axis.isEmpty && axis.count <= CCV_NNC_MAX_DIM_ALLOC)
    precondition(scaleAxis.count <= CCV_NNC_MAX_DIM_ALLOC)
    super.init(
      ccv_cnnp_rmsnorm_after_gate(
        epsilon, axis.map { Int32($0) }, Int32(axis.count), scaleAxis.map { Int32($0) },
        Int32(scaleAxis.count), trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, _ gate: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, gate, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// RMSNorm followed by a swish- or sigmoid-gated multiply.
public final class RMSNormGated: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    epsilon: Float, axis: [Int], elementwiseAffine: Bool = true, sigmoid: Bool = false,
    trainable: Bool? = nil,
    name: String = ""
  ) {
    let axis32: [Int32] = axis.map { Int32($0) }
    super.init(
      ccv_cnnp_rmsnorm_gated(
        epsilon, axis32, Int32(axis.count), elementwiseAffine ? 1 : 0,
        sigmoid ? 1 : 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1),
        name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, _ gate: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, gate, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Make the input tensor to be 1-D tensor (respecting N).
public final class Flatten: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_flatten(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Convolution model.
public final class Convolution: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public enum Format {  // These are more understandable names than reuse TensorFormat. We will translate to TensorFormat.
    case OIHW
    case OHWI
  }

  public init(
    groups: Int, filters: Int, filterSize: [Int], dilation: [Int] = [], noBias: Bool = false,
    hint: Hint = Hint(), format: Format? = nil, trainable: Bool? = nil, name: String = ""
  ) {
    let kdim = toCDimensionsArray(filterSize)
    let dilation = toCDimensionsArray(dilation)
    let format: TensorFormat? = format.map {
      switch $0 {
      case .OIHW:
        return TensorFormat.NCHW
      case .OHWI:
        return TensorFormat.NHWC
      }
    }
    super.init(
      ccv_cnnp_convolution(
        Int32(groups), Int32(filters), kdim, dilation, noBias ? 1 : 0, hint.toCHint(),
        format?.toC ?? 0, trainable == true ? 1 : (trainable == false ? 0 : -1), name)
    )
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Convolution Transpose model.
public final class ConvolutionTranspose: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    groups: Int, filters: Int, filterSize: [Int], dilation: [Int] = [], outputPadding: Int = 0,
    noBias: Bool = false, hint: Hint = Hint(), format: Convolution.Format? = nil,
    trainable: Bool? = nil, name: String = ""
  ) {
    let kdim = toCDimensionsArray(filterSize)
    let dilation = toCDimensionsArray(dilation)
    let format: TensorFormat? = format.map {
      switch $0 {
      case .OIHW:
        return TensorFormat.NCHW
      case .OHWI:
        return TensorFormat.NHWC
      }
    }
    super.init(
      ccv_cnnp_convolution_transpose(
        Int32(groups), Int32(filters), kdim, dilation, Int32(outputPadding), noBias ? 1 : 0,
        hint.toCHint(), format?.toC ?? 0, trainable == true ? 1 : (trainable == false ? 0 : -1),
        name)
    )
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// max pooling model.
public final class MaxPool: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(filterSize: [Int] = [], hint: Hint = Hint(), name: String = "") {
    let kdim = toCDimensionsArray(filterSize)
    super.init(ccv_cnnp_max_pool(kdim, hint.toCHint(), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func maxPool(
    _ one: ModelIOConvertible, filterSize: [Int], hint: Hint = Hint()
  ) -> Model.IO {
    return MaxPool(filterSize: filterSize, hint: hint)(one)
  }
}

/// average pooling model.
public final class AveragePool: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(filterSize: [Int] = [], hint: Hint = Hint(), name: String = "") {
    let kdim = toCDimensionsArray(filterSize)
    super.init(ccv_cnnp_average_pool(kdim, hint.toCHint(), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func averagePool(
    _ one: ModelIOConvertible, filterSize: [Int], hint: Hint = Hint()
  ) -> Model.IO {
    return AveragePool(filterSize: filterSize, hint: hint)(one)
  }
}

/// upsample model.
public final class Upsample: Model {
  public enum Mode {
    case nearest
    case bilinear
    var rawValue: Int32 {
      switch self {
      case .nearest:
        return Int32(CCV_NNC_UPSAMPLE_NEAREST)
      case .bilinear:
        return Int32(CCV_NNC_UPSAMPLE_BILINEAR)
      }
    }
  }

  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    _ mode: Mode, widthScale: Float, heightScale: Float, alignCorners: Bool = false,
    name: String = ""
  ) {
    super.init(
      ccv_cnnp_upsample(mode.rawValue, widthScale, heightScale, alignCorners ? 1 : 0, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// reduce sum model.
public final class ReduceSum: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(axis: [Int], name: String = "") {
    precondition(axis.count > 0)
    super.init(ccv_cnnp_reduce_sum(axis.map { Int32($0) }, Int32(axis.count), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// reduce mean model.
public final class ReduceMean: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(axis: [Int], name: String = "") {
    precondition(axis.count > 0)
    super.init(ccv_cnnp_reduce_mean(axis.map { Int32($0) }, Int32(axis.count), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// reduce max model.
public final class ReduceMax: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(axis: [Int], name: String = "") {
    precondition(axis.count > 0)
    super.init(ccv_cnnp_reduce_max(axis.map { Int32($0) }, Int32(axis.count), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// reduce min model.
public final class ReduceMin: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(axis: [Int], name: String = "") {
    precondition(axis.count > 0)
    super.init(ccv_cnnp_reduce_min(axis.map { Int32($0) }, Int32(axis.count), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// reduce norm2 model.
public final class ReduceNorm2: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(axis: [Int], name: String = "") {
    precondition(axis.count > 0)
    super.init(ccv_cnnp_reduce_norm2(axis.map { Int32($0) }, Int32(axis.count), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  public func reduced(_ op: ReduceOp, axis: [Int]) -> Model.IO {
    switch op {
    case .sum:
      return ReduceSum(axis: axis)(self)
    case .mean:
      return ReduceMean(axis: axis)(self)
    case .max:
      return ReduceMax(axis: axis)(self)
    case .min:
      return ReduceMin(axis: axis)(self)
    case .norm2:
      return ReduceNorm2(axis: axis)(self)
    }
  }
}

/// min model.
public final class Min: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_min(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func min(_ left: ModelIOConvertible, _ right: ModelIOConvertible) -> Model.IO {
    return Min()(left, right)
  }
}

/// max model.
public final class Max: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_max(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func max(_ left: ModelIOConvertible, _ right: ModelIOConvertible) -> Model.IO {
    return Max()(left, right)
  }
}

/// Extract model.
public final class Extract: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(_ index: Int, name: String = "") {
    super.init(ccv_cnnp_extract(Int32(index), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  public subscript(index: Int) -> Model.IO {
    return Extract(index)(self)
  }
}

/// Argmax model.
public final class Argmax: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(axis: Int, name: String = "") {
    super.init(ccv_cnnp_argmax(Int32(axis), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  public func argmax(axis: Int) -> Model.IO {
    return Argmax(axis: axis)(self)
  }
}

/// Gumbel argmax model, which samples indices by adding scaled Gumbel noise before argmax.
public final class GumbelArgmax: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(axis: Int, scale: Float = 1, name: String = "") {
    super.init(ccv_cnnp_gumbel_argmax(Int32(axis), scale, name))
  }

  public func callAsFunction(
    _ input: DynamicGraph.AnyTensor, streamContext: StreamContext? = nil
  ) -> DynamicGraph.Tensor<Int32> {
    let outputs = self(inputs: input, streamContext: streamContext)
    return DynamicGraph.Tensor<Int32>(outputs[0])
  }
}

extension ModelIOConvertible {
  public func gumbelArgmax(axis: Int, scale: Float = 1) -> Model.IO {
    return GumbelArgmax(axis: axis, scale: scale)(self)
  }
}

/// Argmin model.
public final class Argmin: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(axis: Int, name: String = "") {
    super.init(ccv_cnnp_argmin(Int32(axis), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ left: T, _ right: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: left, right, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  public func argmin(axis: Int) -> Model.IO {
    return Argmin(axis: axis)(self)
  }
}

/// Concatenate model.
public final class Concat: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(axis: Int, name: String = "") {
    super.init(ccv_cnnp_concat(Int32(axis), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ inputs: T..., streamContext: StreamContext? = nil
  ) -> T {
    precondition(inputs.count >= 2)
    let outputs = self(
      inputs: inputs[0], Array(inputs.suffix(from: 1)), streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func concat(
    axis: Int, _ inputs: ModelIOConvertible..., flags: Model.EnableBits = []
  ) -> Model.IO {
    let concat = Concat(axis: axis)
    concat.flags = flags
    return concat.apply(inputs)
  }

  public static func concat<T: DynamicGraph.TensorGroup>(
    axis: Int, _ inputs: T..., flags: Model.EnableBits = [], streamContext: StreamContext? = nil
  ) -> T {
    let concat = Concat(axis: axis)
    concat.flags = flags
    let outputs = concat(
      inputs: inputs[0], Array(inputs.suffix(from: 1)), streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Chunk model.
public final class Chunk: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(_ numberOfChunks: Int, axis: Int, name: String = "") {
    super.init(ccv_cnnp_chunk(Int32(numberOfChunks), Int32(axis), name))
  }
}

extension ModelIOConvertible {
  public func chunked(_ numberOfChunks: Int, axis: Int) -> [Model.IO] {
    let result = Chunk(numberOfChunks, axis: axis)(self)
    return (0..<numberOfChunks).map { result[$0] }
  }
}

/// LSTM model.
public final class LSTM: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    masked: Bool, hiddenSize: Int, numberOfLayers: Int, projectSize: Int? = nil, bias: Bool = true,
    batchFirst: Bool = true, bidirectional: Bool = false, dropout: Float? = nil,
    trainable: Bool? = nil, name: String = ""
  ) {
    super.init(
      ccv_cnnp_lstm(
        masked ? 1 : 0, Int32(hiddenSize), Int32(projectSize ?? 0), Int32(numberOfLayers),
        bias ? 1 : 0, batchFirst ? 1 : 0, bidirectional ? 1 : 0, dropout ?? 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ x: T, mask: U, streamContext: StreamContext? = nil
  ) -> T where U.ElementNumeric == Int32, T.AnyTensor == U.AnyTensor {
    let outputs = self(inputs: x, mask, streamContext: streamContext)
    return T(outputs[0])
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ x: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: x, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Embedding model.
public final class Embedding: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init<T: TensorNumeric>(
    _ dataType: T.Type, vocabularySize: Int, embeddingSize: Int, trainable: Bool? = nil,
    name: String = ""
  ) {
    super.init(
      ccv_cnnp_embedding(
        T.dataType.toC, Int32(vocabularySize), Int32(embeddingSize),
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ x: U, streamContext: StreamContext? = nil
  ) -> T where U.ElementNumeric == Int32, T.AnyTensor == U.AnyTensor {
    let outputs = self(inputs: x, streamContext: streamContext)
    return T(outputs[0])
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ x: U, streamContext: StreamContext? = nil
  ) -> T where U.ElementNumeric == Float32, T.AnyTensor == U.AnyTensor {
    let outputs = self(inputs: x, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// IndexSelect model.
public final class IndexSelect: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_index_select(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ x: T, index: U, streamContext: StreamContext? = nil
  ) -> T where U.ElementNumeric == Int32, T.AnyTensor == U.AnyTensor {
    let outputs = self(inputs: x, index, streamContext: streamContext)
    return T(outputs[0])
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ x: T, index: U, streamContext: StreamContext? = nil
  ) -> T where U.ElementNumeric == Float32, T.AnyTensor == U.AnyTensor {
    let outputs = self(inputs: x, index, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension Functional {
  public static func indexSelect(
    input: ModelIOConvertible, index: ModelIOConvertible
  ) -> Model.IO {
    return IndexSelect()(input, index)
  }
}

/// DatatypeConversion model.
public final class DatatypeConversion: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(_ dataType: DataType?, sameAsLast: Bool = false, name: String = "") {
    super.init(ccv_cnnp_datatype_conversion(dataType?.toC ?? 0, sameAsLast ? 1 : 0, name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ x: T, sameAs: U, streamContext: StreamContext? = nil
  ) -> U where T.AnyTensor == U.AnyTensor {
    let outputs = self(inputs: x, sameAs, streamContext: streamContext)
    return U(outputs[0])
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ x: T, of type: U.ElementNumeric.Type, sameAs: U.Type = U.self,
    streamContext: StreamContext? = nil
  ) -> U where T.AnyTensor == U.AnyTensor {
    let outputs = self(inputs: x, streamContext: streamContext)
    return U(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Convert an IO to a new datatype.
   *
   * - Parameters:
   *   - datatype: The new datatype for the input.
   */
  public func to(_ dataType: DataType) -> Model.IO {
    return DatatypeConversion(dataType)(self)
  }
  /**
   * Convert an IO to a new datatype.
   *
   * - Parameters:
   *   - of: The other ModelIO which will share the same input.
   */
  public func to(of other: ModelIOConvertible) -> Model.IO {
    return DatatypeConversion(nil, sameAsLast: true)(self, other)
  }
}

/// "Making" contiguous model.
public final class Contiguous: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_contiguous(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ x: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: x, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Make the output contiguous in memory.
   */
  public func contiguous() -> Model.IO {
    return Contiguous()(self)
  }
}

/// "Making" copy model.
public final class Copy: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(name: String = "") {
    super.init(ccv_cnnp_copy(name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ x: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: x, streamContext: streamContext)
    return T(outputs[0])
  }
}

extension ModelIOConvertible {
  /**
   * Make the output contiguous in memory.
   */
  public func copied() -> Model.IO {
    return Copy()(self)
  }
}

extension ModelIOConvertible {
  func clamped(
    min: Float?, max: Float?
  ) -> Model.IO {
    precondition(min != nil || max != nil)
    return Model(ccv_cnnp_clamp(min ?? Float.nan, max ?? Float.nan, nil))(self)
  }

  /// Clamp the given model IO between two values.
  public func clamped(_ range: ClosedRange<Float>)
    -> Model.IO
  {
    return clamped(min: range.lowerBound, max: range.upperBound)
  }

  /// Clamp the given model IO with a lower bound.
  public func clamped(_ range: PartialRangeFrom<Float>)
    -> Model.IO
  {
    return clamped(min: range.lowerBound, max: nil)
  }

  /// Clamp the given model IO with an upper bound.
  public func clamped(_ range: PartialRangeThrough<Float>)
    -> Model.IO
  {
    return clamped(min: nil, max: range.upperBound)
  }
}

/// Parameter model.
public final class Parameter<Element: TensorNumeric>: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    _ kind: DeviceKind, format: TensorFormat, shape: TensorShape, initBound: Float = 0,
    trainable: Bool? = nil, name: String = ""
  ) {
    super.init(
      ccv_cnnp_parameter(
        toCTensorParams(kind, dataType: Element.dataType, format: format, shape: shape), initBound,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public init(
    _ kind: DeviceKind, _ dimensionFormat: TensorShapeFormat, initBound: Float = 0,
    trainable: Bool? = nil, name: String = ""
  ) {
    super.init(
      ccv_cnnp_parameter(
        toCTensorParams(
          kind, dataType: Element.dataType, format: dimensionFormat.format,
          shape: dimensionFormat.shape), initBound,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }
}

extension Parameter: ModelIOConvertible {
  public var io: Model.IO {
    return apply([])
  }
}

/// Scalar model.
public final class Scalar: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init<Element: TensorNumeric>(
    _ kind: DeviceKind, format: TensorFormat, value: Float, of: Element.Type = Element.self,
    name: String = ""
  ) {
    super.init(ccv_cnnp_scalar(kind.toC, format.toC, Element.dataType.toC, value, name))
  }

  init(value: Float, name: String = "") {
    super.init(ccv_cnnp_scalar(0, 0, 0, value, name))
  }
}

/// Variable model.
public final class Variable<Element: TensorNumeric>: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    _ kind: DeviceKind, format: TensorFormat, shape: TensorShape, name: String = ""
  ) {
    super.init(
      ccv_cnnp_variable(
        toCTensorParams(kind, dataType: Element.dataType, format: format, shape: shape), name))
  }

  public init(
    _ kind: DeviceKind, _ dimensionFormat: TensorShapeFormat, name: String = ""
  ) {
    super.init(
      ccv_cnnp_variable(
        toCTensorParams(
          kind, dataType: Element.dataType, format: dimensionFormat.format,
          shape: dimensionFormat.shape), name))
  }

  public func full(_ value: Float) -> Model.IO {
    return Model(ccv_cnnp_set(value, nil))(self)
  }
}

extension Variable: ModelIOConvertible {
  public var io: Model.IO {
    return apply([])
  }
}

extension ModelIOConvertible {
  /// Move the value to another Model.IO. This is a special operation that can perform optimizations
  /// violates SSA. Use it with extreme care.
  public func moved(
    to output: ModelIOConvertible, flags: Model.EnableBits = [], name: String = ""
  )
    -> Model.IO
  {
    let move = Model(ccv_cnnp_move(name))
    move.flags = flags
    return move(self, output)
  }
}

/// Scaled-dot-product-attention model.
public final class ScaledDotProductAttention: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameters:
  ///   - hasAttentionSinks: An input after the attention mask holds the sinks: a scalar, one for
  ///     each query head, or one for each query and head as `[batch, R, Hq]`.
  ///   - hasRelativeBias: An input after the sinks holds a relative-position bias
  ///     `[batch, R, Hq, extent]`: the key `d` positions before a query's own, for
  ///     `0 <= d < extent`, adds the query's bias at `d` to its score.
  public init(
    scale: Float, isCausal: Bool = false, hasAttentionMask: Bool = false,
    hasAttentionSinks: Bool = false, hasRelativeBias: Bool = false,
    isVariableLength: Bool = false,
    maxSequenceLength: (query: Int, keyValue: Int)? = nil,
    slidingWindow: Int = 0, useHadamard: Bool = false, flags: Functional.GEMMFlag = [],
    multiHeadOutputProjectionFused: Bool = false,
    noBias: Bool = false, trainable: Bool? = nil, name: String = ""
  ) {
    precondition(
      !isVariableLength || maxSequenceLength != nil,
      "maxSequenceLength must be provided for variable-length scaled dot product attention")
    precondition(
      !isVariableLength || !hasAttentionMask,
      "variable-length scaled dot product attention does not support attentionMask")
    precondition(
      !isVariableLength || !multiHeadOutputProjectionFused,
      "variable-length scaled dot product attention does not support multiHeadOutputProjectionFused")
    precondition(slidingWindow >= 0, "slidingWindow must be non-negative")
    precondition(
      slidingWindow == 0 || isCausal,
      "slidingWindow requires causal scaled dot product attention")
    precondition(
      slidingWindow == 0 || !isVariableLength,
      "variable-length scaled dot product attention does not support slidingWindow")
    precondition(slidingWindow <= Int(Int32.max), "slidingWindow must fit in Int32")
    precondition(
      !hasRelativeBias || !isVariableLength,
      "variable-length scaled dot product attention does not support a relative-position bias")
    let maxSequenceLength = maxSequenceLength ?? (query: 0, keyValue: 0)
    super.init(
      ccv_cnnp_scaled_dot_product_attention(
        scale, isCausal ? 1 : 0, hasAttentionMask ? 1 : 0, isVariableLength ? 1 : 0,
        Int32(maxSequenceLength.query), Int32(maxSequenceLength.keyValue), Int32(flags.rawValue),
        useHadamard ? 1 : 0,
        hasAttentionSinks ? 1 : 0, Int32(slidingWindow), hasRelativeBias ? 1 : 0,
        multiHeadOutputProjectionFused ? 1 : 0, noBias ? 1 : 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    queries q: T, keys k: T, values v: T, attentionMask: T? = nil,
    attentionSinks: T? = nil, sequenceOffsets: (query: T, keyValue: T)? = nil,
    streamContext: StreamContext? = nil
  ) -> T {
    precondition(
      attentionMask == nil || sequenceOffsets == nil,
      "attentionMask and sequenceOffsets cannot both be provided")
    if let attentionSinks {
      if let sequenceOffsets = sequenceOffsets {
        let outputs = self(
          inputs: q, k, v, sequenceOffsets.query, sequenceOffsets.keyValue, attentionSinks,
          streamContext: streamContext)
        return T(outputs[0])
      } else if let attentionMask = attentionMask {
        let outputs = self(inputs: q, k, v, attentionMask, attentionSinks, streamContext: streamContext)
        return T(outputs[0])
      } else {
        let outputs = self(inputs: q, k, v, attentionSinks, streamContext: streamContext)
        return T(outputs[0])
      }
    } else {
      if let sequenceOffsets = sequenceOffsets {
        let outputs = self(
          inputs: q, k, v, sequenceOffsets.query, sequenceOffsets.keyValue,
          streamContext: streamContext)
        return T(outputs[0])
      } else if let attentionMask = attentionMask {
        let outputs = self(inputs: q, k, v, attentionMask, streamContext: streamContext)
        return T(outputs[0])
      } else {
        let outputs = self(inputs: q, k, v, streamContext: streamContext)
        return T(outputs[0])
      }
    }
  }
}

/// Forward-only, parameter-free Sol approximate attention with exactly three inputs: Q, K, V.
///
/// Inputs must have the same contiguous rank-4 NHWC `[N, T, H, D]` shape. Output
/// retains that shape and separate heads; no layout conversion is implicit.
/// `approximationRange` is half-open and applies to both Q and KV. Only query
/// groups and KV blocks wholly within the range may use summaries; protected
/// and boundary-crossing interactions remain token-level. `localBlockRadius`
/// must be at least one and keeps neighboring KV blocks exact.
///
/// `scale` and `tau` must be finite. Zero and negative scales are supported;
/// `tau = 0` does not request dense attention. Use `ScaledDotProductAttention`
/// for dense attention.
///
/// CPU supports FP32 and general positive head, block, and query dimensions.
/// MPS requires FP16, D=128, block/query sizes in {16, 32, 64}, and query size
/// no larger than KV block size. MPS selects INT8 on neural-accelerator hardware
/// and floating-point SIMD otherwise. `.disableMFANeuralAccelerators` selects
/// the latter; it is distinct from `.disableMFAAppleNeuralEngine` (ANE).
///
/// CUDA, backward, causal/masked attention, GQA, unequal-length cross-attention,
/// and noncontiguous inputs are unsupported. There is no fallback to another op.
public final class SolAttention: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    scale: Float, tau: Float, approximationRange: Range<Int>, blockSize: Int = 64,
    queryBlockSize: Int? = nil, localBlockRadius: Int = 1, name: String = ""
  ) {
    precondition(scale.isFinite && tau.isFinite)
    precondition(blockSize > 0 && localBlockRadius >= 1)
    precondition(queryBlockSize == nil || queryBlockSize! > 0)
    precondition(approximationRange.lowerBound >= 0)
    var params = CmdParamsFactory.factory.newParams()
    params.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    params.sol_attention.scale = scale
    params.sol_attention.tau = tau
    params.sol_attention.block_size = Int32(blockSize)
    params.sol_attention.approximation_start = Int32(approximationRange.lowerBound)
    params.sol_attention.approximation_end = Int32(approximationRange.upperBound)
    params.sol_attention.query_block_size = Int32(queryBlockSize ?? blockSize)
    params.sol_attention.local_block_radius = Int32(localBlockRadius)
    let cmd = ccv_nnc_cmd(CCV_NNC_SOL_ATTENTION_FORWARD, nil, params, 0)
    var io = ccv_cnnp_cmd_exec_io_t()
    io.type = Int32(CCV_CNNP_IO)
    let inputs = [io, io, io]
    let outputs = [Int32(CCV_CNNP_IO)]
    super.init(
      ccv_cnnp_cmd_exec(
        cmd, ccv_nnc_no_hint, 0, inputs, Int32(inputs.count), outputs, Int32(outputs.count),
        0, name))
  }
}

/// Scaled-dot-product arg partition model. With `sortIndices`, selected valid row
/// IDs are sorted ascending, followed by -1 padding.
public final class ScaledDotProductArgPartition: Model {
  /// Candidate pools contain Int32 block IDs shaped [queries, count].
  /// `size` is the number of key rows per block; `count` is the pool capacity.
  public enum CandidatePool {
    /// Adds a second output containing sorted block IDs padded with -1.
    /// The producer's own row selection remains unrestricted by the pool.
    case produce(size: Int, count: Int)
    /// Adds a fourth input containing block IDs that restrict row selection.
    /// Rows within those blocks remain subject to the causal limit.
    case consume(size: Int, count: Int)
  }

  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    kth: Int, scale: Float, isCausal: Bool, compressionRatio: Int, queryOffset: Int,
    sortIndices: Bool = false, candidatePool: CandidatePool? = nil,
    trainable: Bool? = nil, name: String = ""
  ) {
    precondition(kth > 0, "kth must be positive")
    precondition(compressionRatio > 0, "compressionRatio must be positive")
    var params = CmdParamsFactory.factory.newParams()
    params.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    params.scaled_dot_product_arg_partition.scale = scale
    params.scaled_dot_product_arg_partition.kth = Int32(kth)
    params.scaled_dot_product_arg_partition.is_causal = isCausal ? 1 : 0
    params.scaled_dot_product_arg_partition.compression_ratio = Int32(compressionRatio)
    params.scaled_dot_product_arg_partition.query_offset = Int32(queryOffset)
    params.scaled_dot_product_arg_partition.sort_indices = sortIndices ? 1 : 0
    var inputCount = 3
    var outputCount = 1
    if let candidatePool = candidatePool {
      let size: Int
      let count: Int
      switch candidatePool {
      case .produce(let blockSize, let poolCount):
        size = blockSize
        count = poolCount
        outputCount = 2
      case .consume(let blockSize, let poolCount):
        size = blockSize
        count = poolCount
        inputCount = 4
      }
      precondition(size > 0 && count > 0, "candidate pool block size and count must be positive")
      params.scaled_dot_product_arg_partition.candidate_block_size = Int32(size)
      params.scaled_dot_product_arg_partition.candidate_kth = Int32(count)
    }
    let cmd = ccv_nnc_cmd(CCV_NNC_SCALED_DOT_PRODUCT_ARG_PARTITION_FORWARD, nil, params, 0)
    var io = ccv_cnnp_cmd_exec_io_t()
    io.type = Int32(CCV_CNNP_IO)
    let inputs = Array(repeating: io, count: inputCount)
    let outputs = Array(repeating: Int32(CCV_CNNP_IO), count: outputCount)
    super.init(
      ccv_cnnp_cmd_exec(
        cmd, ccv_nnc_no_hint, 0, inputs, Int32(inputs.count), outputs, Int32(outputs.count),
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }
}

/// Sparse indexed attention model.
public final class SparseIndexedAttention: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    scale: Float, isCausal: Bool = false, hasAttentionSinks: Bool = false,
    slidingWindow: Int = 0, blockSize: Int = 1,
    trainable: Bool? = nil, name: String = ""
  ) {
    precondition(blockSize >= 1, "blockSize must be positive")
    precondition(blockSize == 1 || (isCausal && slidingWindow == 0), "blocks need causal, unwindowed rows")
    var params = CmdParamsFactory.factory.newParams()
    params.size.dim = (1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    params.sparse_indexed_attention.scale = scale
    params.sparse_indexed_attention.is_causal = isCausal ? 1 : 0
    params.sparse_indexed_attention.attention_sinks = hasAttentionSinks ? 1 : 0
    params.sparse_indexed_attention.sliding_window = Int32(slidingWindow)
    // Each sparse index selects blockSize rows; dense rows are the query's incomplete block.
    params.sparse_indexed_attention.block_size = Int32(blockSize)
    let cmd = ccv_nnc_cmd(CCV_NNC_SPARSE_INDEXED_ATTENTION_FORWARD, nil, params, 0)
    var io = ccv_cnnp_cmd_exec_io_t()
    io.type = Int32(CCV_CNNP_IO)
    let inputCount = hasAttentionSinks ? 7 : 6
    let inputs = Array(repeating: io, count: inputCount)
    let outputs = [Int32(CCV_CNNP_IO)]
    super.init(
      ccv_cnnp_cmd_exec(
        cmd, ccv_nnc_no_hint, 0, inputs, Int32(inputs.count), outputs, Int32(outputs.count),
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }
}

/// Debug model.
public final class Debug: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    name: String = "",
    _ callback: @escaping ([AnyTensor?], StreamContext?) -> Void
  ) {
    let underlying = Wrapped(callback)
    super.init(
      ccv_cnnp_debug(
        { inputs, inputSize, stream, context in
          let callback = Unmanaged<Wrapped<([AnyTensor?], StreamContext?) -> Void>>.fromOpaque(
            context!
          ).takeUnretainedValue().value
          callback(
            (0..<Int(inputSize)).map {
              inputs![$0].map { AnyTensorStorage($0, selfOwned: false).toAnyTensor() }
            }, stream.map { StreamContext(stream: $0, selfOwned: false) })
        }, Unmanaged.passRetained(underlying).toOpaque(),
        { context in
          guard let context = context else { return }
          Unmanaged<Wrapped<([AnyTensor?], StreamContext?) -> Void>>.fromOpaque(context).release()
        },
        { context in
          guard let context = context else { return nil }
          return Unmanaged<Wrapped<([AnyTensor?], StreamContext?) -> Void>>.fromOpaque(context)
            .retain().toOpaque()
        }, name))
  }
}

extension ModelIOConvertible {
  /// Move the value to another Model.IO. This is a special operation that can perform optimizations
  /// violates SSA. Use it with extreme care.
  public func debug(name: String = "", _ callback: @escaping ([AnyTensor?], StreamContext?) -> Void)
    -> Model.IO
  {
    return Debug(name: name, callback)(self)
  }
}

/// Custom model.
public final class CustomModel: Model {
  required init(_ model: OpaquePointer) {
    isa = ccv_nnc_cmd_vtab_t()
    super.init(model)
  }

  public enum IOType {
    case inputOrOutput
    case noTensor
    case tensorNotOutput
    case sharedTensor(ccv_cnnp_cmd_exec_io_init_state_t)
    case sharedTensorAsTrainable(ccv_cnnp_cmd_exec_io_init_state_t)
  }

  private var isa: ccv_nnc_cmd_vtab_t

  public init(
    inputs: [IOType], outputs: [IOType], hint: Hint, trainable: Bool? = nil, name: String = "",
    shapeInference: @convention(c) (
      _: ccv_nnc_cmd_t, _: UnsafePointer<ccv_nnc_tensor_param_t>?, _: Int32, _: ccv_nnc_hint_t,
      _: UnsafeMutablePointer<ccv_nnc_tensor_param_t>?, _: Int32
    ) -> Void,
    execute: @convention(c) (
      _: ccv_nnc_cmd_t, _: ccv_nnc_hint_t, _: Int32,
      _: UnsafePointer<UnsafeMutablePointer<ccv_nnc_tensor_t>?>?, _: Int32,
      _: UnsafePointer<UnsafeMutablePointer<ccv_nnc_tensor_t>?>?, _: Int32, _: OpaquePointer?
    ) -> Int32
  ) {
    isa = ccv_nnc_cmd_vtab_s()
    isa.tensor_auto = shapeInference
    isa.exec = execute
    let cmd = ccv_nnc_cmd(UInt32(CCV_NNC_CUSTOM_FORWARD), &isa, ccv_nnc_cmd_param_t(), 0)
    let cInputs: [ccv_cnnp_cmd_exec_io_t] = inputs.map {
      var io = ccv_cnnp_cmd_exec_io_t()
      switch $0 {
      case .inputOrOutput:
        io.type = Int32(CCV_CNNP_IO)
      case .noTensor:
        io.type = Int32(CCV_CNNP_NO_TENSOR)
      case .tensorNotOutput:
        io.type = Int32(CCV_CNNP_TENSOR_NOT_OUTPUT)
      case .sharedTensor(let init_state):
        io.type = Int32(CCV_CNNP_INIT_SHARED_TENSOR)
        io.init_state = init_state
      case .sharedTensorAsTrainable(let init_state):
        io.type = Int32(CCV_CNNP_INIT_SHARED_TENSOR_AS_TRAINABLE)
        io.init_state = init_state
      }
      return io
    }
    let cOutputs: [Int32] = outputs.map {
      switch $0 {
      case .inputOrOutput:
        return Int32(CCV_CNNP_IO)
      case .noTensor:
        return Int32(CCV_CNNP_NO_TENSOR)
      case .tensorNotOutput:
        return Int32(CCV_CNNP_TENSOR_NOT_OUTPUT)
      case .sharedTensor(_):
        return Int32(CCV_CNNP_INIT_SHARED_TENSOR)
      case .sharedTensorAsTrainable(_):
        return Int32(CCV_CNNP_INIT_SHARED_TENSOR_AS_TRAINABLE)
      }
    }
    super.init(
      ccv_cnnp_cmd_exec(
        cmd, hint.toCHint(), 0, cInputs, Int32(inputs.count), cOutputs, Int32(outputs.count),
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }
}

/// Sort model.
public final class Sort: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(
    axis: Int, descending: Bool, name: String = ""
  ) {
    super.init(
      ccv_cnnp_sort(
        Int32(axis), descending ? 1 : 0, name))
  }
}

extension ModelIOConvertible {
  /**
   * Sort the input, it returns two values, sorted value, and indices.
   *
   * - Parameters:
   *   - axis: Which axis to sort.
   *   - descending: Whether to sort in descending order.
   */
  public func sorted(axis: Int, descending: Bool) -> Model.IO {
    return Sort(axis: axis, descending: descending)(self)
  }
}

/// Partition model.
public final class Partition: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(kth: Int, axis: Int, descending: Bool, name: String = "") {
    super.init(
      ccv_cnnp_partition(Int32(kth), Int32(axis), descending ? 1 : 0, name))
  }
}

extension ModelIOConvertible {
  /**
   * Partition the input, it returns two values, first kth values, and indices.
   *
   * - Parameters:
   *   - kth: How many elements to be partitioned.
   *   - axis: Which axis to sort.
   *   - descending: Whether to sort in descending order.
   */
  public func partitioned(kth: Int, axis: Int, descending: Bool) -> Model.IO {
    return Partition(kth: kth, axis: axis, descending: descending)(self)
  }
}

/// ScatterAdd model. It takes the rows and their output indices, then optionally an addend of the
/// output's shape and its gate logits, one per output row, which may be a column of a wider tensor:
/// the output is the scattered sum plus sigmoid(gate) * addend, or plus the addend without a gate,
/// as a mixture of experts adds its gated shared expert to the routed rows. The addend and the gate
/// have the rows' type, and the backward pass does not take them.
public final class ScatterAdd: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(count: Int, countPerOutput: Int? = nil, name: String = "") {
    super.init(
      ccv_cnnp_scatter_add(Int32(count), Int32(countPerOutput ?? 0), name))
  }
}

extension Functional {
  public static func scatterAdd(
    count: Int, countPerOutput: Int? = nil, _ input: ModelIOConvertible,
    index: ModelIOConvertible, addend: ModelIOConvertible? = nil, gate: ModelIOConvertible? = nil
  )
    -> Model.IO
  {
    return scatterAdd(
      count: count, countPerOutput: countPerOutput, input: input, index: index, addend: addend,
      gate: gate)
  }

  public static func scatterAdd(
    count: Int, countPerOutput: Int? = nil, input: ModelIOConvertible,
    index: ModelIOConvertible, addend: ModelIOConvertible? = nil, gate: ModelIOConvertible? = nil
  )
    -> Model.IO
  {
    precondition(gate == nil || addend != nil, "gate needs an addend")
    let inputs: [ModelIOConvertible] = [input, index] + [addend, gate].compactMap { $0 }
    return ScatterAdd(count: count, countPerOutput: countPerOutput)(inputs)
  }
}

/// UniqueConsecutive model.
public final class UniqueConsecutive: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  public init(count: Int, name: String = "") {
    super.init(
      ccv_cnnp_unique_consecutive(Int32(count), name))
  }
}

extension ModelIOConvertible {
  /**
   * Unique consecutive in the input, it returns two values, the unique values and the counts.
   *
   * - Parameters:
   *   - count: How many unique elements there will be roughly.
   */
  public func uniqueConsecutive(count: Int) -> Model.IO {
    return UniqueConsecutive(count: count)(self)
  }
}

/// A segmented linear layer model that makes more sense in the lenses of MoE.
public final class SegmentedDense: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameter sharedExpertFused: Also take a shared expert's activation after the counts and
  ///   return its projection (`count` outputs, with its own weights after the experts') as a
  ///   second output. Decode can evaluate both in one dispatch.
  public init(
    segments: Int, count: Int, noBias: Bool = false, flags: Functional.GEMMFlag = [],
    functional: Bool = false, sharedExpertFused: Bool = false, trainable: Bool? = nil,
    name: String = ""
  ) {
    precondition(!sharedExpertFused || !functional)
    super.init(
      ccv_cnnp_segmented_dense(
        Int32(segments), Int32(count), noBias ? 1 : 0, Int32(flags.rawValue),
        functional ? 1 : 0, sharedExpertFused ? 1 : 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ input: T, indices: U, counts: U, streamContext: StreamContext? = nil
  ) -> T where U.ElementNumeric == Int32, T.AnyTensor == U.AnyTensor {
    let outputs = self(inputs: input, indices, counts, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Gate and up projections followed by optionally clamped or soft-capped SwiGLU.
public final class SwiGLU: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameters:
  ///   - gateSoftCap: When positive, the gate's linear factor is
  ///     `gateSoftCap * tanh(gate / gateSoftCap)`, while the sigmoid reads the gate itself.
  ///   - upSoftCap: When positive, the up projection is `upSoftCap * tanh(up / upSoftCap)`.
  public init(
    count: Int, clamp: Float = 0, gateSoftCap: Float = 0, upSoftCap: Float = 0,
    trainable: Bool? = nil, name: String = ""
  ) {
    super.init(
      ccv_cnnp_swiglu(
        Int32(count), clamp, gateSoftCap, upSoftCap,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup>(
    _ input: T, streamContext: StreamContext? = nil
  ) -> T {
    let outputs = self(inputs: input, streamContext: streamContext)
    return T(outputs[0])
  }
}

/// Two segmented expert projections followed by weighted, clamped or soft-capped SwiGLU.
/// With `sharedExpertFused`, it also takes a shared expert's activation after the route weights (then
/// its gate and up weights when functional), and returns that expert's SwiGLU, clamped and
/// soft-capped the same way, as a second output. Without `functional`, the model owns the shared
/// expert's gate and up weights, `count` rows each, after the routed ones.
public final class SegmentedSwiGLU: Model {
  required init(_ model: OpaquePointer) {
    super.init(model)
  }

  /// - Parameters:
  ///   - gateSoftCap: When positive, the gate's linear factor is
  ///     `gateSoftCap * tanh(gate / gateSoftCap)`, while the sigmoid reads the gate itself.
  ///   - upSoftCap: When positive, the up projection is `upSoftCap * tanh(up / upSoftCap)`.
  public init(
    segments: Int, count: Int, clamp: Float = 0, gateSoftCap: Float = 0, upSoftCap: Float = 0,
    functional: Bool = false, sharedExpertFused: Bool = false, trainable: Bool? = nil,
    name: String = ""
  ) {
    super.init(
      ccv_cnnp_segmented_swiglu(
        Int32(segments), Int32(count), clamp, gateSoftCap, upSoftCap, functional ? 1 : 0,
        sharedExpertFused ? 1 : 0,
        trainable == true ? 1 : (trainable == false ? 0 : -1), name))
  }

  public func callAsFunction<T: DynamicGraph.TensorGroup, U: DynamicGraph.TensorGroup>(
    _ input: T, indices: U, counts: U, weight: T,
    streamContext: StreamContext? = nil
  ) -> T where U.ElementNumeric == Int32, T.AnyTensor == U.AnyTensor {
    let outputs = self(inputs: input, indices, counts, weight, streamContext: streamContext)
    return T(outputs[0])
  }
}
