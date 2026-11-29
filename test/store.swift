import NNC
import XCTest
import C_nnc
import Foundation

#if canImport(SQLite3)
  import SQLite3
#else
  import _SQLite3Shims
#endif

final class StoreTests: XCTestCase {
  private func removeFiles(_ paths: String...) {
    for path in paths {
      try? FileManager.default.removeItem(atPath: path)
    }
  }

  private func trailerOffset(_ path: String) -> UInt64 {
    guard let fp = fopen(path, "rb") else { return 0 }
    defer { fclose(fp) }
    guard fseek(fp, 60, SEEK_SET) == 0 else { return 0 }
    var bytes = [UInt8](repeating: 0, count: 4)
    let readBytes = bytes.withUnsafeMutableBytes { fread($0.baseAddress, 1, 4, fp) }
    guard readBytes == 4 else { return 0 }
    return bytes.reduce(UInt64(0)) { ($0 << 8) | UInt64($1) }
  }

  func testReadNonexistTensor() throws {
    let graph = DynamicGraph()
    let variable = graph.variable()
    var result = true
    graph.openStore("test/nonexist.db") { store in
      result = store.read("a", variable: variable)
    }
    XCTAssertFalse(result)
  }

  func testReadExistTensorWithShape() throws {
    let graph = DynamicGraph()
    let variable: DynamicGraph.Tensor<Float32> = graph.variable(.CPU, .C(2))
    variable[0] = 0
    variable[1] = 0
    graph.openStore("test/some_variables.db") { store in
      store.read("b", variable: variable)
      let b = store.read(like: "b")!
      XCTAssertEqual(b.shape[0], 2)
    }
    XCTAssertEqual(variable[0], 1.1)
    XCTAssertEqual(variable[1], 2.2)
  }

  func testReadExistTensorWithoutShape() throws {
    let graph = DynamicGraph()
    let variable = graph.variable()
    graph.openStore("test/some_variables.db") { store in
      store.read("b", variable: variable)
    }
    let varf = DynamicGraph.Tensor<Float32>(variable)
    XCTAssertEqual(varf[0], 1.1)
    XCTAssertEqual(varf[1], 2.2)
  }

  func testReadExistRawTensor() throws {
    let graph = DynamicGraph()
    var tensor: AnyTensor? = nil
    graph.openStore("test/some_variables.db") { store in
      tensor = store.read("b")
    }
    let varf = Tensor<Float32>(tensor!)
    XCTAssertEqual(varf[0], 1.1)
    XCTAssertEqual(varf[1], 2.2)
  }

  func testReadExistTensorGroupWithoutShape() throws {
    let graph = DynamicGraph()
    let variable1 = graph.variable()
    let variable2 = graph.variable()
    let group = DynamicGraph.Group(variable1, variable2)
    graph.openStore("test/some_variables.db") { store in
      store.read("c", variable: group)
    }
    let varf1 = DynamicGraph.Tensor<Float32>(group[0])
    let varf2 = DynamicGraph.Tensor<Float32>(group[1])
    XCTAssertEqual(varf1[0], 1.1)
    XCTAssertEqual(varf1[1], 2.2)
    XCTAssertEqual(varf2[0], 3.3)
    XCTAssertEqual(varf2[1], 4.4)
  }

  func testWriteTensorAndReadBack() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float32> = Tensor(.CPU, .C(2))
    tensor[0] = 2.2
    tensor[1] = 1.1
    var readout: AnyTensor? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor)
      readout = store.read("a")
    }
    let varf = Tensor<Float32>(readout!)
    XCTAssertEqual(varf[0], 2.2)
    XCTAssertEqual(varf[1], 1.1)
  }

  func testWriteTensorConstantAndReadBack() throws {
    let graph = DynamicGraph()
    let constant: DynamicGraph.Tensor<Float32> = graph.constant(.CPU, .C(2))
    constant[0] = 3.3
    constant[1] = 4.4
    let variable = graph.variable()
    graph.openStore("test/tmp.db") { store in
      store.write("b", variable: constant)
    }
    graph.openStore("test/tmp.db") { store in
      store.read("b", variable: variable)
    }
    let varf = DynamicGraph.Tensor<Float32>(variable)
    XCTAssertEqual(3.3, varf[0])
    XCTAssertEqual(4.4, varf[1])
  }

  func testWriteTensorsAndRetrieveKeys() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float32> = Tensor(.CPU, .C(2))
    tensor[0] = 2.2
    tensor[1] = 1.1
    var keys: [String]? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor)
      store.write("b", tensor: tensor)
      keys = store.keys
    }
    XCTAssertEqual(keys![0], "a")
    XCTAssertEqual(keys![1], "b")
  }

  func testWriteTensorReadBackAndDelete() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float32> = Tensor(.CPU, .C(2))
    tensor[0] = 2.2
    tensor[1] = 1.1
    var readout1: AnyTensor? = nil
    var readout2: AnyTensor? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor)
      readout1 = store.read("a")
      store.remove("a")
      readout2 = store.read("a")
    }
    let varf = Tensor<Float32>(readout1!)
    XCTAssertEqual(varf[0], 2.2)
    XCTAssertEqual(varf[1], 1.1)
    XCTAssertNil(readout2)
  }

  func testWriteModelAndReadWithDifferentName() throws {
    let graph = DynamicGraph()
    let linear0 = Dense(count: 1, noBias: true, name: "linear")
    let tv0 = graph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = linear0(inputs: tv0)[0].as(of: Float32.self)
    let linear1 = Dense(count: 1, noBias: true)
    linear1.compile(inputs: tv0)
    graph.openStore("test/model.db") { store in
      store.write("a", model: linear0)
      store.read("a", model: linear1) { name, _, _, _ in
        return .continue("__a__[t-linear-0-0]")
      }
    }
    let tv2 = linear1(inputs: tv0)[0].as(of: Float32.self)
    XCTAssertEqual(tv1[0], tv2[0])
  }

  func testWriteModelAndReadFromDifferentStore() throws {
    let graph = DynamicGraph()
    let linear0 = Dense(count: 1, noBias: true, name: "linear")
    let tv0 = graph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = linear0(inputs: tv0)[0].as(of: Float32.self)
    let linear1 = Dense(count: 1, noBias: true)
    linear1.compile(inputs: tv0)
    graph.openStore("test/model.db") { store in
      store.write("a", model: linear0)
    }
    graph.openStore("test/modelw.db") { store in
      graph.openStore("test/model.db") { storeB in
        store.read("a", model: linear1) { name, _, _, _ in
          return .continue("__a__[t-linear-0-0]", store: storeB)
        }
      }
    }
    let tv2 = linear1(inputs: tv0)[0].as(of: Float32.self)
    XCTAssertEqual(tv1[0], tv2[0])
  }

  func testWriteModelAndLoadFromNothing() throws {
    let graph = DynamicGraph()
    let linear0 = Dense(count: 1, noBias: true, name: "linear")
    let tv0 = graph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let _ = linear0(inputs: tv0)[0].as(of: Float32.self)
    let linear1 = Dense(count: 1, noBias: true)
    linear1.compile(inputs: tv0)
    graph.openStore("test/model.db") { store in
      store.write("a", model: linear0)
      store.read("a", model: linear1) { name, _, format, shape in
        var a = Tensor<Float32>(.CPU, format: format, shape: shape)
        a[0, 0] = 2
        return .final(a)
      }
    }
    let tv2 = linear1(inputs: tv0)[0].as(of: Float32.self)
    XCTAssertEqual(tv2[0], 2.2)
  }

  func testWriteModelWriteDifferentNameAndRead() throws {
    let graph = DynamicGraph()
    let linear0 = Dense(count: 1, noBias: true, name: "linear")
    let tv0 = graph.variable(Tensor<Float32>([1.1], .CPU, .C(1)))
    let tv1 = linear0(inputs: tv0)[0].as(of: Float32.self)
    let linear1 = Dense(count: 1, noBias: true)
    linear1.compile(inputs: tv0)
    graph.openStore("test/modelw.db") { store in
      store.write("a", model: linear0) { name, _ in
        return .continue("__a__[t-0-0]")
      }
      store.read("a", model: linear1)
    }
    let tv2 = linear1(inputs: tv0)[0].as(of: Float32.self)
    XCTAssertEqual(tv1[0], tv2[0])
  }

  func testWriteTensorAndReadBackWithFPZIP() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float32> = Tensor(.CPU, .C(128))
    tensor[0] = 2.2
    tensor[1] = 1.1
    for i in 2..<128 {
      tensor[i] = 3.3
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .fpzip)
      readout = store.read("a", codec: .fpzip)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .fpzip)
    let varf = Tensor<Float32>(readout!)
    XCTAssertEqual(varf[0], 2.2)
    XCTAssertEqual(varf[1], 1.1)
  }

  #if !((os(macOS) || (os(iOS) && targetEnvironment(macCatalyst))) && (arch(i386) || arch(x86_64)))
    func testWriteTensorAndReadBackWithFPZIPFloat16() throws {
      let graph = DynamicGraph()
      var tensor: Tensor<Float16> = Tensor(.CPU, .C(64))
      tensor[0] = 2.2
      tensor[1] = 1.1
      for i in 2..<64 {
        tensor[i] = 3.3
      }
      var readout: AnyTensor? = nil
      var readoutCodec: DynamicGraph.Store.Codec? = nil
      graph.openStore("test/tmp.db") { store in
        store.write("a", tensor: tensor, codec: .fpzip)
        readout = store.read("a", codec: .fpzip)
        readoutCodec = store.codec(for: "a")
      }
      XCTAssertEqual(readoutCodec!, .fpzip)
      let varf = Tensor<Float16>(readout!)
      XCTAssertEqual(varf[0], tensor[0])
      XCTAssertEqual(varf[1], tensor[1])
    }

    func testWriteTensorAndReadBackWithLargerFPZIPFloat16() throws {
      let graph = DynamicGraph()
      var tensor: Tensor<Float16> = Tensor(.CPU, .C(128))
      for i in 0..<128 {
        tensor[i] = 1.1 * Float16(i)
      }
      var readout: AnyTensor? = nil
      var readoutCodec: DynamicGraph.Store.Codec? = nil
      graph.openStore("test/tmp.db") { store in
        store.write("a", tensor: tensor, codec: .fpzip)
        readout = store.read("a", codec: .fpzip)
        readoutCodec = store.codec(for: "a")
      }
      XCTAssertEqual(readoutCodec!, .fpzip)
      let varf = Tensor<Float16>(readout!)
      for i in 0..<128 {
        XCTAssertEqual(varf[i], tensor[i])
      }
    }
  #else
    func testWriteTensorAndReadBackWithFPZIPFloat16() throws {
    }

    func testWriteTensorAndReadBackWithLargerFPZIPFloat16() throws {
    }
  #endif

  func testWriteTensorAndReadBackWithFPZIPDouble() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Double> = Tensor(.CPU, .C(32))
    tensor[0] = 2.2
    tensor[1] = 1.1
    for i in 2..<32 {
      tensor[i] = 3.3
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .fpzip)
      readout = store.read("a", codec: .fpzip)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .fpzip)
    let varf = Tensor<Double>(readout!)
    XCTAssertEqual(varf[0], 2.2)
    XCTAssertEqual(varf[1], 1.1)
  }

  func testWriteTensorAndReadBackWithEZM7() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(128))
    for i in 0..<128 {
      tensor[i] = 1.1 * Float16(i)
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .ezm7)
      readout = store.read("a", codec: .ezm7)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .ezm7)
    let varf = Tensor<Float16>(readout!)
    for i in 0..<128 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1.0)
    }
  }

  func testWriteTensorAndReadBackPartialWithEZM7() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(2048))
    for i in 0..<2048 {
      tensor[i] = 1.1 * Float16(i)
    }
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    let varf = graph.variable(.CPU, .C(64), of: Float16.self)
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .ezm7)
      store.read("a", variable: varf, codec: .ezm7)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .ezm7)
    for i in 0..<64 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1.0)
    }
  }

  func testWriteTensorAndReadBackWithZIP() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float32> = Tensor(.CPU, .C(128))
    for i in 0..<128 {
      tensor[i] = 1.1 * Float(i)
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .zip)
      readout = store.read("a", codec: .zip)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .zip)
    let varf = Tensor<Float32>(readout!)
    for i in 0..<128 {
      XCTAssertEqual(varf[i], tensor[i])
    }
  }

  func testWriteTensorAndReadBackPartialWithZIP() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Int32> = Tensor(.CPU, .C(2048))
    for i in 0..<2048 {
      tensor[i] = Int32(i)
    }
    let varf = graph.variable(.CPU, .C(64), of: Int32.self)
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .zip)
      store.read("a", variable: varf, codec: .zip)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .zip)
    for i in 0..<64 {
      XCTAssertEqual(varf[i], Int32(i))
    }
  }

  func testWriteTensorAndReadBackWithQ4P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(128))
    for i in 0..<128 {
      tensor[i] = 1.1 * Float16(i)
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q4p)
      readout = store.read("a", codec: .q4p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q4p)
    let varf = Tensor<Float16>(readout!)
    for i in 0..<128 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 3.9)
    }
  }

  func testWriteTensorAndReadBackPartialWithQ4P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(2048))
    for i in 0..<2048 {
      tensor[i] = 1.1 * Float16(i % 16)
    }
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    let varf = graph.variable(.CPU, .C(64), of: Float16.self)
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q4p)
      store.read("a", variable: varf, codec: .q4p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q4p)
    for i in 0..<64 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1e-6)
    }
  }

  func testWriteTensorAndReadBackWithQ5P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(128))
    for i in 0..<128 {
      tensor[i] = 1.1 * Float16(i)
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q5p)
      readout = store.read("a", codec: .q5p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q5p)
    let varf = Tensor<Float16>(readout!)
    for i in 0..<128 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1.9)
    }
  }

  func testWriteTensorAndReadBackPartialWithQ5P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(2048))
    for i in 0..<2048 {
      tensor[i] = 1.1 * Float16(i % 32)
    }
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    let varf = graph.variable(.CPU, .C(64), of: Float16.self)
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q5p)
      store.read("a", variable: varf, codec: .q5p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q5p)
    for i in 0..<64 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1e-6)
    }
  }

  func testWriteTensorAndReadBackWithQ6P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(128))
    for i in 0..<128 {
      tensor[i] = 1.1 * Float16(i)
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q6p)
      readout = store.read("a", codec: .q6p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q6p)
    let varf = Tensor<Float16>(readout!)
    for i in 0..<128 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 0.8)
    }
  }

  func testWriteTensorAndReadBackPartialWithQ6P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(2048))
    for i in 0..<2048 {
      tensor[i] = 1.1 * Float16(i % 64)
    }
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    let varf = graph.variable(.CPU, .C(64), of: Float16.self)
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q6p)
      store.read("a", variable: varf, codec: .q6p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q6p)
    for i in 0..<64 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1e-6)
    }
  }

  func testWriteTensorAndReadBackWithQ7P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(768))
    for i in 0..<768 {
      tensor[i] = 1.1 * Float16(i)
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q7p)
      readout = store.read("a", codec: .q7p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q7p)
    let varf = Tensor<Float16>(readout!)
    for i in 0..<768 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 3.6)
    }
  }

  func testWriteTensorAndReadBackPartialWithQ7P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(24_048))
    for i in 0..<24_048 {
      tensor[i] = 1.1 * Float16(i % 128)
    }
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    let varf = graph.variable(.CPU, .C(64), of: Float16.self)
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q7p)
      store.read("a", variable: varf, codec: .q7p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q7p)
    for i in 0..<64 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1e-6)
    }
  }

  func testWriteTensorAndReadBackWithQ8P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(768))
    for i in 0..<768 {
      tensor[i] = 1.1 * Float16(i)
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q8p)
      readout = store.read("a", codec: .q8p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q8p)
    let varf = Tensor<Float16>(readout!)
    for i in 0..<768 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1.8)
    }
  }

  func testWriteTensorAndReadBackPartialWithQ8P() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(24_048))
    for i in 0..<24_048 {
      tensor[i] = 1.1 * Float16(i % 256)
    }
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    let varf = graph.variable(.CPU, .C(64), of: Float16.self)
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .q8p)
      store.read("a", variable: varf, codec: .q8p)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .q8p)
    for i in 0..<64 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1e-6)
    }
  }

  func testWriteTensorAndReadBackCodec() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float32> = Tensor(.CPU, .C(128))
    tensor[0] = 2.2
    tensor[1] = 1.1
    for i in 2..<128 {
      tensor[i] = 3.3
    }
    var tensor16: Tensor<Float16> = Tensor(.CPU, .C(128))
    tensor16[0] = 2.2
    tensor16[1] = 1.1
    for i in 2..<128 {
      tensor16[i] = 3.3
    }
    var intTensor: Tensor<Int32> = Tensor(.CPU, .C(2048))
    for i in 0..<2048 {
      intTensor[i] = Int32(i)
    }
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    var readoutCodecNil: DynamicGraph.Store.Codec? = nil
    var readoutCodecB: DynamicGraph.Store.Codec? = nil
    var readoutCodecC: DynamicGraph.Store.Codec? = nil
    var readoutCodecD: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmpcodec.db") { store in
      store.write("a", tensor: tensor, codec: .fpzip)
      readoutCodec = store.codec(for: "a")
      readoutCodecNil = store.codec(for: "z")
      store.write("b", tensor: intTensor, codec: .zip)
      readoutCodecB = store.codec(for: "b")
      store.write("c", tensor: intTensor)
      readoutCodecC = store.codec(for: "c")
      store.write("d", tensor: tensor16, codec: .ezm7)
      readoutCodecD = store.codec(for: "d")
    }
    XCTAssertEqual(readoutCodec!, .fpzip)
    XCTAssertNil(readoutCodecNil)
    XCTAssertEqual(readoutCodecB!, .zip)
    XCTAssertEqual(readoutCodecC!, [])
    XCTAssertEqual(readoutCodecD!, .ezm7)
  }

  func testWriteTensorAndReadBackWithQ8PAndExternalStore() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .C(768))
    for i in 0..<768 {
      tensor[i] = 1.1 * Float16(i)
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db", externalStore: "test/tmp.db-tensordata") { store in
      store.write("a", tensor: tensor, codec: [.externalData, .q8p])
      readout = store.read("a", codec: [.externalData, .q8p])
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, [.q8p, .externalData])
    let varf = Tensor<Float16>(readout!)
    for i in 0..<768 {
      XCTAssertEqual(varf[i], tensor[i], accuracy: 1.8)
    }
  }

  func testWriteTensorAndReadBackWithI8X() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .NC(16, 128))
    for i in 0..<16 {
      for j in 0..<128 {
        tensor[i, j] = Float16(i) * 0.25 + Float16(j - 64) * 0.125
      }
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .i8x)
      readout = store.read("a", codec: .i8x)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .i8x)
    let varf = Tensor<Float16>(readout!)
    for i in 0..<16 {
      for j in 0..<128 {
        XCTAssertEqual(varf[i, j], tensor[i, j], accuracy: 0.25)
      }
    }
  }

  func testWriteTensorAndReadBackPartialWithI8X() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .NC(16, 128))
    for i in 0..<16 {
      for j in 0..<128 {
        tensor[i, j] = Float16(i) * 0.5 + Float16(j % 17) * 0.25
      }
    }
    let varf = graph.variable(.CPU, .NC(2, 128), of: Float16.self)
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .i8x)
      store.read("a", variable: varf, codec: .i8x)
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .i8x)
    for i in 0..<2 {
      for j in 0..<128 {
        XCTAssertEqual(varf[i, j], tensor[i, j], accuracy: 0.25)
      }
    }
  }

  func testWriteTensorAndReadBackWithI8XJit() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .NC(16, 128))
    for i in 0..<16 {
      for j in 0..<128 {
        tensor[i, j] = Float16(i - 8) * 0.25 + Float16(j) * 0.0625
      }
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("a", tensor: tensor, codec: .i8x)
      readout = store.read("a", codec: [.i8x, .jit])
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, .i8x)
    XCTAssertNotNil(readout)
    XCTAssertEqual(Int(readout!.cTensor.pointee.info.datatype & 0xff000), CCV_QX)
    XCTAssertEqual(Int(readout!.cTensor.pointee.info.datatype & 0xf00), CCV_NNC_QX_8I_ROWWISE)
  }

  func testWriteTensorAndReadBackWithI8XImatrix() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float> = Tensor(.CPU, .NC(16, 8))
    let values: [Float] = [
      -49.257720, 0.349063, 0.214409, -0.305378,
      -0.365815, 0.553977, -0.809149, 0.585139,
    ]
    for i in 0..<16 {
      for j in 0..<8 {
        tensor[i, j] = values[j]
      }
    }
    var imatrix: Tensor<Float> = Tensor(.CPU, .C(8))
    imatrix[0] = 0
    for i in 1..<8 {
      imatrix[i] = 1
    }
    var unweightedReadout: AnyTensor? = nil
    var weightedReadout: AnyTensor? = nil
    var weightedCodec: DynamicGraph.Store.Codec? = nil
    var writeError: Error? = nil
    graph.openStore("test/tmp.db") { store in
      store.write("i8x-unweighted", tensor: tensor, codec: .i8x)
      do {
        try store.write(
          "i8x-weighted", tensor: tensor, strict: true, codec: .i8x, imatrix: imatrix)
      } catch {
        writeError = error
      }
      unweightedReadout = store.read("i8x-unweighted", codec: .i8x)
      weightedReadout = store.read("i8x-weighted", codec: .i8x)
      weightedCodec = store.codec(for: "i8x-weighted")
    }
    XCTAssertNil(writeError)
    XCTAssertEqual(weightedCodec!, .i8x)
    let unweighted = Tensor<Float>(unweightedReadout!)
    let weighted = Tensor<Float>(weightedReadout!)
    var unweightedSSE: Float = 0
    var weightedSSE: Float = 0
    for i in 0..<16 {
      for j in 0..<8 {
        let unweightedDiff = tensor[i, j] - unweighted[i, j]
        let weightedDiff = tensor[i, j] - weighted[i, j]
        unweightedSSE += imatrix[j] * unweightedDiff * unweightedDiff
        weightedSSE += imatrix[j] * weightedDiff * weightedDiff
      }
    }
    XCTAssertLessThan(weightedSSE, unweightedSSE * 0.25)
  }

  func testWriteTensorAndReadBackWithI8XFormats() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .NC(4, 256))
    for i in 0..<4 {
      for j in 0..<256 {
        tensor[i, j] = Float16(i - 2) * 0.125 + Float16(j % 29 - 14) * 0.0625
      }
    }
    var imatrix: Tensor<Float> = Tensor(.CPU, .C(256))
    for i in 0..<256 {
      imatrix[i] = 1 + Float(i % 11) * 0.125
    }
    let formats: [(String, DynamicGraph.Store.Codec, Int32)] = [
      ("q4k", .i8x(.q4k), Int32(CCV_NNC_QX_8I_ROWWISE_Q4_K)),
      (
        "q4k-h256", .i8x([.q4k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q4_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("q5k", .i8x(.q5k), Int32(CCV_NNC_QX_8I_ROWWISE_Q5_K)),
      (
        "q5k-h256", .i8x([.q5k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q5_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("q6k", .i8x(.q6k), Int32(CCV_NNC_QX_8I_ROWWISE_Q6_K)),
      (
        "q6k-h256", .i8x([.q6k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q6_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("q3k", .i8x(.q3k), Int32(CCV_NNC_QX_8I_ROWWISE_Q3_K)),
      (
        "q3k-h256", .i8x([.q3k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q3_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("q2k", .i8x(.q2k), Int32(CCV_NNC_QX_8I_ROWWISE_Q2_K)),
      (
        "q2k-h256", .i8x([.q2k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q2_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq2s", .i8x(.iq2s), Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_S)),
      (
        "iq2s-h256", .i8x([.iq2s, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_S) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq2xs", .i8x(.iq2xs), Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_XS)),
      (
        "iq2xs-h256", .i8x([.iq2xs, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_XS) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq2xxs", .i8x(.iq2xxs), Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS)),
      (
        "iq2xxs-h256", .i8x([.iq2xxs, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq1s", .i8x(.iq1s), Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_S)),
      (
        "iq1s-h256", .i8x([.iq1s, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_S) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq1m", .i8x(.iq1m), Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_M)),
      (
        "iq1m-h256", .i8x([.iq1m, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_M) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq3s", .i8x(.iq3s), Int32(CCV_NNC_QX_8I_ROWWISE_IQ3_S)),
      (
        "iq3s-h256", .i8x([.iq3s, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ3_S) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq3xxs", .i8x(.iq3xxs), Int32(CCV_NNC_QX_8I_ROWWISE_IQ3_XXS)),
      (
        "iq3xxs-h256", .i8x([.iq3xxs, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
    ]
    var readouts = Array<AnyTensor?>(repeating: nil, count: formats.count)
    var jitReadouts = Array<AnyTensor?>(repeating: nil, count: formats.count)
    var readoutCodecs = Array<DynamicGraph.Store.Codec?>(repeating: nil, count: formats.count)
    var writeError: Error? = nil
    graph.openStore("test/tmp.db") { store in
      for (index, format) in formats.enumerated() {
        do {
          try store.write(
            "i8x-format-\(format.0)", tensor: tensor, strict: true, codec: format.1,
            imatrix: imatrix)
        } catch {
          writeError = error
          return
        }
        readouts[index] = store.read("i8x-format-\(format.0)", codec: format.1)
        let jitCodec: DynamicGraph.Store.Codec = [.jit]
        jitReadouts[index] = store.read("i8x-format-\(format.0)", codec: jitCodec)
        readoutCodecs[index] = store.codec(for: "i8x-format-\(format.0)")
      }
    }
    XCTAssertNil(writeError)
    for (index, format) in formats.enumerated() {
      XCTAssertEqual(readoutCodecs[index]!, format.1)
      XCTAssertNotNil(readouts[index])
      let decoded = Tensor<Float16>(readouts[index]!)
      for i in 0..<4 {
        for j in 0..<256 {
          XCTAssertEqual(Float(decoded[i, j]), Float(tensor[i, j]), accuracy: 2)
        }
      }
      XCTAssertNotNil(jitReadouts[index])
      XCTAssertEqual(Int(jitReadouts[index]!.cTensor.pointee.info.datatype & 0xff000), CCV_QX)
      XCTAssertEqual(
        Int(jitReadouts[index]!.cTensor.pointee.info.datatype & 0xf00),
        CCV_NNC_QX_8I_ROWWISE_X)
      XCTAssertEqual(jitReadouts[index]!.cTensor.pointee.info.reserved, format.2)
    }
  }

  func testWriteTensorAndReadBackWithI8XFormatsAndExternalStore() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .NC(4, 256))
    for i in 0..<4 {
      for j in 0..<256 {
        tensor[i, j] = Float16(i) * 0.25 - Float16(j % 23) * 0.03125
      }
    }
    var imatrix: Tensor<Float> = Tensor(.CPU, .C(256))
    for i in 0..<256 {
      imatrix[i] = 0.5 + Float(i % 7) * 0.25
    }
    let formats: [(String, DynamicGraph.Store.Codec, Int32)] = [
      ("q4k", .i8x(.q4k), Int32(CCV_NNC_QX_8I_ROWWISE_Q4_K)),
      (
        "q4k-h256", .i8x([.q4k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q4_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("q5k", .i8x(.q5k), Int32(CCV_NNC_QX_8I_ROWWISE_Q5_K)),
      (
        "q5k-h256", .i8x([.q5k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q5_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("q6k", .i8x(.q6k), Int32(CCV_NNC_QX_8I_ROWWISE_Q6_K)),
      (
        "q6k-h256", .i8x([.q6k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q6_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("q3k", .i8x(.q3k), Int32(CCV_NNC_QX_8I_ROWWISE_Q3_K)),
      (
        "q3k-h256", .i8x([.q3k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q3_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("q2k", .i8x(.q2k), Int32(CCV_NNC_QX_8I_ROWWISE_Q2_K)),
      (
        "q2k-h256", .i8x([.q2k, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_Q2_K) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq2s", .i8x(.iq2s), Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_S)),
      (
        "iq2s-h256", .i8x([.iq2s, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_S) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq2xs", .i8x(.iq2xs), Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_XS)),
      (
        "iq2xs-h256", .i8x([.iq2xs, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_XS) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq2xxs", .i8x(.iq2xxs), Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS)),
      (
        "iq2xxs-h256", .i8x([.iq2xxs, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq1s", .i8x(.iq1s), Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_S)),
      (
        "iq1s-h256", .i8x([.iq1s, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_S) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq1m", .i8x(.iq1m), Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_M)),
      (
        "iq1m-h256", .i8x([.iq1m, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_M) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq3s", .i8x(.iq3s), Int32(CCV_NNC_QX_8I_ROWWISE_IQ3_S)),
      (
        "iq3s-h256", .i8x([.iq3s, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ3_S) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
      ("iq3xxs", .i8x(.iq3xxs), Int32(CCV_NNC_QX_8I_ROWWISE_IQ3_XXS)),
      (
        "iq3xxs-h256", .i8x([.iq3xxs, .hadamard256]),
        Int32(CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      ),
    ]
    var readouts = Array<AnyTensor?>(repeating: nil, count: formats.count)
    var jitReadouts = Array<AnyTensor?>(repeating: nil, count: formats.count)
    var mmapJitReadouts = Array<AnyTensor?>(repeating: nil, count: formats.count)
    var wholeFileJitReadouts = Array<AnyTensor?>(repeating: nil, count: formats.count)
    var onDemandJitReadouts = Array<AnyTensor?>(repeating: nil, count: formats.count)
    var readoutCodecs = Array<DynamicGraph.Store.Codec?>(repeating: nil, count: formats.count)
    var writeError: Error? = nil
    graph.openStore("test/tmp.db", externalStore: "test/tmp.db-tensordata") { store in
      for (index, format) in formats.enumerated() {
        var codec = format.1
        codec.insert(.externalData)
        do {
          try store.write(
            "i8x-external-format-\(format.0)", tensor: tensor, strict: true, codec: codec,
            imatrix: imatrix)
        } catch {
          writeError = error
          return
        }
        readouts[index] = store.read("i8x-external-format-\(format.0)", codec: codec)
        let jitCodec: DynamicGraph.Store.Codec = [.externalData, .jit]
        jitReadouts[index] = store.read("i8x-external-format-\(format.0)", codec: jitCodec)
        readoutCodecs[index] = store.codec(for: "i8x-external-format-\(format.0)")
      }
    }
    graph.openStore("test/tmp.db", externalStore: "test/tmp.db-tensordata") { store in
      for (index, format) in formats.enumerated() {
        var mmapJitCodec = format.1
        mmapJitCodec.insert(.externalData(.mmap))
        mmapJitCodec.insert(.jit)
        mmapJitReadouts[index] = store.read(
          "i8x-external-format-\(format.0)", codec: mmapJitCodec)
        var wholeFileJitCodec = format.1
        wholeFileJitCodec.insert(.externalData(.wholeFile))
        wholeFileJitCodec.insert(.jit)
        wholeFileJitReadouts[index] = store.read(
          "i8x-external-format-\(format.0)", codec: wholeFileJitCodec)
        var onDemandJitCodec = format.1
        onDemandJitCodec.insert(.externalOnDemand)
        onDemandJitCodec.insert(.jit)
        onDemandJitReadouts[index] = store.read(
          "i8x-external-format-\(format.0)", codec: onDemandJitCodec)
      }
    }
    XCTAssertNil(writeError)
    for (index, format) in formats.enumerated() {
      var codec = format.1
      codec.insert(.externalData)
      XCTAssertEqual(readoutCodecs[index]!, codec)
      XCTAssertNotNil(readouts[index])
      let decoded = Tensor<Float16>(readouts[index]!)
      for i in 0..<4 {
        for j in 0..<256 {
          XCTAssertEqual(Float(decoded[i, j]), Float(tensor[i, j]), accuracy: 2)
        }
      }
      XCTAssertNotNil(jitReadouts[index])
      XCTAssertEqual(Int(jitReadouts[index]!.cTensor.pointee.info.datatype & 0xff000), CCV_QX)
      XCTAssertEqual(
        Int(jitReadouts[index]!.cTensor.pointee.info.datatype & 0xf00),
        CCV_NNC_QX_8I_ROWWISE_X)
      XCTAssertEqual(jitReadouts[index]!.cTensor.pointee.info.reserved, format.2)
      XCTAssertNotNil(mmapJitReadouts[index])
      XCTAssertEqual(Int(mmapJitReadouts[index]!.cTensor.pointee.info.datatype & 0xff000), CCV_QX)
      XCTAssertEqual(
        Int(mmapJitReadouts[index]!.cTensor.pointee.info.datatype & 0xf00),
        CCV_NNC_QX_8I_ROWWISE_X)
      XCTAssertEqual(mmapJitReadouts[index]!.cTensor.pointee.info.reserved, format.2)
      XCTAssertNotNil(wholeFileJitReadouts[index])
      XCTAssertEqual(
        Int(wholeFileJitReadouts[index]!.cTensor.pointee.info.datatype & 0xff000), CCV_QX)
      XCTAssertEqual(
        Int(wholeFileJitReadouts[index]!.cTensor.pointee.info.datatype & 0xf00),
        CCV_NNC_QX_8I_ROWWISE_X)
      XCTAssertEqual(wholeFileJitReadouts[index]!.cTensor.pointee.info.reserved, format.2)
      XCTAssertNotNil(onDemandJitReadouts[index])
      XCTAssertEqual(
        Int(onDemandJitReadouts[index]!.cTensor.pointee.info.datatype & 0xff000), CCV_QX)
      XCTAssertEqual(
        Int(onDemandJitReadouts[index]!.cTensor.pointee.info.datatype & 0xf00),
        CCV_NNC_QX_8I_ROWWISE_X)
      XCTAssertEqual(onDemandJitReadouts[index]!.cTensor.pointee.info.reserved, format.2)
    }
  }

  func testI8XHadamard256RoundTrip() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float> = Tensor(.CPU, .NC(3, 512))
    for i in 0..<3 {
      for j in 0..<512 {
        tensor[i, j] = sin(Float(i * 512 + j) * 0.13) + Float(i) * 0.5
      }
    }
    tensor[0, 0] = 16
    let formats: [(DynamicGraph.Store.Codec, Int32)] = [
      (.i8x([.iq2xxs, .hadamard256]), Int32(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS)),
      (.i8x([.iq1s, .hadamard256]), Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_S)),
      (.i8x([.iq1m, .hadamard256]), Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_M)),
      (.i8x([.q6k, .hadamard256]), Int32(CCV_NNC_QX_8I_ROWWISE_Q6_K)),
    ]
    for (codec, baseFormat) in formats {
      let format = baseFormat | Int32(CCV_NNC_QX_8I_ROWWISE_HADAMARD_256)
      let byteCount = ccv_nnc_8i_rowwise_x_data_size(format, Int32(CCV_32F), 3 * 512, 512)
      var reference = [UInt8](repeating: 0, count: byteCount)
      let expected: Tensor<Float> = Tensor(.CPU, .NC(3, 512))
      reference.withUnsafeMutableBytes { bytes in
        XCTAssertEqual(
          ccv_nnc_quantize_8i_rowwise_x(
            tensor.cTensor.pointee.data.u8, Int32(CCV_32F), Int32(CCV_TENSOR_CPU_MEMORY),
            3 * 512, 512, format, nil, 0, nil, 0, bytes.baseAddress, byteCount), byteCount)
        ccv_nnc_dequantize_8i_rowwise_x(
          bytes.baseAddress, Int32(CCV_32F), Int32(CCV_TENSOR_CPU_MEMORY), byteCount,
          512, format, expected.cTensor.pointee.data.u8, 3 * 512)
      }
      let fromData = try XCTUnwrap(Tensor<Float>(data: tensor.data(using: codec), using: codec))
      for i in 0..<3 {
        for j in 0..<512 {
          XCTAssertEqual(fromData[i, j], expected[i, j])
        }
      }
      let partial = graph.variable(.CPU, .NC(1, 512), of: Float.self)
      graph.openStore("test/tmp.db", externalStore: "test/tmp.db-tensordata") { store in
        do {
          let options: [DynamicGraph.Store.Codec] = [
            [], .ezm7, .externalData, [.externalData, .ezm7],
          ]
          for option in options {
            try store.withTransaction {
              try store.write("h256", tensor: tensor, strict: true, codec: codec.union(option))
            }
            let detected = try XCTUnwrap(store.codec(for: "h256"))
            XCTAssertEqual(detected, codec.union(option.intersection(.externalData)))
            let packed = try XCTUnwrap(store.read("h256", codec: [.jit, .externalData]))
            XCTAssertEqual(packed.cTensor.pointee.info.reserved, format)
            XCTAssertEqual(
              Data(bytes: packed.cTensor.pointee.data.u8, count: byteCount), Data(reference))
            let dense = Tensor<Float>(try XCTUnwrap(store.read("h256", codec: detected)))
            for i in 0..<3 {
              for j in 0..<512 {
                XCTAssertEqual(dense[i, j], expected[i, j])
              }
            }
            XCTAssertTrue(store.read("h256", variable: partial, codec: detected))
            for j in 0..<512 {
              XCTAssertEqual(partial[0, j], expected[0, j])
            }
            // Rewriting a packed tensor must preserve both the flag and the payload.
            try store.withTransaction {
              try store.write("h256-copy", tensor: packed, strict: true, codec: detected)
            }
            XCTAssertEqual(store.codec(for: "h256-copy"), detected)
            let copy = try XCTUnwrap(store.read("h256-copy", codec: [.jit, .externalData]))
            XCTAssertEqual(copy.cTensor.pointee.info.reserved, format)
            XCTAssertEqual(
              Data(bytes: copy.cTensor.pointee.data.u8, count: byteCount), Data(reference))
          }
        } catch {
          XCTFail("H256 round trip failed: \(error)")
        }
      }
    }
  }

  func testIQ1FormatsInTrailerStore() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    // A partial final group exercises both the 32-value IQ1_S and 16-value IQ1_M layouts.
    var tensor: Tensor<Float> = Tensor(.CPU, .NC(3, 70))
    for i in 0..<3 {
      for j in 0..<70 {
        tensor[i, j] = sin(Float(i * 70 + j) * 0.13) + Float(i) * 0.25
      }
    }
    let formats: [(String, DynamicGraph.Store.Codec, Int32, UInt32)] = [
      ("iq1s", .i8x(.iq1s), Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_S), 0x8a1eb5),
      ("iq1m", .i8x(.iq1m), Int32(CCV_NNC_QX_8I_ROWWISE_IQ1_M), 0x8a1eb6),
    ]
    for (name, codec, format, identifier) in formats {
      let byteCount = ccv_nnc_8i_rowwise_x_data_size(format, Int32(CCV_32F), 3 * 70, 70)
      var reference = [UInt8](repeating: 0, count: byteCount)
      let expected: Tensor<Float> = Tensor(.CPU, .NC(3, 70))
      reference.withUnsafeMutableBytes { bytes in
        XCTAssertEqual(
          ccv_nnc_quantize_8i_rowwise_x(
            tensor.cTensor.pointee.data.u8, Int32(CCV_32F), Int32(CCV_TENSOR_CPU_MEMORY),
            3 * 70, 70, format, nil, 0, nil, 0, bytes.baseAddress, byteCount), byteCount)
        ccv_nnc_dequantize_8i_rowwise_x(
          bytes.baseAddress, Int32(CCV_32F), Int32(CCV_TENSOR_CPU_MEMORY), byteCount,
          70, format, expected.cTensor.pointee.data.u8, 3 * 70)
      }
      let serialized = tensor.data(using: codec)
      let storedIdentifier = serialized.prefix(4).enumerated().reduce(UInt32(0)) {
        $0 | (UInt32($1.element) << (8 * $1.offset))
      }
      XCTAssertEqual(storedIdentifier, identifier)
      let fromData = try XCTUnwrap(Tensor<Float>(data: serialized, using: codec))
      for i in 0..<3 {
        for j in 0..<70 {
          XCTAssertEqual(fromData[i, j], expected[i, j])
        }
      }
      let sqlitePath = directory.appendingPathComponent(name + ".db").path
      let externalPath = sqlitePath + "-tensordata"
      let trailerPath = directory.appendingPathComponent(name + "_trailer.ckpt").path
      try graph.openStore(sqlitePath, externalStore: externalPath) { store in
        for (key, extra): (String, DynamicGraph.Store.Codec) in [("plain", []), ("ezm7", .ezm7)] {
          try store.write(
            key, tensor: tensor, strict: true, codec: codec.union([.externalData, extra]))
        }
      }.get()
      try DynamicGraph.Store.makeTrailerStore(
        sqlitePath, externalStore: externalPath, to: trailerPath)
      try FileManager.default.removeItem(atPath: externalPath)
      XCTAssertTrue(DynamicGraph.Store.isTrailerStore(trailerPath))
      try graph.openStore(trailerPath, flags: .readOnly) { store in
        for key in ["plain", "ezm7"] {
          XCTAssertEqual(store.codec(for: key), codec.union(.externalData))
          let dense = Tensor<Float>(try XCTUnwrap(store.read(key, codec: .externalData)))
          for i in 0..<3 {
            for j in 0..<70 {
              XCTAssertEqual(dense[i, j], expected[i, j])
            }
          }
          let modes: [DynamicGraph.Store.Codec] = [
            .externalData, .externalData(.mmap), .externalData(.wholeFile), .externalOnDemand,
          ]
          for mode in modes {
            let packed = try XCTUnwrap(store.read(key, codec: mode.union(.jit)))
            XCTAssertEqual(packed.cTensor.pointee.info.reserved, format)
            XCTAssertEqual(
              Data(bytes: packed.cTensor.pointee.data.u8, count: byteCount), Data(reference))
          }
        }
      }.get()
    }
  }

  func testTMCQFormatsInTrailerStore() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    // TMCQ tiles 16 rows x 16 columns: two tile rows, two 256-column groups per row.
    let rows = 32
    let columns = 512
    var tensor: Tensor<Float> = Tensor(.CPU, .NC(rows, columns))
    for i in 0..<rows {
      for j in 0..<columns {
        tensor[i, j] = sin(Float(i * columns + j) * 0.13) + Float(i % 5) * 0.25
      }
    }
    let formats: [(String, DynamicGraph.Store.Codec, Int32, UInt32)] = [
      ("tmcqn16", .i8x(.tmcqn16), Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N16), 0x8a1ec0),
      ("tmcqn18", .i8x(.tmcqn18), Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N18), 0x8a1ec1),
      ("tmcqn20", .i8x(.tmcqn20), Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N20), 0x8a1ec2),
      ("tmcqn22", .i8x(.tmcqn22), Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N22), 0x8a1ec3),
      ("tmcqn24", .i8x(.tmcqn24), Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N24), 0x8a1ec4),
      ("tmcqn26", .i8x(.tmcqn26), Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N26), 0x8a1ec5),
      ("tmcqn28", .i8x(.tmcqn28), Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N28), 0x8a1ec6),
      ("tmcqn30", .i8x(.tmcqn30), Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N30), 0x8a1ec7),
      ("tmcqn32", .i8x(.tmcqn32), Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N32), 0x8a1ec8),
    ]
    for (name, codec, format, identifier) in formats {
      let count = rows * columns
      let byteCount = ccv_nnc_8i_rowwise_x_data_size(format, Int32(CCV_32F), count, columns)
      XCTAssertGreaterThan(byteCount, 0)
      var reference = [UInt8](repeating: 0, count: byteCount)
      let expected: Tensor<Float> = Tensor(.CPU, .NC(rows, columns))
      reference.withUnsafeMutableBytes { bytes in
        XCTAssertEqual(
          ccv_nnc_quantize_8i_rowwise_x(
            tensor.cTensor.pointee.data.u8, Int32(CCV_32F), Int32(CCV_TENSOR_CPU_MEMORY),
            count, columns, format, nil, 0, nil, 0, bytes.baseAddress, byteCount), byteCount)
        ccv_nnc_dequantize_8i_rowwise_x(
          bytes.baseAddress, Int32(CCV_32F), Int32(CCV_TENSOR_CPU_MEMORY), byteCount,
          columns, format, expected.cTensor.pointee.data.u8, count)
      }
      let serialized = tensor.data(using: codec)
      let storedIdentifier = serialized.prefix(4).enumerated().reduce(UInt32(0)) {
        $0 | (UInt32($1.element) << (8 * $1.offset))
      }
      XCTAssertEqual(storedIdentifier, identifier)
      let fromData = try XCTUnwrap(Tensor<Float>(data: serialized, using: codec))
      for i in 0..<rows {
        for j in 0..<columns {
          XCTAssertEqual(fromData[i, j], expected[i, j])
        }
      }
      let sqlitePath = directory.appendingPathComponent(name + ".db").path
      let externalPath = sqlitePath + "-tensordata"
      let trailerPath = directory.appendingPathComponent(name + "_trailer.ckpt").path
      try graph.openStore(sqlitePath, externalStore: externalPath) { store in
        for (key, extra): (String, DynamicGraph.Store.Codec) in [("plain", []), ("ezm7", .ezm7)] {
          try store.write(
            key, tensor: tensor, strict: true, codec: codec.union([.externalData, extra]))
        }
      }.get()
      try DynamicGraph.Store.makeTrailerStore(
        sqlitePath, externalStore: externalPath, to: trailerPath)
      try FileManager.default.removeItem(atPath: externalPath)
      XCTAssertTrue(DynamicGraph.Store.isTrailerStore(trailerPath))
      // Reading whole tiles of a larger tensor decodes the payload prefix.
      let partial = graph.variable(.CPU, .NC(16, columns), of: Float.self)
      try graph.openStore(trailerPath, flags: .readOnly) { store in
        for key in ["plain", "ezm7"] {
          XCTAssertEqual(store.codec(for: key), codec.union(.externalData))
          let dense = Tensor<Float>(try XCTUnwrap(store.read(key, codec: .externalData)))
          for i in 0..<rows {
            for j in 0..<columns {
              XCTAssertEqual(dense[i, j], expected[i, j])
            }
          }
          XCTAssertTrue(store.read(key, variable: partial, codec: .externalData))
          for i in 0..<16 {
            for j in 0..<columns {
              XCTAssertEqual(partial[i, j], expected[i, j])
            }
          }
          let modes: [DynamicGraph.Store.Codec] = [
            .externalData, .externalData(.mmap), .externalData(.wholeFile), .externalOnDemand,
          ]
          for mode in modes {
            let packed = try XCTUnwrap(store.read(key, codec: mode.union(.jit)))
            XCTAssertEqual(packed.cTensor.pointee.info.reserved, format)
            XCTAssertEqual(
              Data(bytes: packed.cTensor.pointee.data.u8, count: byteCount), Data(reference))
          }
        }
      }.get()
    }
  }

  // A TMCQ weight with its pair codebook inline (identifier bits 25 - 27 = 7): the data starts with the serialized
  // table, zeros up to 128 + 2 P bytes, then the payload and row scales. It decodes like ccv decodes it, passes
  // through the packed (jit) read and write, external stores included, and a bad table fails the read.
  func testI8XJitReadIntoOtherScaleType() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    let rows = 32
    let columns = 512
    var tensor: Tensor<Float> = Tensor(.CPU, .NC(rows, columns))
    for i in 0..<rows {
      for j in 0..<columns {
        tensor[i, j] = sin(Float(i * columns + j) * 0.07) * 0.5 + Float(i % 3) * 0.1
      }
    }
    let x: Tensor<Float16> = Tensor(.CPU, .NC(2, columns))
    // Float32 weights store Float32 row scales (palettes for q4p ... q8p). A Float16 model asks for
    // Float16, so a JIT read must decode instead of handing it a packed tensor whose scales (or
    // palette) it would read as Float16.
    for codec: DynamicGraph.Store.Codec in [
      .i8x, .i8x(.tmcqn24), .i8x(.q4k), .q4p, .q5p, .q6p, .q7p, .q8p,
    ] {
      let sqlitePath = directory.appendingPathComponent("scale\(codec.rawValue).db").path
      let externalPath = sqlitePath + "-tensordata"
      let externalSqlitePath = directory.appendingPathComponent(
        "scale\(codec.rawValue)-external.db"
      ).path
      let trailerPath = directory.appendingPathComponent("scale\(codec.rawValue)_trailer.ckpt").path
      try graph.openStore(sqlitePath) { store in
        try store.write("w", tensor: tensor, strict: true, codec: codec)
      }.get()
      try graph.openStore(externalSqlitePath, externalStore: externalPath) { store in
        try store.write("w", tensor: tensor, strict: true, codec: codec.union(.externalData))
      }.get()
      try DynamicGraph.Store.makeTrailerStore(
        externalSqlitePath, externalStore: externalPath, to: trailerPath)
      let reads: [(String, DynamicGraph.Store.Codec)] = [
        (sqlitePath, codec), (trailerPath, codec.union(.externalData)),
        (trailerPath, codec.union(.externalData(.mmap))),
        (trailerPath, codec.union(.externalOnDemand)),
      ]
      for (path, readCodec) in reads {
        var w: Tensor<Float>? = nil
        var loaded: Tensor<Float16>? = nil
        try graph.openStore(path, flags: .readOnly) { store in
          w = Tensor<Float>(try XCTUnwrap(store.read("w", codec: readCodec)))
          let linear = Dense(count: rows, noBias: true)
          linear.compile(inputs: graph.variable(x))
          try store.read("linear", model: linear, strict: true, codec: readCodec.union(.jit)) {
            _, _, _, _ in .continue("w")
          }
          loaded = linear.weight.copied(Float16.self)
        }.get()
        let weights = try XCTUnwrap(w)
        let parameter = try XCTUnwrap(loaded)
        XCTAssertEqual(
          parameter.cTensor.pointee.info.datatype, Int32(CCV_16F), "\(path) \(readCodec)")
        for o in 0..<rows {
          for j in 0..<columns {
            XCTAssertEqual(
              Float(parameter[o, j]), weights[o, j], accuracy: 2e-3,
              "\(path) \(readCodec) [\(o), \(j)]")
          }
        }
      }
    }
  }

  func testTMCQInlineCodebook() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    let rows = 32
    let columns = 512
    let count = rows * columns
    var tensor: Tensor<Float> = Tensor(.CPU, .NC(rows, columns))
    for i in 0..<rows {
      for j in 0..<columns {
        tensor[i, j] = sin(Float(i * columns + j) * 0.11) + Float(i % 7) * 0.2
      }
    }
    let codecFormat = Int32(CCV_NNC_QX_8I_ROWWISE_TMCQ_N24)
    let codec: DynamicGraph.Store.Codec = .i8x(.tmcqn24)
    for entries in [Int32(512), Int32(2048)] {
      // A random table, serialized the way ccv serializes it.
      var state: UInt32 = 0x1234_5678 &+ UInt32(entries)
      var pairs = [Int8](repeating: 0, count: Int(entries) * 2)
      for i in 0..<pairs.count {
        state = state &* 1_664_525 &+ 1_013_904_223
        pairs[i] = Int8(Int((state >> 8) % 255) - 127)
      }
      let slot = ccv_nnc_codebook_register(pairs, entries)
      XCTAssertGreaterThan(slot, 0)
      let format = ccv_nnc_8i_rowwise_x_with_inline_codebook(codecFormat, entries)
      let prefixSize = Int(ccv_nnc_8i_rowwise_x_inline_codebook_size(format))
      XCTAssertEqual(prefixSize, 128 + 2 * Int(entries))
      let payloadSize = ccv_nnc_8i_rowwise_x_data_size(codecFormat, Int32(CCV_32F), count, columns)
      XCTAssertEqual(
        ccv_nnc_8i_rowwise_x_data_size(format, Int32(CCV_32F), count, columns), prefixSize + payloadSize)
      var bytes = [UInt8](repeating: 0, count: prefixSize + payloadSize)
      bytes.withUnsafeMutableBytes { buffer in
        XCTAssertEqual(
          ccv_nnc_codebook_serialize(slot, buffer.baseAddress, prefixSize), 16 + 2 * Int(entries))
        XCTAssertEqual(
          ccv_nnc_quantize_8i_rowwise_x(
            tensor.cTensor.pointee.data.u8, Int32(CCV_32F), Int32(CCV_TENSOR_CPU_MEMORY), count,
            columns, codecFormat, nil, 0, nil, 0, buffer.baseAddress! + prefixSize, payloadSize),
          payloadSize)
      }
      XCTAssertEqual(Array(bytes[0..<8]), Array("CCVCBOOK".utf8))
      // ccv's own decode of the inline weights is the reference.
      let expected: Tensor<Float> = Tensor(.CPU, .NC(rows, columns))
      bytes.withUnsafeBytes { buffer in
        XCTAssertEqual(
          ccv_nnc_dequantize_8i_rowwise_x(
            buffer.baseAddress, Int32(CCV_32F), Int32(CCV_TENSOR_CPU_MEMORY), buffer.count,
            columns, format, expected.cTensor.pointee.data.u8, count), 0)
      }
      // The serialized form of tensor.data(using:): identifier, params, then the bytes.
      func serialized(_ bytes: [UInt8], identifier: UInt32) -> Data {
        var data = Data()
        var identifier = identifier
        data.append(Data(bytes: &identifier, count: MemoryLayout<UInt32>.size))
        var params = tensor.cTensor.pointee.info
        data.append(Data(bytes: &params, count: MemoryLayout<ccv_nnc_tensor_param_t>.size))
        data.append(contentsOf: bytes)
        return data
      }
      let identifier: UInt32 = 0x8a1ec4 | 0x0E00_0000
      let fromData = try XCTUnwrap(Tensor<Float>(data: serialized(bytes, identifier: identifier), using: codec))
      for i in 0..<rows {
        for j in 0..<columns {
          XCTAssertEqual(fromData[i, j], expected[i, j])
        }
      }
      // A bad crc32, table value or padding byte fails; so do the file-level codebook ids 1 - 6.
      for corrupt in [12, 16 + 9, 16 + 2 * Int(entries) + 3] {
        var bad = bytes
        bad[corrupt] ^= 1
        XCTAssertNil(Tensor<Float>(data: serialized(bad, identifier: identifier), using: codec))
      }
      for id in 1...6 {
        XCTAssertNil(
          Tensor<Float>(data: serialized(bytes, identifier: 0x8a1ec4 | (UInt32(id) << 25)), using: codec))
      }
      // In a store: write the built-in weights, then make the row inline in place (sqlite), and read it back packed.
      let sqlitePath = directory.appendingPathComponent("inline\(entries).db").path
      try graph.openStore(sqlitePath) { store in
        try store.write("w", tensor: tensor, strict: true, codec: codec)
      }.get()
      var db: OpaquePointer? = nil
      XCTAssertEqual(sqlite3_open(sqlitePath, &db), SQLITE_OK)
      var statement: OpaquePointer? = nil
      XCTAssertEqual(
        sqlite3_prepare_v2(db, "UPDATE tensors SET type = type | ?1, data = ?2 WHERE name = 'w'", -1, &statement, nil),
        SQLITE_OK)
      sqlite3_bind_int64(statement, 1, Int64(0x0E00_0000) << 32)
      let SQLITE_TRANSIENT = unsafeBitCast(OpaquePointer(bitPattern: -1), to: sqlite3_destructor_type.self)
      bytes.withUnsafeBytes { buffer in
        _ = sqlite3_bind_blob(statement, 2, buffer.baseAddress, Int32(buffer.count), SQLITE_TRANSIENT)
      }
      XCTAssertEqual(sqlite3_step(statement), SQLITE_DONE)
      sqlite3_finalize(statement)
      sqlite3_close(db)
      let externalPath = sqlitePath + "-external"
      let externalSqlitePath = directory.appendingPathComponent("inline\(entries)-external.db").path
      let trailerPath = directory.appendingPathComponent("inline\(entries)_trailer.ckpt").path
      var packedCopy: AnyTensor? = nil
      try graph.openStore(sqlitePath, flags: .readOnly) { store in
        let dense = Tensor<Float>(try XCTUnwrap(store.read("w", codec: codec)))
        for i in 0..<rows {
          for j in 0..<columns {
            XCTAssertEqual(dense[i, j], expected[i, j])
          }
        }
        let packed = try XCTUnwrap(store.read("w", codec: [codec, .jit]))
        XCTAssertEqual(packed.cTensor.pointee.info.reserved, format)
        XCTAssertEqual(
          Data(bytes: packed.cTensor.pointee.data.u8, count: bytes.count), Data(bytes))
        packedCopy = packed
      }.get()
      // The packed weights write through with their inline codebook, to an external store and a trailer store.
      try graph.openStore(externalSqlitePath, externalStore: externalPath) { store in
        try store.write("w", tensor: XCTUnwrap(packedCopy), strict: true, codec: [codec, .externalData])
      }.get()
      try DynamicGraph.Store.makeTrailerStore(externalSqlitePath, externalStore: externalPath, to: trailerPath)
      try graph.openStore(trailerPath, flags: .readOnly) { store in
        let dense = Tensor<Float>(try XCTUnwrap(store.read("w", codec: .externalData)))
        for i in 0..<rows {
          for j in 0..<columns {
            XCTAssertEqual(dense[i, j], expected[i, j])
          }
        }
        let modes: [DynamicGraph.Store.Codec] = [
          .externalData, .externalData(.mmap), .externalData(.wholeFile), .externalOnDemand,
        ]
        for mode in modes {
          let packed = try XCTUnwrap(store.read("w", codec: mode.union(.jit)))
          XCTAssertEqual(packed.cTensor.pointee.info.reserved, format)
          XCTAssertEqual(Data(bytes: packed.cTensor.pointee.data.u8, count: bytes.count), Data(bytes))
        }
      }.get()
    }
  }

  // A static-rate FTQ weight (identifier 0x8a1eaa + ccv format) with its pair codebook inline: the serialized table,
  // its flags word (plain, quadrant fold or COSET64 on the fold) and zeros up to 128 + 2 P bytes, then the payload (code, padding, FP16 row
  // scales). It decodes as ccv decodes it, reads packed through every external mode, and a bad table, flags word or
  // scale is not taken as FTQ weights.
  func testFTQInlineCodebook() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    let rows = 32
    let columns = 512
    let count = rows * columns
    // FTQ_N30, as the Inkling 2 Mini experts of the 10 GB export store their first layer.
    let codecFormat = Int32(CCV_NNC_QX_8I_ROWWISE_FTQ_BLOCK_FIRST) + (30 - 8) / 2
    let identifier: UInt32 = 0x8a1ed5
    XCTAssertEqual(ccv_nnc_8i_rowwise_x_is_ftq(codecFormat), 1)
    let entries: Int32 = 512
    let SQLITE_TRANSIENT = unsafeBitCast(OpaquePointer(bitPattern: -1), to: sqlite3_destructor_type.self)
    for flags in [Int32(0), Int32(CCV_NNC_CODEBOOK_FOLD),
      Int32(CCV_NNC_CODEBOOK_FOLD) | Int32(CCV_NNC_CODEBOOK_COSET64)] {
      let folded = flags != 0
      // A random table (non-negative base pairs for the quadrant fold), serialized the way ccv serializes it.
      var state: UInt32 = flags == 0 ? 0x1357_9bdf : flags == 1 ? 0x2468_ace0 : 0x3579_bdf1
      var pairs = [Int8](repeating: 0, count: Int(entries) * 2)
      for i in 0..<pairs.count {
        state = state &* 1_664_525 &+ 1_013_904_223
        pairs[i] = folded ? Int8((state >> 8) % 128) : Int8(Int((state >> 8) % 255) - 127)
      }
      let slot = ccv_nnc_codebook_register_with_flags(pairs, entries, flags)
      XCTAssertGreaterThan(slot, 0)
      let format = ccv_nnc_8i_rowwise_x_with_inline_codebook(codecFormat, entries)
      let prefixSize = Int(ccv_nnc_8i_rowwise_x_inline_codebook_size(format))
      XCTAssertEqual(prefixSize, 128 + 2 * Int(entries))
      let payloadSize = ccv_nnc_8i_rowwise_x_data_size(codecFormat, Int32(CCV_16F), count, columns)
      XCTAssertEqual(
        ccv_nnc_8i_rowwise_x_data_size(format, Int32(CCV_16F), count, columns), prefixSize + payloadSize)
      let schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(codecFormat, UInt64(rows), UInt64(columns))
      var bytes = [UInt8](repeating: 0, count: prefixSize + payloadSize)
      bytes.withUnsafeMutableBytes { buffer in
        XCTAssertEqual(ccv_nnc_codebook_serialize_inline(slot, buffer.baseAddress, prefixSize), prefixSize)
        let blob = buffer.baseAddress! + prefixSize
        let codeBytes = Int((schedule.code_bits + 7) / 8)
        for i in 0..<codeBytes {
          state = state &* 1_664_525 &+ 1_013_904_223
          blob.storeBytes(of: UInt8(state >> 24), toByteOffset: i, as: UInt8.self)
        }
        if schedule.code_bits % 8 != 0 {
          let last = blob.load(fromByteOffset: codeBytes - 1, as: UInt8.self)
          blob.storeBytes(
            of: last & UInt8((1 << (schedule.code_bits % 8)) - 1), toByteOffset: codeBytes - 1,
            as: UInt8.self)
        }
        for r in 0..<rows {
          let scale = Float16(0.001 + Float(r) * 0.0005)
          blob.storeBytes(
            of: scale.bitPattern.littleEndian, toByteOffset: Int(schedule.scale_offset) + 2 * r,
            as: UInt16.self)
        }
      }
      XCTAssertEqual(bytes.count, prefixSize + Int(schedule.scale_offset) + 2 * rows)
      // ccv's own decode of the inline weights, in the FP16 base it decodes on the CPU, is the reference.
      let expected: Tensor<Float16> = Tensor(.CPU, .NC(rows, columns))
      bytes.withUnsafeBytes { buffer in
        XCTAssertEqual(
          ccv_nnc_dequantize_8i_rowwise_x(
            buffer.baseAddress, Int32(CCV_16F), Int32(CCV_TENSOR_CPU_MEMORY), buffer.count,
            columns, format, expected.cTensor.pointee.data.u8, count), 0)
      }
      // A store row: write placeholder TMCQ weights of the shape, then make the row the FP16-base inline FTQ weight
      // in place (sqlite): its identifier, base datatype and bytes.
      var tensor: Tensor<Float> = Tensor(.CPU, .NC(rows, columns))
      for i in 0..<rows {
        for j in 0..<columns {
          tensor[i, j] = Float(i + j) * 0.01
        }
      }
      func makeFTQ(_ path: String, _ data: [UInt8], identifier: UInt32) throws {
        var db: OpaquePointer? = nil
        XCTAssertEqual(sqlite3_open(path, &db), SQLITE_OK)
        defer { sqlite3_close(db) }
        var statement: OpaquePointer? = nil
        XCTAssertEqual(
          sqlite3_prepare_v2(
            db,
            "UPDATE tensors SET type = (type & 0xffffffff) | ?1, datatype = ?2, data = ?3 WHERE name = 'w'",
            -1, &statement, nil), SQLITE_OK)
        defer { sqlite3_finalize(statement) }
        sqlite3_bind_int64(statement, 1, Int64(identifier) << 32)
        sqlite3_bind_int64(statement, 2, Int64(CCV_16F))
        data.withUnsafeBytes { buffer in
          _ = sqlite3_bind_blob(statement, 3, buffer.baseAddress, Int32(buffer.count), SQLITE_TRANSIENT)
        }
        XCTAssertEqual(sqlite3_step(statement), SQLITE_DONE)
      }
      let name = flags == 0 ? "plain" : flags == 1 ? "folded" : "coset64"
      let inlineIdentifier = identifier | 0x0E00_0000
      // A bad crc32, table value, prefix padding byte, unknown flags bit or negative row scale is not taken as FTQ
      // weights, nor is a file-level codebook id. (A row no decoder takes reads as raw bytes of its datatype, as for any
      // codec.)
      let flagsOffset = 16 + 2 * Int(entries)
      var corruptions: [([UInt8], UInt32)] = []
      for corrupt in [12, 16 + 9, flagsOffset + 8, prefixSize + Int(schedule.scale_offset) + 1] {
        var bad = bytes
        bad[corrupt] ^= corrupt == prefixSize + Int(schedule.scale_offset) + 1 ? 0x80 : 1
        corruptions.append((bad, inlineIdentifier))
      }
      var badFlags = bytes
      badFlags[flagsOffset] |= 4
      corruptions.append((badFlags, inlineIdentifier))
      // COSET64 without the fold (flags 2) is not a flags word.
      var cosetAlone = bytes
      cosetAlone[flagsOffset] = 2
      corruptions.append((cosetAlone, inlineIdentifier))
      if !folded {
        // A folded table, COSET64 or not, needs non-negative base pairs.
        for named: UInt8 in [1, 3] {
          var foldNamed = bytes
          foldNamed[flagsOffset] = named
          corruptions.append((foldNamed, inlineIdentifier))
        }
      }
      corruptions.append((bytes, identifier | (1 << 25)))
      for (index, (bad, badIdentifier)) in corruptions.enumerated() {
        let path = directory.appendingPathComponent("bad-\(name)-\(index).db").path
        try graph.openStore(path) { store in
          try store.write("w", tensor: tensor, strict: true, codec: .i8x(.tmcqn24))
        }.get()
        try makeFTQ(path, bad, identifier: badIdentifier)
        try graph.openStore(path, flags: .readOnly) { store in
          let read = store.read("w", codec: [.i8x, .ezm7, .jit])
          XCTAssertNotEqual(
            read.map { $0.cTensor.pointee.info.datatype & 0xFF000 }, Int32(CCV_QX),
            "\(name) corruption \(index)")
        }.get()
      }
      let sqlitePath = directory.appendingPathComponent("\(name).db").path
      try graph.openStore(sqlitePath) { store in
        try store.write("w", tensor: tensor, strict: true, codec: .i8x(.tmcqn24))
      }.get()
      try makeFTQ(sqlitePath, bytes, identifier: inlineIdentifier)
      // As Draw Things reads (.i8x alone takes only Q8 row-wise weights): the generic decoders.
      func check(_ store: DynamicGraph.Store, _ codec: DynamicGraph.Store.Codec) throws {
        let codec = codec.union(.ezm7)
        let dense = Tensor<Float16>(try XCTUnwrap(store.read("w", codec: codec), "\(name) \(codec)"))
        for i in 0..<rows {
          for j in 0..<columns {
            XCTAssertEqual(dense[i, j], expected[i, j], "\(name) \(codec) [\(i), \(j)]")
          }
        }
        // Packed (jit): the format with its inline codebook, the FP16 base and the bytes as stored.
        let packed = try XCTUnwrap(store.read("w", codec: codec.union(.jit)), "\(name) \(codec)")
        let info = packed.cTensor.pointee.info
        XCTAssertEqual(info.datatype & 0xFF000, Int32(CCV_QX), "\(name) \(codec)")
        XCTAssertEqual((info.datatype & 0xFF) << 12, Int32(CCV_16F), "\(name) \(codec)")
        XCTAssertEqual(info.reserved, format, "\(name) \(codec)")
        XCTAssertEqual(
          Data(bytes: packed.cTensor.pointee.data.u8, count: bytes.count), Data(bytes),
          "\(name) \(codec)")
      }
      try graph.openStore(sqlitePath, flags: .readOnly) { store in
        XCTAssertEqual(store.codec(for: "w"), .i8x)
        try check(store, .i8x)
      }.get()
      // The same row as external data in a trailer store: the bytes appended to the external file at an aligned
      // offset that the row names.
      let externalSqlitePath = directory.appendingPathComponent("\(name)-external.db").path
      let externalPath = externalSqlitePath + "-tensordata"
      let trailerPath = directory.appendingPathComponent("\(name)_trailer.ckpt").path
      try graph.openStore(externalSqlitePath, externalStore: externalPath) { store in
        try store.write("w", tensor: tensor, strict: true, codec: [.i8x(.tmcqn24), .externalData])
      }.get()
      let handle = try FileHandle(forUpdating: URL(fileURLWithPath: externalPath))
      let end = try handle.seekToEnd()
      let offset = (end + 16_383) / 16_384 * 16_384
      try handle.seek(toOffset: offset)
      try handle.write(contentsOf: Data(bytes))
      try handle.close()
      var location = [UInt64(offset), UInt64(bytes.count)]
      let locationBytes = location.withUnsafeMutableBytes { [UInt8]($0) }
      try makeFTQ(externalSqlitePath, locationBytes, identifier: inlineIdentifier | 0x1000_0000)
      try DynamicGraph.Store.makeTrailerStore(
        externalSqlitePath, externalStore: externalPath, to: trailerPath)
      try graph.openStore(trailerPath, flags: .readOnly) { store in
        XCTAssertEqual(store.codec(for: "w"), [.i8x, .externalData])
        let modes: [DynamicGraph.Store.Codec] = [
          .externalData, .externalData(.mmap), .externalData(.wholeFile), .externalOnDemand,
        ]
        for mode in modes {
          try check(store, mode.union(.i8x))
        }
      }.get()
    }
  }

  // Static- and variable-rate FTQ with the 18-bit state window (ccv format bits 26 - 27, w = 1): identifier
  // 0x8a1eaa + codec + 0x100 w (0x8a1fca ... 0x8a2049), read as ccv format codec | (w << 26). Built-in, plain inline and
  // folded inline tables, SR (FTQ_N30) and VR (FTQ_VR_N24): every row decodes as ccv decodes it with the window and
  // reads packed with the window through every external mode; the same bytes under the w = 0 identifier read as before
  // (16-bit window, other values); w = 2, the gap past the w = 0 block and the unopened codes of the w = 1 block name
  // no format.
  func testFTQStateWindowIdentifiers() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    let rows = 64
    let columns = 256
    let count = rows * columns
    let windowFormat = Int32(1) << Int32(CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT)
    let SQLITE_TRANSIENT = unsafeBitCast(OpaquePointer(bitPattern: -1), to: sqlite3_destructor_type.self)
    var tensor: Tensor<Float> = Tensor(.CPU, .NC(rows, columns))
    for i in 0..<rows {
      for j in 0..<columns {
        tensor[i, j] = Float(i + j) * 0.01
      }
    }
    func makeFTQ(_ path: String, _ data: [UInt8], identifier: UInt32) throws {
      var db: OpaquePointer? = nil
      XCTAssertEqual(sqlite3_open(path, &db), SQLITE_OK)
      defer { sqlite3_close(db) }
      var statement: OpaquePointer? = nil
      XCTAssertEqual(
        sqlite3_prepare_v2(
          db,
          "UPDATE tensors SET type = (type & 0xffffffff) | ?1, datatype = ?2, data = ?3 WHERE name = 'w'",
          -1, &statement, nil), SQLITE_OK)
      defer { sqlite3_finalize(statement) }
      sqlite3_bind_int64(statement, 1, Int64(identifier) << 32)
      sqlite3_bind_int64(statement, 2, Int64(CCV_16F))
      data.withUnsafeBytes { buffer in
        _ = sqlite3_bind_blob(statement, 3, buffer.baseAddress, Int32(buffer.count), SQLITE_TRANSIENT)
      }
      XCTAssertEqual(sqlite3_step(statement), SQLITE_DONE)
    }
    func storeRow(_ name: String, _ data: [UInt8], identifier: UInt32) throws -> String {
      let path = directory.appendingPathComponent("\(name).db").path
      try graph.openStore(path) { store in
        try store.write("w", tensor: tensor, strict: true, codec: .i8x(.tmcqn24))
      }.get()
      try makeFTQ(path, data, identifier: identifier)
      return path
    }
    // ccv's CPU decode of the bytes with format, as FP16.
    func decode(_ bytes: [UInt8], format: Int32) -> Tensor<Float16> {
      let out: Tensor<Float16> = Tensor(.CPU, .NC(rows, columns))
      bytes.withUnsafeBytes { buffer in
        XCTAssertEqual(
          ccv_nnc_dequantize_8i_rowwise_x(
            buffer.baseAddress, Int32(CCV_16F), Int32(CCV_TENSOR_CPU_MEMORY), buffer.count, columns,
            format, out.cTensor.pointee.data.u8, count), 0)
      }
      return out
    }
    func check(
      _ store: DynamicGraph.Store, _ codec: DynamicGraph.Store.Codec, _ name: String, format: Int32,
      expected: Tensor<Float16>, bytes: [UInt8]
    ) throws {
      let codec = codec.union(.ezm7)
      let dense = Tensor<Float16>(try XCTUnwrap(store.read("w", codec: codec), "\(name) \(codec)"))
      var mismatches = 0
      for i in 0..<rows {
        for j in 0..<columns where dense[i, j] != expected[i, j] {
          mismatches += 1
        }
      }
      XCTAssertEqual(mismatches, 0, "\(name) \(codec) dense")
      let packed = try XCTUnwrap(store.read("w", codec: codec.union(.jit)), "\(name) \(codec)")
      let info = packed.cTensor.pointee.info
      XCTAssertEqual(info.datatype & 0xFF000, Int32(CCV_QX), "\(name) \(codec)")
      XCTAssertEqual((info.datatype & 0xFF) << 12, Int32(CCV_16F), "\(name) \(codec)")
      XCTAssertEqual(info.reserved, format, "\(name) \(codec)")
      // The bytes only of a packed tensor that holds them (a raw read of the row is another size).
      guard info.datatype & 0xFF000 == Int32(CCV_QX),
        ccv_nnc_tensor_data_size_without_padding(info) >= bytes.count
      else { return }
      XCTAssertEqual(
        Data(bytes: packed.cTensor.pointee.data.u8, count: bytes.count), Data(bytes), "\(name) \(codec)")
    }
    let entries: Int32 = 512
    var checked = 0
    for vr in [false, true] {
      // FTQ_N30 (0x8a1ed5 / 0x8a1fd5) and FTQ_VR_N24 with tile row rates 16, 32, 24 and 24.
      let codec =
        vr
        ? Int32(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_BLOCK_FIRST) + (24 - 8) / 2
        : Int32(CCV_NNC_QX_8I_ROWWISE_FTQ_BLOCK_FIRST) + (30 - 8) / 2
      XCTAssertEqual(ccv_nnc_8i_rowwise_x_is_ftq_any(codec), 1)
      let identifier16 = 0x8a1eaa + UInt32(codec)
      let identifier18 = identifier16 + 0x100
      XCTAssertEqual(identifier16, vr ? 0x8a1f12 : 0x8a1ed5)
      XCTAssertEqual(identifier18, vr ? 0x8a2012 : 0x8a1fd5)
      let format18 = codec | windowFormat
      XCTAssertEqual(ccv_nnc_8i_rowwise_x_ftq_window(format18), 1)
      // The payload: random code, zero padding, FP16 row scales (and for VR the tile row offsets in front).
      var state: UInt32 = vr ? 0x0f1e_2d3c : 0x4b5a_6978
      let payloadSize = ccv_nnc_8i_rowwise_x_data_size(format18, Int32(CCV_16F), count, columns)
      XCTAssertEqual(payloadSize, ccv_nnc_8i_rowwise_x_data_size(codec, Int32(CCV_16F), count, columns))
      var payload = [UInt8](repeating: 0, count: payloadSize)
      payload.withUnsafeMutableBytes { buffer in
        let blob = buffer.baseAddress!
        var codeStart = 0
        var codeBytes = 0
        if vr {
          let rates = [16, 32, 24, 24]
          var offset: UInt32 = 0
          for r in 0...rates.count {
            blob.storeBytes(of: offset.littleEndian, toByteOffset: 4 * r, as: UInt32.self)
            if r < rates.count { offset += UInt32(columns / 16 * rates[r] / 2) }
          }
          codeStart = 4 * (rates.count + 1)
          codeBytes = Int(offset) * 4
        } else {
          let schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(codec, UInt64(rows), UInt64(columns))
          codeBytes = Int(schedule.code_bits / 8)
        }
        for i in 0..<codeBytes {
          state = state &* 1_664_525 &+ 1_013_904_223
          blob.storeBytes(of: UInt8(state >> 24), toByteOffset: codeStart + i, as: UInt8.self)
        }
        for r in 0..<rows {
          let scale = Float16(0.001 + Float(r) * 0.0005)
          blob.storeBytes(
            of: scale.bitPattern.littleEndian, toByteOffset: payloadSize - 2 * rows + 2 * r, as: UInt16.self)
        }
      }
      for table in ["built-in", "plain", "folded"] {
        let name = "\(vr ? "vr" : "sr")-\(table)"
        var bytes = payload
        var format = format18
        if table != "built-in" {
          let folded = table == "folded"
          var pairs = [Int8](repeating: 0, count: Int(entries) * 2)
          for i in 0..<pairs.count {
            state = state &* 1_664_525 &+ 1_013_904_223
            pairs[i] = folded ? Int8((state >> 8) % 128) : Int8(Int((state >> 8) % 255) - 127)
          }
          let slot = ccv_nnc_codebook_register_with_flags(
            pairs, entries, folded ? Int32(CCV_NNC_CODEBOOK_FOLD) : 0)
          XCTAssertGreaterThan(slot, 0)
          format = ccv_nnc_8i_rowwise_x_with_inline_codebook(format18, entries)
          XCTAssertEqual(ccv_nnc_8i_rowwise_x_ftq_window(format), 1, name)
          let prefixSize = Int(ccv_nnc_8i_rowwise_x_inline_codebook_size(format))
          var prefix = [UInt8](repeating: 0, count: prefixSize)
          prefix.withUnsafeMutableBytes { buffer in
            XCTAssertEqual(ccv_nnc_codebook_serialize_inline(slot, buffer.baseAddress, prefixSize), prefixSize)
          }
          bytes = prefix + payload
        }
        let inlineBits: UInt32 = table == "built-in" ? 0 : 0x0E00_0000
        // ccv's own decodes are the reference: with the window, and the same bytes with the 16-bit window, which differ.
        let expected = decode(bytes, format: format)
        let format16 = format & ~Int32(CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_MASK)
        let expected16 = decode(bytes, format: format16)
        var differs = false
        for i in 0..<rows {
          for j in 0..<columns where expected[i, j] != expected16[i, j] {
            differs = true
          }
        }
        XCTAssertTrue(differs, "\(name): the 16-bit window decodes the bytes to other values")
        // The 18-bit identifier.
        let path = try storeRow(name, bytes, identifier: identifier18 | inlineBits)
        try graph.openStore(path, flags: .readOnly) { store in
          XCTAssertEqual(store.codec(for: "w"), .i8x, name)
          try check(store, .i8x, name, format: format, expected: expected, bytes: bytes)
        }.get()
        // The 16-bit identifier of the same bytes reads as before: the 16-bit format and values.
        let path16 = try storeRow("\(name)-16", bytes, identifier: identifier16 | inlineBits)
        try graph.openStore(path16, flags: .readOnly) { store in
          XCTAssertEqual(store.codec(for: "w"), .i8x, "\(name) 16")
          try check(store, .i8x, "\(name) 16", format: format16, expected: expected16, bytes: bytes)
        }.get()
        // The 18-bit row as external data in a trailer store, through every external mode.
        let externalSqlitePath = directory.appendingPathComponent("\(name)-external.db").path
        let externalPath = externalSqlitePath + "-tensordata"
        let trailerPath = directory.appendingPathComponent("\(name)_trailer.ckpt").path
        try graph.openStore(externalSqlitePath, externalStore: externalPath) { store in
          try store.write("w", tensor: tensor, strict: true, codec: [.i8x(.tmcqn24), .externalData])
        }.get()
        let handle = try FileHandle(forUpdating: URL(fileURLWithPath: externalPath))
        let end = try handle.seekToEnd()
        let offset = (end + 16_383) / 16_384 * 16_384
        try handle.seek(toOffset: offset)
        try handle.write(contentsOf: Data(bytes))
        try handle.close()
        var location = [UInt64(offset), UInt64(bytes.count)]
        let locationBytes = location.withUnsafeMutableBytes { [UInt8]($0) }
        try makeFTQ(externalSqlitePath, locationBytes, identifier: identifier18 | inlineBits | 0x1000_0000)
        try DynamicGraph.Store.makeTrailerStore(
          externalSqlitePath, externalStore: externalPath, to: trailerPath)
        try graph.openStore(trailerPath, flags: .readOnly) { store in
          XCTAssertEqual(store.codec(for: "w"), [.i8x, .externalData], name)
          let modes: [DynamicGraph.Store.Codec] = [
            .externalData, .externalData(.mmap), .externalData(.wholeFile), .externalOnDemand,
          ]
          for mode in modes {
            try check(store, mode.union(.i8x), "\(name) external", format: format, expected: expected, bytes: bytes)
          }
        }.get()
        checked += 1
      }
      // No format: the 20-bit window (w = 2, 0x200 past the 16-bit identifier), and the 22-bit one.
      var rejected: [UInt32] = [identifier16 + 0x200, identifier16 + 0x300]
      if !vr {
        // The gap past the 16-bit block (codec 160) and the codes of the 18-bit block that are not open: n8 (0x8a1fca,
        // codec 32), n14 (codec 35), VR nm90 (codec 137) and codec 159 (0x8a2049, the block's last), and codec 31
        // below the block and 160 past it; FTQ_N16 at 18 bits (0x8a1fce) is the first that reads.
        rejected += [0x8a1f4a, 0x8a1fc9, 0x8a1fca, 0x8a1fcd, 0x8a2033, 0x8a2049, 0x8a204a]
      }
      for (index, bad) in rejected.enumerated() {
        let path = try storeRow("\(vr ? "vr" : "sr")-rejected-\(index)", payload, identifier: bad)
        try graph.openStore(path, flags: .readOnly) { store in
          XCTAssertEqual(store.codec(for: "w"), [], String(format: "0x%x", bad))
          let read = store.read("w", codec: [.i8x, .ezm7, .jit])
          XCTAssertNotEqual(
            read.map { $0.cTensor.pointee.info.datatype & 0xFF000 }, Int32(CCV_QX), String(format: "0x%x", bad))
        }.get()
      }
    }
    XCTAssertEqual(checked, 6)
    // The first and last codes of the 18-bit block that read: FTQ_N16 (0x8a1fce) and FTQ_VR_N88 (0x8a2032).
    for (identifier, codec) in [
      (UInt32(0x8a1fce), Int32(CCV_NNC_QX_8I_ROWWISE_FTQ_N16)),
      (UInt32(0x8a2032), Int32(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88)),
    ] {
      XCTAssertEqual(identifier, 0x8a1eaa + UInt32(codec) + 0x100)
      let format = codec | windowFormat
      let size = ccv_nnc_8i_rowwise_x_data_size(format, Int32(CCV_16F), count, columns)
      var bytes = [UInt8](repeating: 0, count: size)
      if ccv_nnc_8i_rowwise_x_is_ftq_vr(codec) != 0 {
        // Every tile row at n88: the offsets, a zero code and zero scales.
        for r in 0...(rows / 16) {
          let offset = UInt32(r * columns / 16 * 88 / 2)
          withUnsafeBytes(of: offset.littleEndian) { bytes.replaceSubrange((4 * r)..<(4 * r + 4), with: $0) }
        }
      }
      let expected = decode(bytes, format: format)
      let path = try storeRow(String(format: "edge-%x", identifier), bytes, identifier: identifier)
      try graph.openStore(path, flags: .readOnly) { store in
        XCTAssertEqual(store.codec(for: "w"), .i8x, String(format: "0x%x", identifier))
        try check(store, .i8x, String(format: "0x%x", identifier), format: format, expected: expected, bytes: bytes)
      }.get()
    }
  }

  func testWriteTensorWithI8XFormatRejectsInvalidImatrix() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .NC(4, 128))
    for i in 0..<4 {
      for j in 0..<128 {
        tensor[i, j] = Float16(i + j) * 0.03125
      }
    }
    var imatrix: Tensor<Float> = Tensor(.CPU, .C(127))
    for i in 0..<127 {
      imatrix[i] = 1
    }
    var rejected = 0
    var unexpectedError: Error? = nil
    graph.openStore("test/tmp.db") { store in
      let codecs: [DynamicGraph.Store.Codec] = [.i8x, .i8x(.q4k)]
      for (index, codec) in codecs.enumerated() {
        do {
          try store.write(
            "i8x-invalid-imatrix-\(index)", tensor: tensor, strict: true, codec: codec,
            imatrix: imatrix)
        } catch DynamicGraph.Store.ModelWriteError.invalidI8XImatrix {
          rejected += 1
        } catch {
          unexpectedError = error
        }
      }
    }
    XCTAssertEqual(rejected, 2)
    XCTAssertNil(unexpectedError)
  }

  func testWriteTensorAndReadBackWithI8XAndExternalStore() throws {
    let graph = DynamicGraph()
    var tensor: Tensor<Float16> = Tensor(.CPU, .NC(16, 128))
    for i in 0..<16 {
      for j in 0..<128 {
        tensor[i, j] = Float16(i) * 0.125 + Float16(j - 32) * 0.1875
      }
    }
    var readout: AnyTensor? = nil
    var readoutCodec: DynamicGraph.Store.Codec? = nil
    graph.openStore("test/tmp.db", externalStore: "test/tmp.db-tensordata") { store in
      store.write("a", tensor: tensor, codec: [.externalData, .i8x])
      readout = store.read("a", codec: [.externalData, .i8x])
      readoutCodec = store.codec(for: "a")
    }
    XCTAssertEqual(readoutCodec!, [.i8x, .externalData])
    let varf = Tensor<Float16>(readout!)
    for i in 0..<16 {
      for j in 0..<128 {
        XCTAssertEqual(varf[i, j], tensor[i, j], accuracy: 0.25)
      }
    }
  }

  func testMakeTrailerStoreAndReadBackWithExternalData() throws {
    let sqliteStore = "test/tmp_trailer.db"
    let externalStore = "test/tmp_trailer.db-tensordata"
    let trailerStore = "test/tmp_trailer_combined.db"
    let bogusExternalStore = "test/tmp_trailer_bogus"
    removeFiles(sqliteStore, externalStore, trailerStore, bogusExternalStore)

    let graph = DynamicGraph()
    var tensor: Tensor<Float32> = Tensor(.CPU, .C(4))
    tensor[0] = 1.25
    tensor[1] = -2.5
    tensor[2] = 3.75
    tensor[3] = -4.125
    graph.openStore(sqliteStore, externalStore: externalStore) { store in
      store.write("raw", tensor: tensor, codec: .externalData)
    }

    try DynamicGraph.Store.makeTrailerStore(
      sqliteStore, externalStore: externalStore, to: trailerStore)
    XCTAssertFalse(DynamicGraph.Store.isTrailerStore(sqliteStore))
    XCTAssertTrue(DynamicGraph.Store.isTrailerStore(trailerStore))
    XCTAssertEqual(trailerOffset(trailerStore) % 16_384, 0)

    var readout: AnyTensor? = nil
    var mmapReadout: AnyTensor? = nil
    graph.openStore(trailerStore, externalStore: bogusExternalStore) { store in
      readout = store.read("raw", codec: .externalData)
      mmapReadout = store.read("raw", codec: [.externalData(.mmap), .jit])
    }
    XCTAssertFalse(FileManager.default.fileExists(atPath: bogusExternalStore))
    let varf = Tensor<Float32>(readout!)
    let mmapVarf = Tensor<Float32>(mmapReadout!)
    for i in 0..<4 {
      XCTAssertEqual(varf[i], tensor[i])
      XCTAssertEqual(mmapVarf[i], tensor[i])
    }
  }

  func testTrailerStoreReadsTrailerAndWritesExternalStore() throws {
    let sqliteStore = "test/tmp_trailer_write.db"
    let externalStore = "test/tmp_trailer_write.db-tensordata"
    let trailerStore = "test/tmp_trailer_write_combined.db"
    let sidecarExternalStore = "test/tmp_trailer_write_sidecar"
    removeFiles(sqliteStore, externalStore, trailerStore, sidecarExternalStore)

    let graph = DynamicGraph()
    var original: Tensor<Float32> = Tensor(.CPU, .C(3))
    original[0] = 1
    original[1] = 2
    original[2] = 3
    graph.openStore(sqliteStore, externalStore: externalStore) { store in
      store.write("original", tensor: original, codec: .externalData)
    }
    try DynamicGraph.Store.makeTrailerStore(
      sqliteStore, externalStore: externalStore, to: trailerStore)

    var added: Tensor<Float32> = Tensor(.CPU, .C(3))
    added[0] = -1
    added[1] = -2
    added[2] = -3
    var originalReadout: AnyTensor? = nil
    var writeError: Error? = nil
    graph.openStore(trailerStore, externalStore: sidecarExternalStore) { store in
      do {
        try store.write("added", tensor: added, strict: true, codec: .externalData)
      } catch {
        writeError = error
      }
      originalReadout = store.read("original", codec: .externalData)
    }
    XCTAssertNil(writeError)
    XCTAssertTrue(FileManager.default.fileExists(atPath: sidecarExternalStore))
    let originalVarf = Tensor<Float32>(originalReadout!)
    for i in 0..<3 {
      XCTAssertEqual(originalVarf[i], original[i])
    }

    var originalReopenReadout: AnyTensor? = nil
    graph.openStore(trailerStore, externalStore: sidecarExternalStore) { store in
      originalReopenReadout = store.read("original", codec: .externalData)
    }
    XCTAssertNotNil(originalReopenReadout)
  }

  static let allTests = [
    ("testReadNonexistTensor", testReadNonexistTensor),
    ("testReadExistTensorWithShape", testReadExistTensorWithShape),
    ("testReadExistTensorWithoutShape", testReadExistTensorWithoutShape),
    ("testReadExistRawTensor", testReadExistRawTensor),
    ("testReadExistTensorGroupWithoutShape", testReadExistTensorGroupWithoutShape),
    ("testWriteTensorAndReadBack", testWriteTensorAndReadBack),
    ("testWriteTensorConstantAndReadBack", testWriteTensorConstantAndReadBack),
    ("testWriteTensorsAndRetrieveKeys", testWriteTensorsAndRetrieveKeys),
    ("testWriteTensorReadBackAndDelete", testWriteTensorReadBackAndDelete),
    ("testWriteModelAndReadWithDifferentName", testWriteModelAndReadWithDifferentName),
    ("testWriteModelAndReadFromDifferentStore", testWriteModelAndReadFromDifferentStore),
    ("testWriteModelAndLoadFromNothing", testWriteModelAndLoadFromNothing),
    ("testWriteModelWriteDifferentNameAndRead", testWriteModelWriteDifferentNameAndRead),
    ("testWriteTensorAndReadBackWithFPZIP", testWriteTensorAndReadBackWithFPZIP),
    ("testWriteTensorAndReadBackWithFPZIPFloat16", testWriteTensorAndReadBackWithFPZIPFloat16),
    (
      "testWriteTensorAndReadBackWithLargerFPZIPFloat16",
      testWriteTensorAndReadBackWithLargerFPZIPFloat16
    ),
    ("testWriteTensorAndReadBackWithFPZIPDouble", testWriteTensorAndReadBackWithFPZIPDouble),
    ("testWriteTensorAndReadBackWithZIP", testWriteTensorAndReadBackWithZIP),
    ("testWriteTensorAndReadBackPartialWithZIP", testWriteTensorAndReadBackPartialWithZIP),
    ("testWriteTensorAndReadBackWithEZM7", testWriteTensorAndReadBackWithEZM7),
    ("testWriteTensorAndReadBackPartialWithEZM7", testWriteTensorAndReadBackPartialWithEZM7),
    ("testWriteTensorAndReadBackWithQ4P", testWriteTensorAndReadBackWithQ4P),
    ("testWriteTensorAndReadBackPartialWithQ4P", testWriteTensorAndReadBackPartialWithQ4P),
    ("testWriteTensorAndReadBackWithQ5P", testWriteTensorAndReadBackWithQ5P),
    ("testWriteTensorAndReadBackPartialWithQ5P", testWriteTensorAndReadBackPartialWithQ5P),
    ("testWriteTensorAndReadBackWithQ6P", testWriteTensorAndReadBackWithQ6P),
    ("testWriteTensorAndReadBackPartialWithQ6P", testWriteTensorAndReadBackPartialWithQ6P),
    ("testWriteTensorAndReadBackWithQ7P", testWriteTensorAndReadBackWithQ7P),
    ("testWriteTensorAndReadBackPartialWithQ7P", testWriteTensorAndReadBackPartialWithQ7P),
    ("testWriteTensorAndReadBackWithQ8P", testWriteTensorAndReadBackWithQ8P),
    ("testWriteTensorAndReadBackPartialWithQ8P", testWriteTensorAndReadBackPartialWithQ8P),
    (
      "testWriteTensorAndReadBackWithQ8PAndExternalStore",
      testWriteTensorAndReadBackWithQ8PAndExternalStore
    ),
    ("testWriteTensorAndReadBackWithI8X", testWriteTensorAndReadBackWithI8X),
    ("testWriteTensorAndReadBackPartialWithI8X", testWriteTensorAndReadBackPartialWithI8X),
    ("testWriteTensorAndReadBackWithI8XJit", testWriteTensorAndReadBackWithI8XJit),
    ("testWriteTensorAndReadBackWithI8XImatrix", testWriteTensorAndReadBackWithI8XImatrix),
    ("testWriteTensorAndReadBackWithI8XFormats", testWriteTensorAndReadBackWithI8XFormats),
    ("testI8XHadamard256RoundTrip", testI8XHadamard256RoundTrip),
    ("testIQ1FormatsInTrailerStore", testIQ1FormatsInTrailerStore),
    ("testTMCQFormatsInTrailerStore", testTMCQFormatsInTrailerStore),
    ("testTMCQInlineCodebook", testTMCQInlineCodebook),
    ("testFTQInlineCodebook", testFTQInlineCodebook),
    ("testFTQStateWindowIdentifiers", testFTQStateWindowIdentifiers),
    ("testI8XJitReadIntoOtherScaleType", testI8XJitReadIntoOtherScaleType),
    (
      "testWriteTensorAndReadBackWithI8XFormatsAndExternalStore",
      testWriteTensorAndReadBackWithI8XFormatsAndExternalStore
    ),
    (
      "testWriteTensorWithI8XFormatRejectsInvalidImatrix",
      testWriteTensorWithI8XFormatRejectsInvalidImatrix
    ),
    (
      "testWriteTensorAndReadBackWithI8XAndExternalStore",
      testWriteTensorAndReadBackWithI8XAndExternalStore
    ),
    (
      "testMakeTrailerStoreAndReadBackWithExternalData",
      testMakeTrailerStoreAndReadBackWithExternalData
    ),
    (
      "testTrailerStoreReadsTrailerAndWritesExternalStore",
      testTrailerStoreReadsTrailerAndWritesExternalStore
    ),
    ("testWriteTensorAndReadBackCodec", testWriteTensorAndReadBackCodec),
  ]
}
