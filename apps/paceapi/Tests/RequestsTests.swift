import Foundation
import XCTest
@testable import paceapi

final class RequestsTests: XCTestCase {
    func testWideDecoderRequiresMaxLongAudioAndAvailableMemory() {
        let threshold: UInt64 = 2 << 30
        for (seconds, pace, available, expected) in [
            (1410.0, "max", threshold, 32), (1411, "max", threshold, 48),
            (4500, "max", threshold - 1, 32), (4500, "balanced", threshold, 32),
            (4500, "eco", threshold, 32)
        ] {
            let result = schedule(seconds, ane: true, pace: pace, available: available)
            XCTAssertEqual(result.decBatch, expected)
        }
    }

    // Exercise arbitrary TCP splits, including a boundary-like byte sequence
    // inside the binary payload. No inference workers or weights required.
    func testBinaryMultipartSplitAtEveryByte() throws {
        let samples = Data([0, 0xff, 0x80]) + Data("\r\n--AbCd-not-a-delimiter\r\n".utf8) + Data([1, 0])
        let body = Data(("--AbCd\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\npacetranscribe\r\n" +
            "--AbCd\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.wav\"\r\n\r\n").utf8)
            + samples + Data("\r\n--AbCd--\r\n".utf8)
        for width in [1, 2, 7, 64, body.count] {
            let root = try temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            let upload = try RequestBody(jsonBody: false, contentType: "multipart/form-data; boundary=\"AbCd\"",
                                         contentLength: nil, directory: root)
            for start in stride(from: 0, to: body.count, by: width) {
                try upload.append(body[start..<min(start + width, body.count)])
            }
            let result = try upload.finishTranscription()
            XCTAssertEqual(try Data(contentsOf: result.input), samples)
        }
    }
}
