import Foundation
import CoreGraphics
import ImageIO
import Vision

// The helper emits only protocol records on stdout. Diagnostics go to stderr.
enum HelperError: Error {
    case unreadable(String)
    case recognition(String)
}

func fail(_ message: String, code: Int32) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(code)
}

func emit(_ record: [String: Any]) throws {
    let data = try JSONSerialization.data(
        withJSONObject: record,
        options: [.sortedKeys, .withoutEscapingSlashes]
    )
    print(String(decoding: data, as: UTF8.self))
}

func round6(_ value: Double) -> Double {
    return (value * 1_000_000.0).rounded() / 1_000_000.0
}

func imageOrientation(_ source: CGImageSource) -> CGImagePropertyOrientation {
    guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
          let raw = properties[kCGImagePropertyOrientation] as? UInt32,
          let orientation = CGImagePropertyOrientation(rawValue: raw) else {
        return .up
    }
    return orientation
}

func displayDimensions(_ image: CGImage, orientation: CGImagePropertyOrientation) -> (Int, Int) {
    switch orientation {
    case .left, .leftMirrored, .right, .rightMirrored:
        return (image.height, image.width)
    default:
        return (image.width, image.height)
    }
}

func recognizeText(
    _ cgImage: CGImage, orientation: CGImagePropertyOrientation, index: Int
) throws -> [VNRecognizedTextObservation] {
    var lastError: Error?
    let backoff: [TimeInterval] = [0.5, 1.0, 2.0, 4.0]
    // Vision can fail transiently under heavy load; retry with a fresh request and handler.
    for attempt in 0..<5 {
        if attempt > 0 {
            Thread.sleep(forTimeInterval: backoff[attempt - 1])
        }
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = attempt < 4 ? .accurate : .fast
        request.usesLanguageCorrection = false
        // Pin English Latin so Vision does not emit confusable scripts in ASCII identifiers.
        request.recognitionLanguages = ["en-US"]
        if #available(macOS 13.0, *) {
            request.automaticallyDetectsLanguage = false
        }
        let handler = VNImageRequestHandler(
            cgImage: cgImage, orientation: orientation, options: [:]
        )
        do {
            try handler.perform([request])
            return request.results ?? []
        } catch {
            lastError = error
        }
    }
    throw HelperError.recognition(
        "Vision failed at image \(index): \(lastError?.localizedDescription ?? "unknown error")"
    )
}

func readImage(_ path: String, index: Int) throws -> [String: Any] {
    guard FileManager.default.isReadableFile(atPath: path) else {
        throw HelperError.unreadable("Cannot read image: \(path)")
    }
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw HelperError.unreadable("Cannot decode image: \(path)")
    }
    let orientation = imageOrientation(source)
    let (width, height) = displayDimensions(cgImage, orientation: orientation)
    guard width > 0, height > 0 else {
        throw HelperError.unreadable("Image has invalid dimensions: \(path)")
    }
    let rawObservations = try recognizeText(cgImage, orientation: orientation, index: index)
    let observations = rawObservations.sorted {
        if $0.boundingBox.maxY != $1.boundingBox.maxY {
            return $0.boundingBox.maxY > $1.boundingBox.maxY
        }
        return $0.boundingBox.minX < $1.boundingBox.minX
    }
    var lines: [[String: Any]] = []
    lines.reserveCapacity(observations.count)
    for observation in observations {
        guard let top = observation.topCandidates(1).first else {
            continue
        }
        let box = observation.boundingBox
        // Convert Vision's normalized bottom-left box to top-left origin.
        let x = round6(max(0.0, min(1.0, Double(box.minX))))
        let y = round6(max(0.0, min(1.0, 1.0 - Double(box.maxY))))
        let right = round6(max(x, min(1.0, Double(box.maxX))))
        let bottom = round6(max(y, min(1.0, 1.0 - Double(box.minY))))
        let w = round6(max(0.0, right - x))
        let h = round6(max(0.0, bottom - y))
        let confidence = round6(max(0.0, min(1.0, Double(top.confidence))))
        lines.append([
            "text": top.string,
            "confidence": confidence,
            "box": [x, y, w, h],
        ])
    }
    return [
        "type": "image",
        "index": index,
        "width": width,
        "height": height,
        "lines": lines,
    ]
}

func run(_ paths: [String]) throws {
    try emit(["type": "header", "revision": 1])
    for (index, path) in paths.enumerated() {
        try autoreleasepool {
            let record = try readImage(path, index: index)
            try emit(record)
        }
    }
    try emit(["type": "end", "images": paths.count])
    fflush(stdout)
}

let arguments = Array(CommandLine.arguments.dropFirst())
if arguments == ["--check"] {
    print("{\"supported\":true,\"revision\":1}")
    fflush(stdout)
    exit(0)
}
if arguments.isEmpty || (arguments.count == 1 && arguments[0].hasPrefix("--")) {
    fail("Usage: yap-screen-text [--check | IMAGE...]", code: 2)
}
do {
    try run(arguments)
} catch HelperError.unreadable(let message) {
    fail(message, code: 3)
} catch HelperError.recognition(let message) {
    fail(message, code: 4)
} catch {
    fail("Screen text reading failed: \(error.localizedDescription)", code: 4)
}
