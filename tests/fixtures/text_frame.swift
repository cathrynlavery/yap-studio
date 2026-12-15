// Render black monospace text on a white PNG using CoreGraphics and CoreText.
import CoreGraphics
import CoreText
import Foundation
import ImageIO
import UniformTypeIdentifiers

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

let args = CommandLine.arguments
guard args.count == 8 else {
    fail("usage: text_frame.swift <out.png> <width> <height> <x> <y> <font_size> <text>")
}

let outPath = args[1]
guard let width = Int(args[2]), width > 0,
      let height = Int(args[3]), height > 0,
      let x = Double(args[4]),
      let y = Double(args[5]),
      let fontSize = Double(args[6]), fontSize > 0 else {
    fail("invalid numeric arguments")
}
let text = args[7]

guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
      let context = CGContext(
          data: nil,
          width: width,
          height: height,
          bitsPerComponent: 8,
          bytesPerRow: 0,
          space: colorSpace,
          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      ) else {
    fail("failed to create CGContext")
}

context.setFillColor(CGColor(colorSpace: colorSpace, components: [1, 1, 1, 1])!)
context.fill(CGRect(x: 0, y: 0, width: width, height: height))

let font: CTFont = {
    let size = CGFloat(fontSize)
    let desc = CTFontDescriptorCreateWithNameAndSize("Menlo" as CFString, size)
    if let matched = CTFontDescriptorCreateMatchingFontDescriptor(desc, nil) {
        return CTFontCreateWithFontDescriptor(matched, size, nil)
    }
    if let uiFixed = CTFontCreateUIFontForLanguage(.userFixedPitch, size, nil) {
        return uiFixed
    }
    return CTFontCreateWithName("Menlo" as CFString, size, nil)
}()

let black = CGColor(colorSpace: colorSpace, components: [0, 0, 0, 1])!
let attributes: [CFString: Any] = [
    kCTFontAttributeName: font,
    kCTForegroundColorAttributeName: black,
]
let attributed = CFAttributedStringCreate(nil, text as CFString, attributes as CFDictionary)!
let line = CTLineCreateWithAttributedString(attributed)

let ascent = Double(CTFontGetAscent(font))
let baselineY = Double(height) - y - ascent
context.textMatrix = .identity
context.textPosition = CGPoint(x: x, y: baselineY)
CTLineDraw(line, context)

guard let image = context.makeImage() else {
    fail("failed to create CGImage")
}
guard let dest = CGImageDestinationCreateWithURL(
    URL(fileURLWithPath: outPath) as CFURL,
    UTType.png.identifier as CFString,
    1,
    nil
) else {
    fail("failed to create CGImageDestination")
}
CGImageDestinationAddImage(dest, image, nil)
if !CGImageDestinationFinalize(dest) {
    fail("failed to write PNG")
}
