// Draw a single optical waveform at each macOS icon scale.
import AppKit

let directory = URL(fileURLWithPath: CommandLine.arguments[1])
try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
func render(_ size: Int, _ scale: Int) throws {
    let pixels = size * scale
    let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
                                  bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
                                  isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)!
    let ctx = NSGraphicsContext.current!.cgContext
    ctx.scaleBy(x: CGFloat(pixels) / 1024, y: CGFloat(pixels) / 1024)
    let tile = NSBezierPath(roundedRect: NSRect(x: 94, y: 94, width: 836, height: 836),
                            xRadius: 186, yRadius: 186)
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -13), blur: 24,
                  color: NSColor.black.withAlphaComponent(0.27).cgColor)
    NSColor.systemBlue.setFill()
    tile.fill()
    ctx.restoreGState()
    tile.addClip()
    NSGradient(colors: [
        NSColor(srgbRed: 0.25, green: 0.18, blue: 0.88, alpha: 1),
        NSColor(srgbRed: 0.06, green: 0.46, blue: 1, alpha: 1),
        NSColor(srgbRed: 0.16, green: 0.89, blue: 0.98, alpha: 1)])!.draw(in: tile, angle: 68)
    for i in 0...74 {
        let wave = NSBezierPath()
        let t = CGFloat(i) / 74
        for x in stride(from: 50, through: 978, by: 4) {
            let y = 498 + (68 + 168 * t) * sin(CGFloat(x) / 143 + 3.4 * t) + (t - 0.5) * 90
            let point = CGPoint(x: CGFloat(x), y: y)
            if x == 50 { wave.move(to: point) } else { wave.line(to: point) }
        }
        NSColor.white.withAlphaComponent(0.11).setStroke()
        wave.lineWidth = 2
        wave.stroke()
    }
    ctx.setShadow(offset: CGSize(width: 0, height: -8), blur: 16,
                  color: NSColor(srgbRed: 0.08, green: 0.12, blue: 0.52, alpha: 0.32).cgColor)
    let bars: [CGFloat] = [94, 228, 414, 252, 552, 340, 184, 296, 99]
    for (i, h) in bars.enumerated() {
        let bar = NSBezierPath(roundedRect: NSRect(x: 201 + 71 * CGFloat(i), y: 512 - h / 2,
                                                    width: 54, height: h), xRadius: 27, yRadius: 27)
        NSColor.white.setFill()
        bar.fill()
    }
    NSGraphicsContext.restoreGraphicsState()
    let suffix = scale == 2 ? "@2x" : ""
    let file = directory.appendingPathComponent("icon_\(size)x\(size)\(suffix).png")
    try bitmap.representation(using: .png, properties: [:])!.write(to: file)
}
for size in [16, 32, 128, 256, 512] {
    try render(size, 1)
    try render(size, 2)
}
