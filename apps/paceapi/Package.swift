// swift-tools-version: 6.0
import PackageDescription
import Foundation

// macOS supplies MP3 decoding only. Statically link the encoder so the
// signed app has no dependency on Homebrew or local search paths.
let lame = ProcessInfo.processInfo.environment["LAME_ROOT"] ?? Context.packageDirectory + "/../../build/mp3"

let package = Package(
    name: "PaceAPI",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/apple/swift-nio.git", exact: "2.106.1")
    ],
    targets: [
        .target(name: "CMP3", path: "MP3",
                cSettings: [.unsafeFlags(["-I" + lame + "/include"])],
                linkerSettings: [.unsafeFlags(["-Xlinker", lame + "/lib/libmp3lame.a"])]),
        .executableTarget(name: "paceapi", dependencies: [
            "CMP3",
            .product(name: "NIOCore", package: "swift-nio"),
            .product(name: "NIOHTTP1", package: "swift-nio"),
            .product(name: "NIOPosix", package: "swift-nio"),
        ], path: "Sources"),
        .testTarget(name: "PaceAPITests", dependencies: ["paceapi"], path: "Tests")
    ],
    swiftLanguageModes: [.v5]
)
