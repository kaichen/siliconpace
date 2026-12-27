// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "PaceAPI",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/apple/swift-nio.git", exact: "2.106.1")
    ],
    targets: [
        .executableTarget(name: "paceapi", dependencies: [
            .product(name: "NIOCore", package: "swift-nio"),
            .product(name: "NIOHTTP1", package: "swift-nio"),
            .product(name: "NIOPosix", package: "swift-nio"),
        ], path: "Sources"),
        .testTarget(name: "PaceAPITests", dependencies: ["paceapi"], path: "Tests")
    ],
    swiftLanguageModes: [.v5]
)
