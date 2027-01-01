#!/usr/bin/env python3
"""Build a local, relocatable, ad-hoc signed SiliconPace.app from the CMake targets."""

from pathlib import Path
import argparse
import json
import plistlib
import re
import shutil
import subprocess
from catalog import catalog

MAC = Path(__file__).resolve().parents[1]
ROOT = MAC.parents[1]
ENGINES = ("pacetranscribe", "pacespeech", "pacetranslate", "paceapi")


def run(*args, **kwargs):
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def output(*args):
    return subprocess.check_output(list(map(str, args)), text=True).strip()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    # SwiftPM checkouts are read-only. Keep the staged copy writable for --quick.
    target.chmod(source.stat().st_mode | 0o200)


def package_audio_licenses(engine, build):
    licenses = engine / "Licenses"
    for name in ("COPYING", "LICENSE"):
        copy(build / "mp3" / name, licenses / "LAME" / name)
    # The decoder is built with a locked set of crates. Preserve each license,
    # including the extra Unicode terms, without vendoring the source tree.
    manifest = ROOT / "src/audio/containers/Cargo.toml"
    metadata = json.loads(output("cargo", "metadata", "--locked", "--offline",
                                 "--format-version", "1", "--manifest-path", manifest))
    for crate in metadata["packages"]:
        if not crate["source"]:
            continue
        source = Path(crate["manifest_path"]).parent
        dest = licenses / (crate["name"] + "-" + crate["version"])
        name = "LICENSE-MIT" if (source / "LICENSE-MIT").exists() else "LICENSE"
        copy(source / name, dest / name)
        if (source / "LICENSE-UNICODE").exists():
            copy(source / "LICENSE-UNICODE", dest / "LICENSE-UNICODE")


def package_api(engine, build):
    api = ROOT / "apps/paceapi"
    copy(api / "index.html", engine / "apps/paceapi/index.html")
    scratch = build / "paceapi-swift"
    for pin in json.loads((api / "Package.resolved").read_text())["pins"]:
        checkout = scratch / "checkouts" / pin["identity"]
        licenses = engine / "Licenses" / checkout.name
        copy(checkout / "LICENSE.txt", licenses / "LICENSE.txt")
        for pattern in ("NOTICE*", "Sources/**/LICENSE*", "Sources/**/NOTICE*"):
            for notice in checkout.glob(pattern):
                copy(notice, licenses / notice.relative_to(checkout))
    # Ship the privacy manifest of the linked NIOPosix target in its SwiftPM bundle.
    bundle = scratch / "release/swift-nio_NIOPosix.bundle"
    shutil.copytree(bundle, engine.parent / bundle.name, dirs_exist_ok=True)


def include_project(engine, build):
    package_api(engine, build)
    package_audio_licenses(engine, build)
    copy(ROOT / "src/translate/tinytranslate/LICENSE", engine / "Licenses/TinyTranslate/LICENSE")
    for name in ENGINES:
        copy(build / name, engine / "build" / name)
    crisp_license = ROOT / "third_party/CrispASR/LICENSE"
    if crisp_license.is_file():
        copy(crisp_license, engine / "Licenses/CrispASR/LICENSE")
    catalog_path = engine.parent / "Models.json"
    catalog_path.write_text(json.dumps(catalog(), ensure_ascii=False, indent=2) + "\n")
    header = (build / "generated/coreml_export.hpp").read_text()
    recipe = re.search(r'coreml_recipe\[\] = "([^"]+)"', header).group(1)
    (engine.parent / "ANE.txt").write_text(recipe)


def minimum_system(engine):
    # Honor the deployment targets of all bundled engines.
    binaries = [engine / "build" / name for name in ENGINES]
    commands = output("otool", "-arch", "arm64", "-l", *binaries)
    versions = re.findall(r"^\s*minos\s+(\d+(?:\.\d+)*)", commands, re.MULTILINE)
    for path in re.findall(r"cmd LC_(?:LOAD|LOAD_WEAK|REEXPORT)_DYLIB\s+cmdsize \d+\s+name (/.+?) \(offset", commands):
        if not path.startswith(("/System/", "/usr/lib/")):
            raise RuntimeError(f"Runtime depends on a library outside the application: {path}")
    return max(["15.0", *versions], key=lambda v: tuple(map(int, v.split("."))))


def compile_swift(target, testing):
    sources = sorted((MAC / "Sources").glob("*.swift"))
    flags = ["-D", "MAC_TESTS", *sorted((MAC / "Tests").glob("*.swift"))] if testing else ["-O"]
    run("xcrun", "swiftc", "-swift-version", "5", "-parse-as-library", "-target", "arm64-apple-macos15.0",
        "-module-name", "SiliconPace", *flags, *sources, "-o", target)


def build_app(build, testing, quick):
    app = build / ("SiliconPace QA.app" if testing else "SiliconPace.app")
    contents = app / "Contents"
    resources = contents / "Resources"
    engine = resources / "Engine"
    target = contents / "MacOS/SiliconPace"
    for name in ENGINES:
        run("lipo", "-verify_arch", "arm64", build / name)
    # Stage the complete runtime even on a UI rebuild. Old tools and libraries
    # must never survive an in-place upgrade of the build directory.
    if engine.exists():
        shutil.rmtree(engine)
    resources.mkdir(parents=True, exist_ok=True)
    include_project(engine, build)
    target.parent.mkdir(parents=True, exist_ok=True)
    info = dict(CFBundleExecutable="SiliconPace", CFBundleName="SiliconPace",
                CFBundleDisplayName="SiliconPace", CFBundlePackageType="APPL",
                CFBundleIdentifier="com.siliconpace.mac" + (".qa" if testing else ""),
                CFBundleIconFile="AppIcon", CFBundleDevelopmentRegion="zh_CN",
                CFBundleShortVersionString="0.1.2", CFBundleVersion="3",
                LSMinimumSystemVersion=minimum_system(engine), NSHighResolutionCapable=True,
                NSPrincipalClass="NSApplication", LSApplicationCategoryType="public.app-category.productivity",
                NSLocalNetworkUsageDescription="让同一局域网中的设备访问你主动开启的语音服务。",
                NSAppTransportSecurity={"NSAllowsLocalNetworking": True},
                CFBundleDocumentTypes=[dict(CFBundleTypeName="媒体与文本", CFBundleTypeRole="Viewer",
                    LSHandlerRank="Alternate", LSItemContentTypes=[
                        "public.audio", "public.movie", "public.plain-text", "public.rtf", "net.daringfireball.markdown"])])
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    if not quick or not (resources / "AppIcon.icns").is_file():
        run("xcrun", "swift", MAC / "Tools/Icon.swift", build / "AppIcon.iconset")
        run("iconutil", "-c", "icns", build / "AppIcon.iconset", "-o", resources / "AppIcon.icns")
    compile_swift(target, testing)
    run("codesign", "--force", "--sign", "-", app)
    run("codesign", "--verify", "--strict", app)
    print(app)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--test", action="store_true", help="Build a separate QA app with in-process checks")
    parser.add_argument("--quick", action="store_true", help="Reuse a previously generated application icon")
    args = parser.parse_args()
    build_app(args.build.resolve(), args.test, args.quick)
