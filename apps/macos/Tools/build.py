#!/usr/bin/env python3
"""Build a local, relocatable, ad-hoc signed SiliconPace.app from the CMake targets."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import plistlib
import re
import shutil
import subprocess
from catalog import catalog

MAC = Path(__file__).resolve().parents[1]
ROOT = MAC.parents[1]
ENGINES = ("pacetranscribe", "pacespeech", "paceapi")


def run(*args, **kwargs):
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def output(*args):
    return subprocess.check_output(list(map(str, args)), text=True).strip()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    # SwiftPM checkouts are read-only. Keep the staged copy writable for --quick.
    target.chmod(source.stat().st_mode | 0o200)


def package_ffmpeg(tools):
    """Relocate Homebrew FFmpeg's non-system dylibs beside the executable."""
    seen = {}

    def install(source):
        real = source.resolve(strict=True)
        name = source.name
        if name in seen:
            if seen[name] != real:
                raise ValueError(f"Conflicting FFmpeg library {name}")
            return
        seen[name] = real
        dest = tools / name
        copy(real, dest)
        dest.chmod(0o755)
        changes = []
        if name != "ffmpeg":
            changes += ["-id", "@loader_path/" + name]
        for line in output("otool", "-L", real).splitlines()[1:]:
            path = line.strip().split(" (compatibility")[0]
            if path.startswith(("/System/", "/usr/lib/")):
                continue
            if not path.startswith("/"):
                raise ValueError(f"Use a Homebrew or static FFmpeg build, found {path}")
            dep = Path(path)
            if dep.resolve() == real:
                continue
            install(dep)
            changes += ["-change", path, "@loader_path/" + dep.name]
        if changes:
            run("install_name_tool", *changes, dest)
            run("codesign", "-fs", "-", dest)
        for parent in real.parents:
            if (parent / "INSTALL_RECEIPT.json").exists():
                for pattern in ["LICENSE*", "COPYING*"]:
                    for license_file in parent.glob(pattern):
                        if license_file.is_file():
                            copy(license_file, tools.parent / "Licenses" / parent.parent.name / license_file.name)
                break

    install(Path(shutil.which("ffmpeg")))
    if "fd" not in output(tools / "ffmpeg", "-hide_banner", "-protocols").split():
        raise RuntimeError("PaceAPI requires FFmpeg with the fd input protocol.")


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
    # Honor the deployment targets of all bundled engines and FFmpeg.
    binaries = [engine / "build" / name for name in ENGINES]
    binaries += [engine / "tools/ffmpeg", *engine.rglob("*.dylib")]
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
    if not quick:
        with TemporaryDirectory(dir=build) as tmp:
            runtime = Path(tmp) / "Engine"
            package_ffmpeg(runtime / "tools")
            if engine.exists():
                shutil.rmtree(engine)
            resources.mkdir(parents=True, exist_ok=True)
            runtime.rename(engine)
    elif (not (engine / "build/pacespeech").is_file()
          or not (engine / "tools/ffmpeg").is_file()
          or any(p.name != "paceapi" for p in (engine / "apps").iterdir())
          or any(p.name != "ffmpeg" and p.suffix != ".dylib" for p in (engine / "tools").iterdir())
          or any(p.name not in ENGINES for p in (engine / "build").iterdir())):
        raise RuntimeError("Run a full macOS build before --quick")
    include_project(engine, build)
    target.parent.mkdir(parents=True, exist_ok=True)
    info = dict(CFBundleExecutable="SiliconPace", CFBundleName="SiliconPace",
                CFBundleDisplayName="SiliconPace", CFBundlePackageType="APPL",
                CFBundleIdentifier="com.siliconpace.mac" + (".qa" if testing else ""),
                CFBundleIconFile="AppIcon", CFBundleDevelopmentRegion="zh_CN",
                CFBundleShortVersionString="0.1.1", CFBundleVersion="2",
                LSMinimumSystemVersion=minimum_system(engine), NSHighResolutionCapable=True,
                NSPrincipalClass="NSApplication", LSApplicationCategoryType="public.app-category.productivity",
                NSLocalNetworkUsageDescription="让同一局域网中的设备访问你主动开启的语音服务。",
                NSAppTransportSecurity={"NSAllowsLocalNetworking": True},
                CFBundleDocumentTypes=[dict(CFBundleTypeName="媒体与文本", CFBundleTypeRole="Viewer",
                    LSHandlerRank="Alternate", LSItemContentTypes=[
                        "public.audio", "public.movie", "public.plain-text", "public.rtf", "net.daringfireball.markdown"])])
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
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
    parser.add_argument("--quick", action="store_true", help="Reuse a previously packaged runtime")
    args = parser.parse_args()
    build_app(args.build.resolve(), args.test, args.quick)
