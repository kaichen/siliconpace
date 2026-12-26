#!/usr/bin/env python3
"""Build a local, relocatable, ad-hoc signed SiliconPace.app from the CMake targets."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import os
import plistlib
import re
import shutil
import subprocess
from catalog import catalog

MAC = Path(__file__).resolve().parents[1]
ROOT = MAC.parents[1]


def run(*args, **kwargs):
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def output(*args):
    return subprocess.check_output(list(map(str, args)), text=True).strip()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    shutil.copymode(source, target)


def tree(source, target, *exclude):
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", ".DS_Store", "*.gguf", "*.safetensors", "*.onnx", *exclude))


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


def package_runtime(engine):
    # Use the lockfile in a dedicated build environment, never a user site-packages directory.
    speech = ROOT / "apps/pacespeech"
    deps = engine.parent / "dependencies"
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(deps))
    run("uv", "sync", "--project", speech, "--frozen", "--python", "3.12",
        "--managed-python", "--no-dev", env=env)
    py = Path(output(deps / "bin/python", "-I", "-c", "import sys; print(sys.base_prefix)"))
    venv = engine / "apps/pacespeech/.venv"
    copy(py / "bin/python3.12", venv / "bin/python")
    tree(py / "lib/python3.12", venv / "lib/python3.12", "site-packages", "ensurepip", "idlelib", "turtledemo")
    for lib in (py / "lib").glob("*.dylib"):
        copy(lib, venv / "lib" / lib.name)
    tree(deps / "lib/python3.12/site-packages", venv / "lib/python3.12/site-packages")
    run(venv / "bin/python", "-IB", "-c",
        "from pathlib import Path; import sys, transformers; "
        "assert Path(sys.prefix).resolve() == Path(sys.executable).resolve().parents[1]")

    node = Path(output("node", "-p", "process.execPath"))
    if int(output(node, "-p", "process.versions.node.split('.')[0]")) < 22:
        raise RuntimeError("Node 22 or newer required")
    copy(node, engine / "tools/node")
    license_path = node.parents[1] / "LICENSE"
    if license_path.exists():
        copy(license_path, engine / "Licenses/node/LICENSE")
    api = engine / "apps/paceapi"
    for name in ("package.json", "package-lock.json"):
        copy(ROOT / "apps/paceapi" / name, api / name)
    run("npm", "ci", "--prefix", api, "--ignore-scripts", "--no-audit", "--no-fund")
    package_ffmpeg(engine / "tools")


def include_project(engine, build):
    for name in ["pacetranscribe", "libsiliconpace_pace.dylib"]:
        copy(build / name, engine / "build" / name)
    for name in ["engines.mjs", "server.mjs", "requests.mjs", "index.html"]:
        copy(ROOT / "apps/paceapi" / name, engine / "apps/paceapi" / name)
    for f in (ROOT / "apps/pacespeech").glob("*.py"):
        copy(f, engine / "apps/pacespeech" / f.name)
    catalog_path = engine.parent / "Models.json"
    catalog_path.write_text(json.dumps(catalog(), ensure_ascii=False, indent=2) + "\n")
    header = (build / "generated/coreml_export.hpp").read_text()
    recipe = re.search(r'coreml_recipe\[\] = "([^"]+)"', header).group(1)
    (engine.parent / "ANE.txt").write_text(recipe)


def minimum_system(engine):
    # The Python wheels, FFmpeg and compiled CLI can each require a newer
    # deployment target than the UI. Let Finder enforce the actual minimum.
    binaries = [engine / "build/pacetranscribe", engine / "tools/node", engine / "tools/ffmpeg",
                engine / "apps/pacespeech/.venv/bin/python", *engine.rglob("*.dylib"), *engine.rglob("*.so")]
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
    if not quick:
        with TemporaryDirectory(dir=build) as tmp:
            runtime = Path(tmp) / "Engine"
            package_runtime(runtime)
            if engine.exists():
                shutil.rmtree(engine)
            resources.mkdir(parents=True, exist_ok=True)
            runtime.rename(engine)
    if not (engine / "tools/node").exists():
        raise RuntimeError("Run a full macOS build before --quick")
    include_project(engine, build)
    target.parent.mkdir(parents=True, exist_ok=True)
    info = dict(CFBundleExecutable="SiliconPace", CFBundleName="SiliconPace",
                CFBundleDisplayName="SiliconPace", CFBundlePackageType="APPL",
                CFBundleIdentifier="com.siliconpace.mac" + (".qa" if testing else ""),
                CFBundleIconFile="AppIcon", CFBundleDevelopmentRegion="zh_CN",
                CFBundleShortVersionString="0.1.0", CFBundleVersion="1",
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
